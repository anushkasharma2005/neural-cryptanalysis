"""
Word-level Bidirectional LSTM for Masked Language Modelling (MLM).

Architecture:
  Embedding
    → N × BiLSTM layers  (forward + backward, built from LSTMCell)
    → concat(fwd_h, bwd_h)  at every position
    → Linear(2*hidden → d_model)  projection
    → LayerNorm
    → LM head  (only predicts on [MASK] positions)

Because the model sees both left and right context at every step,
it is fundamentally non-causal and unsuitable for NWP — MLM is the
correct objective.

Loss  : CrossEntropyLoss   (labels = -100 for non-masked positions)
Metric: Masked Perplexity  = exp(mean loss over masked positions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List


# ── Reuse LSTMCell from task-1 (copy here to keep module self-contained) ──────

class LSTMCell(nn.Module):
    """
    Vanilla LSTM cell:
        i, f, g, o = split( W_ih·x + W_hh·h )
        c'          = σ(f)·c + σ(i)·tanh(g)
        h'          = σ(o)·tanh(c')
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.W_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,                          # (B, input_size)
        state: Tuple[torch.Tensor, torch.Tensor], # (h, c) each (B, hidden)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        gates = self.W_ih(x) + self.W_hh(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        return h_new, c_new


# ── Single BiLSTM Layer ───────────────────────────────────────────────────────

class BiLSTMLayer(nn.Module):
    """
    One bidirectional LSTM layer.
    Forward pass  : left → right
    Backward pass : right → left  (sequence flipped)
    Output        : concatenation of both directions at every time step
                    shape: (B, L, 2*hidden_size)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.fwd_cell = LSTMCell(input_size, hidden_size)
        self.bwd_cell = LSTMCell(input_size, hidden_size)

    def _run_direction(
        self,
        x: torch.Tensor,          # (B, L, input_size)
        cell: LSTMCell,
        reverse: bool,
    ) -> torch.Tensor:             # (B, L, hidden_size)
        B, L, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)
        steps = range(L - 1, -1, -1) if reverse else range(L)
        outputs = [None] * L
        for t in steps:
            h, c = cell(x[:, t, :], (h, c))
            outputs[t] = h
        return torch.stack(outputs, dim=1)         # (B, L, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fwd = self._run_direction(x, self.fwd_cell, reverse=False)
        bwd = self._run_direction(x, self.bwd_cell, reverse=True)
        return torch.cat([fwd, bwd], dim=-1)       # (B, L, 2*hidden)


# ── BiLSTM Masked Language Model ─────────────────────────────────────────────

class BiLSTMMLM(nn.Module):
    """
    Stacked Bidirectional LSTM for Masked Language Modelling.

    The model is trained with a BERT-style objective:
      - 15 % of input tokens are masked / corrupted
      - Loss is computed only over those positions
      - Perplexity is computed over masked positions only

    Parameters
    ----------
    vocab_size   : total vocabulary size
    embed_dim    : word embedding dimension
    hidden_size  : per-direction LSTM hidden size
                   (total representation = 2 * hidden_size)
    num_layers   : number of stacked BiLSTM layers
    dropout      : applied between layers and after embedding
    pad_idx      : padding token index (excluded from loss)
    """

    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int = 256,
        hidden_size: int = 256,
        num_layers:  int = 2,
        dropout:     float = 0.2,
        pad_idx:     int = 0,
    ):
        super().__init__()
        self.pad_idx    = pad_idx
        self.embed_dim  = embed_dim
        self.hidden_size = hidden_size

        self.embed   = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop    = nn.Dropout(dropout)

        # Stack of BiLSTM layers
        self.layers: nn.ModuleList = nn.ModuleList()
        in_size = embed_dim
        for _ in range(num_layers):
            self.layers.append(BiLSTMLayer(in_size, hidden_size))
            in_size = 2 * hidden_size

        # Project 2*hidden → embed_dim so the LM head stays manageable
        self.proj = nn.Linear(2 * hidden_size, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying
        self.head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x       : (B, L)  token indices (some replaced with <MASK>)
        returns : (B, L, vocab_size)  logits for every position
        """
        h = self.drop(self.embed(x))               # (B, L, embed_dim)
        for layer in self.layers:
            h = self.drop(layer(h))                # (B, L, 2*hidden)
        h = self.norm(F.gelu(self.proj(h)))        # (B, L, embed_dim)
        return self.head(h)                        # (B, L, vocab_size)

    @torch.no_grad()
    def predict_masked(
        self,
        token_ids: List[int],
        mask_positions: List[int],
        device: torch.device,
        top_k: int = 5,
    ) -> List[Tuple[int, List[Tuple[str, float]]]]:
        """
        Given a sequence and a list of masked positions,
        return the top-k predictions for each masked position.
        Returns: list of (position, [(word_id, prob), ...])
        """
        self.eval()
        x = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        logits = self.forward(x)[0]                # (L, vocab)
        results = []
        for pos in mask_positions:
            probs = F.softmax(logits[pos], dim=-1)
            top_probs, top_ids = probs.topk(top_k)
            results.append((pos, list(zip(top_ids.tolist(), top_probs.tolist()))))
        return results
