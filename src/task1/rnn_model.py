"""
Vanilla RNN Encoder-Decoder built from scratch using PyTorch.
No nn.RNN or nn.LSTM modules are used.
"""

from random import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# --- Single RNN Cell ----------------------------------------------------------

class RNNCell(nn.Module):
    """
    h_t = tanh(W_ih * x_t + b_ih + W_hh * h_{t-1} + b_hh)
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_ih = nn.Linear(input_size, hidden_size, bias=True)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_size), h: (batch, hidden_size)
        return torch.tanh(self.W_ih(x) + self.W_hh(h))



# --- Layer ---------------------------------------------------------------

class RNNLayer(nn.Module):
    """Unrolls RNNCell over a sequence."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = RNNCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self,x: torch.Tensor, h0: Optional[torch.Tensor] = None,) -> Tuple[torch.Tensor, torch.Tensor]:
        # x = (batch, seq_len, input_size)

        batch, seq_len, _ = x.shape
        if h0 is None:
            h0 = torch.zeros(batch, self.hidden_size, device=x.device)
        h = h0
        outputs = []
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
            outputs.append(h.unsqueeze(1))
        return torch.cat(outputs, dim=1), h  # (batch, seq, hidden), (batch, hidden)


# --- Encoder ---------------------------------------------------------------

class RNNEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int,
                 num_layers: int = 1, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        in_size = embed_dim
        for _ in range(num_layers):
            self.layers.append(RNNLayer(in_size, hidden_size))
            in_size = hidden_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor):
        # src: (batch, seq_len)
        x = self.dropout(self.embed(src))
        h = None
        hidden_states = []
        for layer in self.layers:
            x, h = layer(x, h)
            hidden_states.append(h)
        return x, hidden_states  # all hidden states, final hidden


# ---- Decoder -----------------------------------------------------------------

class RNNDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int,
                 num_layers: int = 1, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        in_size = embed_dim
        for _ in range(num_layers):
            self.layers.append(RNNCell(in_size, hidden_size))
            in_size = hidden_size
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward_step(
        self,
        token: torch.Tensor,    # (batch,)
        hidden: list[torch.Tensor],   # (batch, hidden)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        

        x = self.dropout(self.embed(token))           # (batch, embed)
        new_hidden = []
        for i, layer in enumerate(self.layers):
            h = layer(x, hidden[i])
            new_hidden.append(h)
            x = h
        logits = self.fc_out(x)
        return logits, new_hidden


# ── Seq2Seq RNN ───────────────────────────────────────────────────────────────

class RNNSeq2Seq(nn.Module):
    """Full encoder-decoder RNN for cipher → plain decryption."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        sos_idx: int = 2,
        eos_idx: int = 3,
    ):
        super().__init__()
        self.encoder = RNNEncoder(src_vocab_size, embed_dim, hidden_size,
                                  num_layers, dropout, pad_idx)
        self.decoder = RNNDecoder(tgt_vocab_size, embed_dim, hidden_size,
                                  num_layers, dropout, pad_idx)
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.tgt_vocab_size = tgt_vocab_size

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """
        src: (batch, src_len)
        tgt: (batch, tgt_len)   — tgt[:,0] should be EOS not SOS; we prepend SOS below
        Returns logits: (batch, tgt_len, vocab)
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)

        _, hidden = self.encoder(src)

        # Start with SOS token
        token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        logits_all = []

        for t in range(tgt_len):
            logit, hidden = self.decoder.forward_step(token, hidden)
            logits_all.append(logit.unsqueeze(1))
            use_teacher = random.random() < teacher_forcing_ratio
            token = tgt[:, t] if use_teacher else logit.argmax(dim=-1)

        return torch.cat(logits_all, dim=1)   # (batch, tgt_len, vocab)

    @torch.no_grad()
    def decode_greedy(
        self, src: torch.Tensor, max_len: int = 200
    ) -> torch.Tensor:
        """Greedy decoding; returns token ids (batch, max_len)."""
        batch_size = src.size(0)
        _, hidden = self.encoder(src)
        token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        outputs = []
        for _ in range(max_len):
            logit, hidden = self.decoder.forward_step(token, hidden)
            token = logit.argmax(dim=-1)
            outputs.append(token.unsqueeze(1))
        return torch.cat(outputs, dim=1)
