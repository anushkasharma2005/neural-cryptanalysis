"""
LSTM Encoder-Decoder built from scratch using PyTorch.
No nn.LSTM or nn.RNN modules are used.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import random

# ── LSTM Cell ────────────────────────────────────────────────────────────────

class LSTMCell(nn.Module):
    """
    Standard LSTM equations:
        i = sigma(W_ii·x + b_ii + W_hi·h + b_hi)
        f = sigma(W_if·x + b_if + W_hf·h + b_hf)
        g = tanh(W_ig·x + b_ig + W_hg·h + b_hg)
        o = sigma(W_io·x + b_io + W_ho·h + b_ho)
        c' = f⊙c + i⊙g
        h' = o⊙tanh(c')
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        # Fuse all four gates into a single linear for efficiency
        self.W_ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.W_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def forward(
        self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor], ) -> Tuple[torch.Tensor, torch.Tensor]:
        # X== # (batch, input_size) AND # Tuple[torch.Tensor, torch.Tensor] == (h, c) each (batch, hidden)
        h, c = state
        gates = self.W_ih(x) + self.W_hh(h)      # (batch, 4*hidden)
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class LSTMLayer(nn.Module):
    """Unrolls LSTMCell over a full sequence."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = LSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # X== # (batch, seq, input) 
        batch, seq_len, _ = x.shape
        if state is None:
            h = torch.zeros(batch, self.hidden_size, device=x.device)
            c = torch.zeros(batch, self.hidden_size, device=x.device)
        else:
            h, c = state
        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x[:, t, :], (h, c))
            outputs.append(h.unsqueeze(1))
        return torch.cat(outputs, dim=1), (h, c)


# ── Encoder ──────────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        in_size = embed_dim
        for _ in range(num_layers):
            self.layers.append(LSTMLayer(in_size, hidden_size))
            in_size = hidden_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor):
        x = self.dropout(self.embed(src))
        states = []
        for layer in self.layers:
            x, (h, c) = layer(x)
            states.append((h, c))
        return x, states


# ── Decoder ──────────────────────────────────────────────────────────────────

class LSTMDecoder(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        

        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        in_size = embed_dim
        for _ in range(num_layers):
            self.layers.append(LSTMCell(in_size, hidden_size))
            in_size = hidden_size
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        ## adding for attention
        self.attention = Attention(hidden_size)
        self.fc_combined = nn.Linear(hidden_size * 2, hidden_size)



    def forward_step(
        self,
        token: torch.Tensor,                             # (batch,)
        states: Tuple[torch.Tensor, torch.Tensor],        # (h, c): (batch, hidden)
        encoder_outputs: torch.Tensor                     # (batch, seq_len, hidden)
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        

        x = self.dropout(self.embed(token))

        new_states = []
        for i, layer in enumerate(self.layers):
            h, c = layer(x, states[i])
            new_states.append((h, c))
            x = h  # The hidden state is the input to the next layer
        
        ## adding for attention
        context, _ = self.attention(h, encoder_outputs, encoder_outputs)
        combined = torch.cat([h, context], dim=-1)
        combined = self.fc_combined(combined)


        # logits = self.fc_out(x)   --- before attention
        logits = self.fc_out(combined)
        return logits, new_states


# ── Seq2Seq LSTM ──────────────────────────────────────────────────────────────

class LSTMSeq2Seq(nn.Module):
    """Full encoder-decoder LSTM for cipher → plain decryption."""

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
        self.encoder = LSTMEncoder(src_vocab_size, embed_dim, hidden_size,
                                   num_layers, dropout, pad_idx)
        self.decoder = LSTMDecoder(tgt_vocab_size, embed_dim, hidden_size,
                                   num_layers, dropout, pad_idx)
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.tgt_vocab_size = tgt_vocab_size




    def forward(self, src: torch.Tensor, tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5, ) -> torch.Tensor:

        batch_size = src.size(0)
        tgt_len = tgt.size(1)

        encoder_outputs , state = self.encoder(src)

        token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        logits_all = []

        for t in range(tgt_len):
            logit, state = self.decoder.forward_step(token, state, encoder_outputs)
            logits_all.append(logit.unsqueeze(1))
            # use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            use_teacher = random.random() < teacher_forcing_ratio
            token = tgt[:, t] if use_teacher else logit.argmax(dim=-1)

        return torch.cat(logits_all, dim=1)



    @torch.no_grad()
    def decode_greedy(
        self, src: torch.Tensor, max_len: int = 200
    ) -> torch.Tensor:
        batch_size = src.size(0)
        encoder_outputs , state = self.encoder(src)
        token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        outputs = []
        for _ in range(max_len):
            logit, state = self.decoder.forward_step(token, state, encoder_outputs)
            token = logit.argmax(dim=-1)
            outputs.append(token.unsqueeze(1))
        return torch.cat(outputs, dim=1)




class Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = 1.0 / (hidden_size ** 0.5)

    def forward(self, query, keys, values):
        """
        query: (batch, hidden)              ← decoder hidden
        keys:  (batch, seq_len, hidden)    ← encoder outputs
        values: same as keys
        """

        # (batch, 1, hidden)
        query = query.unsqueeze(1)

        # (batch, 1, seq_len)
        scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale

        weights = torch.softmax(scores, dim=-1)

        # (batch, 1, hidden)
        context = torch.bmm(weights, values)

        return context.squeeze(1), weights