"""
LSTM Encoder-Decoder built from scratch using PyTorch.
No nn.LSTM or nn.RNN modules are used.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
from tqdm import tqdm
import Levenshtein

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
        # states = []
        states: List[Tuple[torch.Tensor, torch.Tensor]] = []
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

        first_layer_input = embed_dim + hidden_size
        
        for i in range(num_layers):
            # self.layers.append(LSTMCell(in_size, hidden_size))
            # in_size = hidden_size

            layer_input_size = first_layer_input if i == 0 else hidden_size
            self.layers.append(LSTMCell(layer_input_size, hidden_size))

        
        # self.fc_out = nn.Linear(hidden_size * 2 + embed_dim, vocab_size)
        self.fc_out = nn.Linear(hidden_size * 2 + embed_dim, vocab_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        ## adding for attention
        self.attention = Attention(hidden_size)
        # self.fc_combined = nn.Linear(hidden_size * 2, hidden_size)



    def forward_step(
        self,
        token: torch.Tensor,    # (batch,)
        hidden: List[Tuple[torch.Tensor, torch.Tensor]],   # (batch, hidden)
        encoder_outputs: torch.Tensor,   # (batch, seq_len, hidden)
        src_mask
    ) -> Tuple[torch.Tensor,List[Tuple[torch.Tensor, torch.Tensor]]]:


        emb = self.dropout(self.embed(token))           # (batch, embed)

        # --- Apply Attention ---
        # Compute attention context using the TOP hidden state as the query
        context, _ = self.attention(hidden[-1][0], encoder_outputs, encoder_outputs, src_mask)

        # Concatenate embedding + context and feed into the first RNN layer
        x = torch.cat([emb, context], dim=-1) # (batch, embed + hidden)

        new_hidden: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            h_new, c_new = layer(x, hidden[i])   # unpack the tuple
            new_hidden.append((h_new, c_new))
            x = h_new                             # pass only h to next layer


        # Output projection: hidden state + context + original embedding
        top_hidden = new_hidden[-1][0]

        # logits = self.fc_out(x)
        logits = self.fc_out(torch.cat([top_hidden, context, emb], dim=-1))
        return logits, new_hidden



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
        self.pad_idx = pad_idx



    def forward(self, src: torch.Tensor, tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5, ) -> torch.Tensor:

        batch_size = src.size(0)
        tgt_len = tgt.size(1)

        encoder_outputs , state = self.encoder(src)
        src_mask = (src != self.pad_idx)   # or use pad_idx if you stored it

        
        # Initialize previous context as zeros for the first step
        # prev_context = torch.zeros(batch_size, self.encoder.hidden_size, device=src.device)


        # token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        token = tgt[:, 0]   # SOS for every sample in batch
        logits_all = []

        for t in range(1,tgt_len):
            logit, state= self.decoder.forward_step(token, state, encoder_outputs, src_mask)
            logits_all.append(logit.unsqueeze(1))
            # use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            use_teacher = torch.rand(1).item()< teacher_forcing_ratio
            
            
            token = tgt[:, t] if use_teacher else logit.argmax(dim=-1)
            
        return torch.cat(logits_all, dim=1)



    # @torch.no_grad()
    @torch.jit.export
    def decode_greedy(
        self, src: torch.Tensor, max_len: int = 300
    ) -> torch.Tensor:
        """Greedy decoding; returns token ids (batch, max_len)."""

        batch_size = src.size(0)
        encoder_outputs, hidden = self.encoder(src)
        src_mask = (src != self.pad_idx) 
        
        token = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=src.device)
        outputs = []

        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)  # ADD THIS


                                 
        for _ in range(max_len):
            logit, hidden = self.decoder.forward_step(token, hidden, encoder_outputs,src_mask)
            
            token = logit.argmax(dim=-1)
            token = token.masked_fill(finished, self.eos_idx)  # keep finished seqs at EOS
            outputs.append(token.unsqueeze(1))

            finished = finished | (token == self.eos_idx)      # mark newly finished

            if finished.all():                                  # early exit
                break

        return torch.cat(outputs, dim=1)



class Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = 1.0 / (hidden_size ** 0.5)
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, keys, values, mask):
        """
        query: (batch, hidden)              ← decoder hidden
        keys:  (batch, seq_len, hidden)    ← encoder outputs
        values: same as keys
        """
        # (batch, 1, hidden)
        # query = query.unsqueeze(1)
        q = self.W_q(query).unsqueeze(1)
        k = self.W_k(keys)
        v = self.W_v(values)


        # (batch, 1, seq_len)
        # scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        # weights = torch.softmax(scores, dim=-1)

        
        # # (batch, 1, hidden)
        # context = torch.bmm(weights, values)
        # return context.squeeze(1), weights

        mask = mask.unsqueeze(1)  # (batch, 1, seq_len)
        scores = scores.masked_fill(~mask, -1e9)
        
        weights = torch.softmax(scores, dim=-1)
        
        context = torch.bmm(weights, v)
        return context.squeeze(1), weights