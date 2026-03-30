
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ── Diagonal SSM Layer ────────────────────────────────────────────────────────

class DiagonalSSMLayer(nn.Module):
    """
    Causal SSM layer with a diagonal A matrix.

    Parameters
    ----------
    d_model  : token embedding dimension
    d_state  : SSM state dimension (N in the literature)
    """

    def __init__(self, d_model: int, d_state: int = 32):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # ── SSM core parameters ───────────────────────────────────────────────
        # A: (d_model, d_state)  — diagonal, kept negative via -exp(A_log)
        self.A_log = nn.Parameter(
            torch.log(torch.rand(d_model, d_state) * 0.5 + 0.1)
        )
        # B, C: input/output projections into state space
        self.B_proj = nn.Linear(d_model, d_model * d_state, bias=False)
        self.C_proj = nn.Linear(d_model * d_state, d_model, bias=False)

        # Skip (D) connection
        self.D = nn.Parameter(torch.ones(d_model))

        # Learnable log step-size Δ, one per input dimension
        self.log_dt = nn.Parameter(torch.zeros(d_model) - 3.0)  # init ≈ 0.05

        # Input / output gating (from Mamba)
        self.in_proj  = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    # ── Kernel computation ────────────────────────────────────────────────────

    def _ssm_kernel(self, L: int) -> torch.Tensor:
        """
        Compute the SSM convolution kernel K of shape (L, d_model).
        K[ℓ] = C · Ā^ℓ · B̄   (scalar per d_model after summing d_state)
        """
        A  = -torch.exp(self.A_log)                      # (d_model, d_state) negative
        dt = F.softplus(self.log_dt).unsqueeze(-1)        # (d_model, 1)

        # ZOH discretisation
        A_bar = torch.exp(A * dt)                         # (d_model, d_state)
        # B̄ ≈ dt * 1  (simplified; a full ZOH would use (A_bar-1)/A)
        B_bar = (A_bar - 1.0) / (A + 1e-8) * dt                      # (d_model, d_state)

        # Get C weights: reshape C_proj.weight to (d_model, d_model, d_state)
        # Use diagonal slice: (d_model, d_state)
        C = self.C_proj.weight.view(self.d_model, self.d_model, self.d_state)
        C_diag = C[torch.arange(self.d_model), torch.arange(self.d_model), :]  # (d_model, d_state)

        # Build kernel by accumulating A_bar^ℓ
        # kernel[ℓ, d] = sum_n  C_{d,n} * A_bar[d,n]^ℓ * B_bar[d,n]
        # We use a simple loop over L; for large L this is still O(L·d·N)
        # (the FFT below amortises the convolution itself).
        kernel = []
        power = torch.ones_like(A_bar)                    # A_bar^0
        # C is the C_proj weight reshaped: (d_model, d_model, d_state) — we take diagonal
        # For simplicity use sum-over-state approximation: k[ℓ,d] = Σ_n power[d,n]*B_bar[d,n]
        for _ in range(L):
            k_l = (C_diag * power * B_bar).sum(-1)                 # (d_model,)
            kernel.append(k_l)
            power = power * A_bar
        return torch.stack(kernel, dim=0)                 # (L, d_model)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        u : (B, L, d_model)
        returns y : (B, L, d_model)
        """
        B, L, D = u.shape

        # Gated input split
        gate, x = self.in_proj(u).chunk(2, dim=-1)       # each (B, L, d_model)
        x = F.silu(x)

        # SSM convolution via FFT
        K = self._ssm_kernel(L)                           # (L, d_model)
        fft_len = 2 * L
        # (B, d_model, L) for conv — rearrange
        x_f = torch.fft.rfft(x.transpose(1, 2), n=fft_len)   # (B, d_model, fft_len//2+1)
        k_f = torch.fft.rfft(K.t(), n=fft_len)               # (d_model, fft_len//2+1)
        y_f = x_f * k_f.unsqueeze(0)
        y   = torch.fft.irfft(y_f, n=fft_len)[..., :L]       # (B, d_model, L)
        y   = y.transpose(1, 2)                               # (B, L, d_model)

        # Skip + gate
        y = y + self.D * x
        y = y * torch.sigmoid(gate)

        return self.out_proj(y)


# ── SSM Block ─────────────────────────────────────────────────────────────────

class SSMBlock(nn.Module):
    """Pre-norm residual block: SSM layer + FFN."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 32,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ssm   = DiagonalSSMLayer(d_model, d_state)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ssm(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# ── SSM Next-Word-Prediction Model ────────────────────────────────────────────

class SSMNextWordPredictor(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model:    int = 256,
        d_state:    int = 32,
        num_layers: int = 4,
        ff_mult:    int = 4,
        dropout:    float = 0.1,
        pad_idx:    int = 0,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        self.embed     = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.drop      = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            SSMBlock(d_model, d_state, ff_mult, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying between embedding and LM head
        self.head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.01)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x      : (B, L)  token indices
        returns: (B, L, vocab_size)  logits
        """
        B, L = x.shape
        pos  = torch.arange(L, device=x.device).unsqueeze(0)   # (1, L)
        h    = self.drop(self.embed(x) + self.pos_embed(pos))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,   # (1, prompt_len)
        n_tokens:   int = 20,
        temperature: float = 1.0,
        top_k:      int = 0,
    ) -> torch.Tensor:
        """Autoregressive next-word generation from a prompt."""
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(n_tokens):
            logits = self.forward(ids)[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, 1)
            ids    = torch.cat([ids, next_t], dim=1)
        return ids




# """
# Word-level State Space Model for Next Word Prediction (NWP).

# Architecture:
#   Embedding → N × SSMBlock → LayerNorm → LM head

# Each SSMBlock contains:
#   - A causal SSM layer  (discretised diagonal-A recurrence via FFT convolution)
#   - A position-wise feed-forward network
#   - Pre-norm residual connections

# The SSM recurrence (continuous form):
#     x'(t) = A x(t) + B u(t)
#     y(t)  = C x(t)

# After Euler/ZOH discretisation with learnable step Δ:
#     ̄A = exp(Δ ⊙ A)
#     ̄B = (̄A - I) / A  ·  B        (simplified ZOH)
#     y_t = Σ_{k=0}^{t} C ̄A^k ̄B u_{t-k}   ← convolution!

# We compute this via real FFT for O(L log L) complexity.
# """
