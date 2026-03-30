# """
# Perplexity and evaluation utilities for Task 2 language models.

# Perplexity (PPL) = exp( H )   where H = average negative log-likelihood per token.

# For NWP  : H is computed over all non-padding next-word positions.
# For MLM  : H is computed only over the masked positions (labels ≠ -100).
# """

import math
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ── Core metric functions ─────────────────────────────────────────────────────

def compute_perplexity(avg_nll: float) -> float:
    """Convert average negative log-likelihood to perplexity."""
    return math.exp(min(avg_nll, 100.0))   # clamp to avoid overflow


@torch.no_grad()
def nwp_perplexity(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pad_idx: int = 0,
) -> Dict[str, float]:
    """
    Compute perplexity for a Next-Word-Prediction model.

    The model is called with the input sequence and must return
    logits of shape (B, L, vocab_size).
    Target = input shifted left by one (stored in loader's y).
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)                              # (B, L, V)

        # Flatten for cross-entropy
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=pad_idx,
            reduction="sum",
        )
        n_tokens = (y != pad_idx).sum().item()
        total_nll    += loss.item()
        total_tokens += n_tokens

    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "avg_nll":    avg_nll,
        "perplexity": compute_perplexity(avg_nll),
        "total_tokens": total_tokens,
    }


@torch.no_grad()
def mlm_perplexity(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Compute masked perplexity for an MLM model.

    Labels are -100 for non-masked positions (ignored by CE loss).
    Only masked positions contribute to perplexity.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)                              # (B, L, V)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_tokens = (y != -100).sum().item()
        total_nll    += loss.item()
        total_tokens += n_tokens

    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "avg_nll":    avg_nll,
        "perplexity": compute_perplexity(avg_nll),
        "total_masked_tokens": total_tokens,
    }


# ── Epoch helpers ─────────────────────────────────────────────────────────────

def nwp_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pad_idx: int = 0,
    clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=pad_idx,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def mlm_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


# ── Comparison table printer ──────────────────────────────────────────────────

def print_comparison_table(results: Dict[str, Dict]) -> None:
    """Pretty-print a comparison table for multiple models."""
    header = f"{'Model':<20} | {'Task':<4} | {'Val Loss':>9} | {'Perplexity':>11} | {'Tokens':>10}"
    sep    = "-" * len(header)
    print("\n" + "=" * len(header))
    print("TASK 2 – MODEL COMPARISON (Word-Level)")
    print("=" * len(header))
    print(header)
    print(sep)
    for name, m in results.items():
        task     = m.get("task", "?")
        val_loss = m.get("avg_nll", float("nan"))
        ppl      = m.get("perplexity", float("nan"))
        n_tok    = m.get("total_tokens", m.get("total_masked_tokens", "?"))
        print(f"{name:<20} | {task:<4} | {val_loss:>9.4f} | {ppl:>11.2f} | {str(n_tok):>10}")
    print("=" * len(header) + "\n")
