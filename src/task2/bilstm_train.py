"""
BiLSTM Training Script — Masked Language Modelling (Task 2)
────────────────────────────────────────────────────────────
Entry point called by main.py:
    python main.py task2_bilstm --config config/task2/bilstm.yaml --mode [train|evaluate|both]

All heavy lifting is in:
    src/task2/word_data_utils.py   (data + vocab)
    src/task2/bilstm_mlm.py        (model)
    src/task2/lm_metrics.py        (metrics + train epoch)
"""

import os
import pickle
import time
import yaml
import wandb

import torch

from src.task2.word_data_utils import load_and_build_vocab, build_mlm_loaders
from src.task2.bilstm_mlm      import BiLSTMMLM
from src.task2.lm_metrics      import (
    mlm_train_epoch,
    mlm_perplexity,
    compute_perplexity,
    print_comparison_table,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_vocab_and_lines(cfg: dict):
    """Load corpus, build vocabulary, persist it to disk."""
    vocab_path  = cfg["data"]["vocab_path"]
    corpus_path = cfg["data"]["corpus_path"]
    lines, vocab = load_and_build_vocab(corpus_path, min_freq=cfg["data"]["min_freq"])
    os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"[vocab] size={len(vocab):,}  →  saved to {vocab_path}")
    return lines, vocab


def build_model(cfg: dict, vocab_size: int, pad_idx: int, device: torch.device):
    mcfg = cfg["model"]
    return BiLSTMMLM(
        vocab_size  = vocab_size,
        embed_dim   = mcfg["embed_dim"],
        hidden_size = mcfg["hidden_size"],
        num_layers  = mcfg["num_layers"],
        dropout     = mcfg["dropout"],
        pad_idx     = pad_idx,
    ).to(device)


def mlm_demo(model, vocab, sentence: str, mask_word_idx: int, device):
    """Show top-5 predictions for one masked word position."""
    words = sentence.split()
    if mask_word_idx >= len(words):
        return
    original = words[mask_word_idx]
    words[mask_word_idx] = "<MASK>"
    ids      = vocab.encode(" ".join(words))
    mask_pos = [i for i, t in enumerate(ids) if t == vocab.mask_idx]
    if not mask_pos:
        return
    preds = model.predict_masked(ids, mask_pos[:1], device, top_k=5)
    print("\n── Bi-LSTM MLM Demo ─────────────────────────────────────────")
    print(f"  Original : {sentence}")
    print(f"  Masked   : {' '.join(words)}")
    for pos, top in preds:
        print(f"  Top predictions for position {pos}  (true: '{original}'):")
        for word_id, prob in top:
            word = vocab.idx2word.get(word_id, "<UNK>")
            print(f"    {word:20s}  {prob*100:5.1f}%")
    print()


# ── Train ──────────────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    device = get_device()
    print(f"[device] {device}")

    wandb.init(project="inlp-assignment3",name="bilstm-task2_colab", entity="inlp-assignment3", config=cfg)

    lines, vocab = get_vocab_and_lines(cfg)
    train_loader, val_loader = build_mlm_loaders(
        lines, vocab,
        seq_len     = cfg["data"]["seq_len"],
        batch_size  = cfg["training"]["batch_size"],
        train_ratio = cfg["data"]["train_split"],
        mask_prob   = cfg["model"]["mask_prob"],
    )
    print(f"[data]  train={len(train_loader):,} batches  |  val={len(val_loader):,} batches"
          f"  |  mask_prob={cfg['model']['mask_prob']}")

    model    = build_model(cfg, len(vocab), vocab.pad_idx, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] BiLSTMMLM  params={n_params:,}")

    tcfg      = cfg["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tcfg["epochs"], eta_min=tcfg["lr"] * 0.05
    )

    ckpt_path  = tcfg["checkpoint_path"]
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    best_loss  = float("inf")
    no_improve = 0
    patience   = tcfg.get("patience", 7)

    for epoch in range(1, tcfg["epochs"] + 1):
        t0         = time.time()
        train_loss = mlm_train_epoch(
            model, train_loader, optimizer, device, tcfg["clip"]
        )
        val_metrics = mlm_perplexity(model, val_loader, device)
        scheduler.step()

        wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_metrics['avg_nll'],"val_perplexity": val_metrics['perplexity'], "learning_rate": optimizer.param_groups[0]['lr']})

        print(
            f"[epoch {epoch:>3}/{tcfg['epochs']}]"
            f"  train_nll={train_loss:.4f}"
            f"  val_nll={val_metrics['avg_nll']:.4f}"
            f"  val_ppl={val_metrics['perplexity']:8.2f}"
            f"  lr={optimizer.param_groups[0]['lr']:.2e}"
            f"  {time.time()-t0:.1f}s"
        )

        if val_metrics["avg_nll"] < best_loss:
            best_loss  = val_metrics["avg_nll"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ↳ new best  val_ppl={val_metrics['perplexity']:.2f}  →  {ckpt_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  ↳ early stopping at epoch {epoch}")
                break

    wandb.finish()
    print(f"\n[train] done  best_val_ppl={compute_perplexity(best_loss):.2f}")


# ── Evaluate ───────────────────────────────────────────────────────────────────

def evaluate(cfg: dict) -> None:
    device    = get_device()
    ckpt_path = cfg["training"]["checkpoint_path"]

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Run with --mode train first."
        )

    lines, vocab  = get_vocab_and_lines(cfg)
    _, val_loader = build_mlm_loaders(
        lines, vocab,
        seq_len     = cfg["data"]["seq_len"],
        batch_size  = cfg["training"]["batch_size"],
        train_ratio = cfg["data"]["train_split"],
        mask_prob   = cfg["model"]["mask_prob"],
    )

    model = build_model(cfg, len(vocab), vocab.pad_idx, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"[eval]  loaded {ckpt_path}")

    metrics = mlm_perplexity(model, val_loader, device)
    print_comparison_table({"Bi-LSTM (MLM)": {**metrics, "task": "MLM"}})

    # Optional MLM demo from config
    demo     = cfg.get("demo", {})
    sentence = demo.get("sentence", "the dominion fleet attacked the outpost")
    word_idx = demo.get("mask_word_idx", 2)
    mlm_demo(model, vocab, sentence, word_idx, device)


# ── Entry point ────────────────────────────────────────────────────────────────

def main(config_path: str, mode: str = "evaluate") -> None:
    cfg = load_config(config_path)
    if mode == "train":
        train(cfg)
    elif mode == "evaluate":
        evaluate(cfg)
    elif mode == "both":
        train(cfg)
        evaluate(cfg)
    else:
        raise ValueError(f"Unknown mode {mode!r}. Choose train / evaluate / both.")