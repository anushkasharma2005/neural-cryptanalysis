# """
# SSM Training Script — Next-Word Prediction (Task 2)
# ────────────────────────────────────────────────────
# Entry point called by main.py:
#     python main.py task2_ssm --config config/task2/ssm.yaml --mode [train|evaluate|both]

# All heavy lifting is in:
#     src/task2/word_data_utils.py   (data + vocab)
#     src/task2/ssm_nwp.py           (model)
#     src/task2/lm_metrics.py        (metrics + train epoch)
# """

import os
import pickle
import time
import yaml
import tqdm 
import wandb

import torch

from src.task2.word_data_utils import load_and_build_vocab, build_nwp_loaders
from src.task2.ssm_nwp         import SSMNextWordPredictor
from src.task2.lm_metrics      import (
    nwp_train_epoch,
    nwp_perplexity,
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
    return SSMNextWordPredictor(
        vocab_size  = vocab_size,
        d_model     = mcfg["d_model"],
        d_state     = mcfg["d_state"],
        num_layers  = mcfg["num_layers"],
        ff_mult     = mcfg["ff_mult"],
        dropout     = mcfg["dropout"],
        pad_idx     = pad_idx,
        max_seq_len = cfg["data"]["seq_len"] + 10,
    ).to(device)


def generation_demo(model, vocab, prompt: str, n_tokens: int, device):
    ids = vocab.encode(prompt)
    src = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    out = model.generate(src, n_tokens=n_tokens, temperature=0.9, top_k=10)
    print("\n── SSM Generation Demo ─────────────────────────────────────")
    print(f"  Prompt : {prompt}")
    print(f"  Output : {vocab.decode(out[0].tolist())}")
    print()


# ── Train ──────────────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    device = get_device()
    print(f"[device] {device}")

    wandb.init(project="inlp-assignment3",name="ssm-task2_colab", entity="inlp-assignment3", config=cfg)

    lines, vocab = get_vocab_and_lines(cfg)
    train_loader, val_loader = build_nwp_loaders(
        lines, vocab,
        seq_len     = cfg["data"]["seq_len"],
        batch_size  = cfg["training"]["batch_size"],
        train_ratio = cfg["data"]["train_split"],
    )
    print(f"[data]  train={len(train_loader):,} batches  |  val={len(val_loader):,} batches")

    model    = build_model(cfg, len(vocab), vocab.pad_idx, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] SSMNextWordPredictor  params={n_params:,}")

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
        train_loss = nwp_train_epoch(
            model, train_loader, optimizer, device, vocab.pad_idx, tcfg["clip"]
        )
        val_metrics = nwp_perplexity(model, val_loader, device, vocab.pad_idx)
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
    _, val_loader = build_nwp_loaders(
        lines, vocab,
        seq_len     = cfg["data"]["seq_len"],
        batch_size  = cfg["training"]["batch_size"],
        train_ratio = cfg["data"]["train_split"],
    )

    model = build_model(cfg, len(vocab), vocab.pad_idx, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"[eval]  loaded {ckpt_path}")

    metrics = nwp_perplexity(model, val_loader, device, vocab.pad_idx)
    print_comparison_table({"SSM (NWP)": {**metrics, "task": "NWP"}})

    # Optional generation demo from config
    demo    = cfg.get("demo", {})
    prompt  = demo.get("prompt", "the dominion fleet")
    n_toks  = demo.get("n_tokens", 20)
    generation_demo(model, vocab, prompt, n_toks, device)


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