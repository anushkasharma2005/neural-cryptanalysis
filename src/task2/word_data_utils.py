# """
# Word-level data utilities for Task 2:
#   - Next Word Prediction  (NWP / causal LM)
#   - Masked Language Model (MLM / BERT-style)

# Both tasks operate at the **word** level on plain.txt.
# """

import re
import random
from typing import List, Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader


# ── Special tokens ────────────────────────────────────────────────────────────
PAD_TOKEN  = "<PAD>"
UNK_TOKEN  = "<UNK>"
MASK_TOKEN = "<MASK>"
BOS_TOKEN  = "<BOS>"
EOS_TOKEN  = "<EOS>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, MASK_TOKEN, BOS_TOKEN, EOS_TOKEN]


# ── Word Vocabulary ───────────────────────────────────────────────────────────

class WordVocabulary:
    """
    Builds a word-level vocabulary with a minimum-frequency threshold.
    All rare words are mapped to <UNK>.
    """

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        for tok in SPECIAL_TOKENS:
            self._add(tok)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _add(self, word: str):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def build_from_texts(self, texts: List[str]):
        """Count frequencies then add words that meet min_freq."""
        from collections import Counter
        counter: Counter = Counter()
        for text in texts:
            counter.update(tokenize(text))
        for word, freq in counter.items():
            if freq >= self.min_freq:
                self._add(word)

    # ── Public API ────────────────────────────────────────────────────────────

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids = []
        if add_bos:
            ids.append(self.word2idx[BOS_TOKEN])
        for w in tokenize(text):
            ids.append(self.word2idx.get(w, self.word2idx[UNK_TOKEN]))
        if add_eos:
            ids.append(self.word2idx[EOS_TOKEN])
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        specials = set(SPECIAL_TOKENS)
        words = []
        for i in ids:
            w = self.idx2word.get(i, UNK_TOKEN)
            if skip_special and w in specials:
                continue
            words.append(w)
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.word2idx)

    # ── Index helpers ─────────────────────────────────────────────────────────

    @property
    def pad_idx(self)  -> int: return self.word2idx[PAD_TOKEN]
    @property
    def unk_idx(self)  -> int: return self.word2idx[UNK_TOKEN]
    @property
    def mask_idx(self) -> int: return self.word2idx[MASK_TOKEN]
    @property
    def bos_idx(self)  -> int: return self.word2idx[BOS_TOKEN]
    @property
    def eos_idx(self)  -> int: return self.word2idx[EOS_TOKEN]


# ── Tokeniser ─────────────────────────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """
    Simple whitespace + punctuation tokeniser.
    Lowercases and splits on non-alphanumeric characters,
    keeping contractions (don't → don t is acceptable for this task).
    """
    text = text.lower().strip()
    # Insert space around punctuation so they become separate tokens
    text = re.sub(r"([.,!?;:\"()\[\]{}<>])", r" \1 ", text)
    tokens = text.split()
    return [t for t in tokens if t]


# ── NWP Dataset ───────────────────────────────────────────────────────────────

class NWPDataset(Dataset):
    """
    Next Word Prediction (causal / auto-regressive).
    Each sample: (context_ids, target_ids) where target = context shifted left by 1.
    The sequence is chunked with a sliding window for data efficiency.
    """

    def __init__(
        self,
        token_ids: List[int],
        seq_len: int = 64,
        stride: Optional[int] = None,
    ):
        self.seq_len = seq_len
        stride = stride or seq_len // 2 # non-overlapping by default
        self.samples: List[Tuple[List[int], List[int]]] = []
        for start in range(0, len(token_ids) - seq_len, stride):
            chunk = token_ids[start : start + seq_len + 1]
            self.samples.append((chunk[:-1], chunk[1:]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ── MLM Dataset ───────────────────────────────────────────────────────────────

class MLMDataset(Dataset):
    """
    Masked Language Model (BERT-style).
    For each sample a random 15 % of tokens are selected:
      - 80 % of those are replaced with <MASK>
      - 10 % are replaced with a random vocabulary word
      - 10 % are left unchanged
    Only masked positions contribute to the loss (labels = -100 elsewhere).
    """

    def __init__(
        self,
        token_ids: List[int],
        vocab: WordVocabulary,
        seq_len: int = 64,
        mask_prob: float = 0.15,
        stride: Optional[int] = None,
        seed: int = 42,
    ):
        self.vocab = vocab
        self.mask_prob = mask_prob
        self.rng = random.Random(seed)
        stride = stride or seq_len // 2
        self.chunks: List[List[int]] = []
        for start in range(0, len(token_ids) - seq_len + 1, stride):
            self.chunks.append(token_ids[start : start + seq_len])

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int):
        tokens = list(self.chunks[idx])
        labels = [-100] * len(tokens)   # -100 = ignored by CrossEntropyLoss

        # Build list of maskable positions (skip special tokens)
        special_ids = {
            self.vocab.pad_idx, self.vocab.bos_idx,
            self.vocab.eos_idx, self.vocab.mask_idx,
        }
        maskable = [i for i, t in enumerate(tokens) if t not in special_ids]

        n_mask = max(1, int(len(maskable) * self.mask_prob))
        chosen = self.rng.sample(maskable, min(n_mask, len(maskable)))

        for pos in chosen:
            labels[pos] = tokens[pos]   # store true label
            r = self.rng.random()
            if r < 0.80:
                tokens[pos] = self.vocab.mask_idx          # [MASK]
            elif r < 0.90:
                tokens[pos] = self.rng.randint(            # random word
                    len(SPECIAL_TOKENS), len(self.vocab) - 1
                )
            # else: keep original (10 %)

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


# ── DataLoader builders ───────────────────────────────────────────────────────

def _nwp_collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def _mlm_collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def build_nwp_loaders(
    plain_lines: List[str],
    vocab: WordVocabulary,
    seq_len: int = 64,
    batch_size: int = 64,
    train_ratio: float = 0.90,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Flatten corpus → encode → NWP DataLoaders."""
    token_ids = []
    for line in plain_lines:
        token_ids += vocab.encode(line, add_bos=True, add_eos=True)

    split = int(len(token_ids) * train_ratio)
    train_ds = NWPDataset(token_ids[:split], seq_len)
    val_ds   = NWPDataset(token_ids[split:], seq_len)

    kw = dict(batch_size=batch_size, collate_fn=_nwp_collate,
              num_workers=num_workers, pin_memory=False)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
    )


def build_mlm_loaders(
    plain_lines: List[str],
    vocab: WordVocabulary,
    seq_len: int = 64,
    batch_size: int = 64,
    train_ratio: float = 0.90,
    mask_prob: float = 0.15,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Flatten corpus → encode → MLM DataLoaders."""
    token_ids = []
    for line in plain_lines:
        token_ids += vocab.encode(line, add_bos=True, add_eos=True)

    split = int(len(token_ids) * train_ratio)
    train_ds = MLMDataset(token_ids[:split], vocab, seq_len, mask_prob, seed=42, stride= seq_len//2)
    val_ds   = MLMDataset(token_ids[split:], vocab, seq_len, mask_prob, seed=99, stride= seq_len//2)

    kw = dict(batch_size=batch_size, collate_fn=_mlm_collate,
              num_workers=num_workers, pin_memory=False)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
    )


def load_and_build_vocab(
    plain_path: str,
    min_freq: int = 2,
) -> Tuple[List[str], WordVocabulary]:
    """Read plain.txt and return (lines, vocabulary)."""
    with open(plain_path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    vocab = WordVocabulary(min_freq=min_freq)
    vocab.build_from_texts(lines)
    return lines, vocab
