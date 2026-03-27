import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import re
import unicodedata



class CharVocab:
    def __init__(self):
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.sos_token = "<SOS>"
        self.eos_token = "<EOS>"
        self.char2id = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.sos_token: 2,
            self.eos_token: 3
        }
        self.id2char = {v: k for k, v in self.char2id.items()}
        self.vocab_size = 4

    def build_vocab(self, texts: list[str]):
        for text in texts:
            for char in text:
                if char not in self.char2id:
                    self.char2id[char] = self.vocab_size
                    self.id2char[self.vocab_size] = char
                    self.vocab_size += 1

    def encode(self, text: str, add_sos: bool = False, add_eos: bool = False) -> list[int]:
        ids = []
        if add_sos:
            ids.append(self.char2id[self.sos_token])
        ids.extend([self.char2id.get(c, self.char2id[self.unk_token]) for c in text])
        if add_eos:
            ids.append(self.char2id[self.eos_token])
        return ids

    def decode(self, ids: list[int]) -> str:
        # Ignore special tokens when decoding to string
        chars = [self.id2char.get(i, self.unk_token) for i in ids if i > 3]
        return "".join(chars)


class CipherDataset(Dataset):
    def __init__(self, plain_texts: list[str], cipher_texts: list[str], plain_vocab: CharVocab, cipher_vocab: CharVocab):
        self.plain_texts = plain_texts
        self.cipher_texts = cipher_texts
        self.plain_vocab = plain_vocab
        self.cipher_vocab = cipher_vocab

    def __len__(self):
        return len(self.plain_texts)

    def __getitem__(self, idx):
        # Source (Cipher) - Add EOS to know when the string ends
        src = self.cipher_vocab.encode(self.cipher_texts[idx], add_sos=False, add_eos=True)
        # Target (Plain) - Add EOS. (SOS is added dynamically in the Decoder loop)
        tgt = self.plain_vocab.encode(self.plain_texts[idx], add_sos=False, add_eos=True)
        
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)



## after some dataset staring , figured: '9' → space, 2-digit numbers → chars
def parse_cipher(text: str) -> list[str]:
    """Parses cipher text: '9' becomes a standalone token, otherwise grabs 2 chars."""
    tokens = []
    i = 0
    while i < len(text):
        if text[i] == '9':
            tokens.append('9')
            i += 1
        else:
            tokens.append(text[i:i+2])
            i += 2
    return tokens





def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    # Pad sequences to the maximum length in the batch
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    return src_padded, tgt_padded

def load_text_data(file_path: str) -> list[str]:
    with open(file_path, 'r', encoding='utf-8') as f:
        # Read lines and ignore empty ones
        lines = [line.strip() for line in f if line.strip()]
    lines = [normalize_text(line) for line in lines if line]
    return lines


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text