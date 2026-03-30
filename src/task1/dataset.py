import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import re
import unicodedata
from tqdm import tqdm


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

    # def decode(self, ids: list[int]) -> str:
    #     # Ignore special tokens when decoding to string
    #     chars = [self.id2char.get(i, self.unk_token) for i in ids if i > 3]
    #     return "".join(chars)
    def decode(self, ids: list[int]) -> str:
        chars = []
        for i in ids:
            if i == self.char2id[self.eos_token]: # Stop at <EOS>
                break
            if i > 3: # Only append actual characters, skip <PAD>, <UNK>, <SOS>
                chars.append(self.id2char.get(i, self.unk_token))
        return "".join(chars)


class CipherDataset(Dataset):
    def __init__(self, plain_texts: list[str], cipher_texts: list[str], plain_vocab: CharVocab, cipher_vocab: CharVocab, max_len: int = None):
        self.plain_texts = plain_texts
        self.cipher_texts = cipher_texts
        self.plain_vocab = plain_vocab
        self.cipher_vocab = cipher_vocab

        self.max_len = max_len

        self.samples = []
            
        print(f"Pre-parsing {len(plain_texts)} samples...")
        
        # Do all the work here once
        for p_text, c_text in tqdm(zip(plain_texts, cipher_texts), total=len(plain_texts)):
            # 1. Encode Source (Cipher) - Note: c_text is already a list of tokens from parse_cipher
            src_ids = cipher_vocab.encode(c_text, add_sos=False, add_eos=True)
            
            # 2. Encode Target (Plain)
            tgt_ids = plain_vocab.encode(p_text, add_sos=True, add_eos=True)

            # 3. Truncation logic
            if max_len is not None:
                if len(src_ids) > max_len:
                    src_ids = src_ids[:max_len - 1] + [cipher_vocab.char2id['<EOS>']]
                if len(tgt_ids) > max_len:
                    tgt_ids = tgt_ids[:max_len - 1] + [plain_vocab.char2id['<EOS>']]

            # 4. Store as ready-to-use tensors
            self.samples.append((
                torch.tensor(src_ids, dtype=torch.long),
                torch.tensor(tgt_ids, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.plain_texts)

    def __getitem__(self, idx):
        # # Source (Cipher) - Add EOS to know when the string ends
        # src = self.cipher_vocab.encode(self.cipher_texts[idx], add_sos=False, add_eos=True)
        # # Target (Plain) - Add EOS. (SOS is added dynamically in the Decoder loop)
        # tgt = self.plain_vocab.encode(self.plain_texts[idx], add_sos=False, add_eos=True)
        
        # return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)
        return self.samples[idx]



## after some dataset staring , figured: '9' → space, 2-digit numbers → chars
def parse_cipher(text: str) -> list[str]:
    """Parses cipher text: '9' becomes a standalone token, otherwise grabs 2 chars."""
    tokens = []
    i = 0
    while i < len(text):
        if text[i] == '9':
            tokens.append('99')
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




	

def get_teacher_forcing_ratio(current_epoch, total_epochs, start_ratio=0.9, end_ratio=0.1):
    """
    Linearly decreases the teacher forcing ratio from start_ratio to end_ratio.
    """
    decay_rate = (start_ratio - end_ratio) / total_epochs
    ratio = start_ratio - (decay_rate * current_epoch)
    return max(end_ratio, ratio) # Ensure it doesn't drop below the end_ratio

	

 