import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import wandb
from tqdm import tqdm

from src.task1.dataset import CharVocab, CipherDataset, collate_fn, load_text_data , parse_cipher
from src.task1.lstm_model import LSTMSeq2Seq
from src.task1.metrics import calculate_metrics

def main(config_path: str, mode: str):
    # 1. Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cpu') # Running on i7 CPU
    
    # 2. Load data and build vocabularies
    plain_texts = load_text_data(config.get('plain_path', 'data/plain.txt'))
    cipher_texts = load_text_data(config.get('cipher_path', 'data/cipher_00.txt'))
    
    cipher_texts = [parse_cipher(text) for text in cipher_texts]


    plain_vocab = CharVocab()
    plain_vocab.build_vocab(plain_texts)
    
    cipher_vocab = CharVocab()
    cipher_vocab.build_vocab(cipher_texts)
    
    # Create dataset and split
    dataset = CipherDataset(plain_texts, cipher_texts, plain_vocab, cipher_vocab)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 32), shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config.get('batch_size', 32), shuffle=False, collate_fn=collate_fn)
    
    # 3. Initialize Model
    model = LSTMSeq2Seq(
        src_vocab_size=cipher_vocab.vocab_size,
        tgt_vocab_size=plain_vocab.vocab_size,
        embed_dim=config.get('embed_dim', 64),
        hidden_size=config.get('hidden_size', 128),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.1),
        pad_idx=cipher_vocab.char2id['<PAD>'],
        sos_idx=cipher_vocab.char2id['<SOS>'],
        eos_idx=cipher_vocab.char2id['<EOS>']
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=plain_vocab.char2id['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=config.get('lr', 0.001))
    
    # 4. Training Loop
    if mode in ['train', 'both']:
        wandb.init(project="inlp-assignment3", name="lstm-task1", entity="inlp-assignment3", config=config)
        
        epochs = config.get('epochs', 10)
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            
            for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                src, tgt = src.to(device), tgt.to(device)
                
                optimizer.zero_grad()
                output = model(src, tgt, teacher_forcing_ratio=0.5)
                
                # Slicing the sequence dimension (dim=1) to skip the <SOS> token
                output = output[:, 1:, :] 
                tgt = tgt[:, 1:]
                
                # Transpose to [batch, vocab_size, seq_len] for PyTorch CrossEntropyLoss
                output = output.transpose(1, 2)
                
                loss = criterion(output, tgt)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            wandb.log({"train_loss": avg_loss})
            print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f}")
            
            torch.save(model.state_dict(), "lstm_model.pt")
            
        wandb.finish()
        print("Training complete. Model saved to lstm_model.pt")

    # 5. Evaluation Loop
    if mode in ['evaluate', 'both']:
        print("Starting Evaluation...")
        if mode == 'evaluate':
            try:
                model.load_state_dict(torch.load("lstm_model.pt", map_location=device))
            except FileNotFoundError:
                print("No trained model found! Please train first.")
                return
                
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for src, tgt in tqdm(val_loader, desc="Evaluating"):
                src, tgt = src.to(device), tgt.to(device)
                
                output = model(src, tgt, teacher_forcing_ratio=0.0)
                pred_ids = output.argmax(dim=1) 
                
                for p_ids, t_ids in zip(pred_ids.tolist(), tgt.tolist()):
                    predictions.append(plain_vocab.decode(p_ids))
                    targets.append(plain_vocab.decode(t_ids))
        
        metrics = calculate_metrics(predictions, targets)
        print("\n--- Evaluation Results ---")
        print(f"Character Accuracy: {metrics['char_acc'] * 100:.2f}%")
        print(f"Word Accuracy:      {metrics['word_acc'] * 100:.2f}%")
        print(f"Avg Levenshtein:    {metrics['avg_levenshtein']:.2f}")
        
        print("\nSample Decryption:")
        print(f"Target: {targets[0]}")
        print(f"Pred:   {predictions[0]}")