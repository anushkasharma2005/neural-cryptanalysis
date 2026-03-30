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
    
    # device = torch.device('cpu') # Running on i7 CPU
	
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}") 
    

    # 2. Load data and build vocabularies
    plain_texts = load_text_data(config.get('plain_path', 'data/plain.txt'))
    cipher_texts = load_text_data(config.get('cipher_path', 'data/cipher_00.txt'))

    # max_lines = config.get("max_lines", None)
    # if max_lines is not None:
    #     max_lines = int(max_lines)
    #     plain_texts = plain_texts[:max_lines]
    #     cipher_texts = cipher_texts[:max_lines]

    cipher_texts = [parse_cipher(text) for text in cipher_texts]
    

    plain_vocab = CharVocab()
    plain_vocab.build_vocab(plain_texts)
    
    cipher_vocab = CharVocab()
    cipher_vocab.build_vocab(cipher_texts)
    
    # Create dataset and split
    dataset = CipherDataset(plain_texts, cipher_texts, plain_vocab, cipher_vocab, max_len=config.get('max_len', 300))
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 128), shuffle=True, collate_fn=collate_fn, num_workers=4,pin_memory=True)
    val_loader = DataLoader( val_dataset, batch_size=config.get('batch_size', 128), shuffle=False, collate_fn=collate_fn,num_workers=2,pin_memory=True)
    
    # 3. Initialize Model
    model = LSTMSeq2Seq(
        src_vocab_size=cipher_vocab.vocab_size,
        tgt_vocab_size=plain_vocab.vocab_size,
        embed_dim=config.get('embed_dim', 64),
        hidden_size=config.get('hidden_size', 128),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.1),
        pad_idx=plain_vocab.char2id['<PAD>'],
        # sos_idx=cipher_vocab.char2id['<SOS>'],
        sos_idx=plain_vocab.char2id['<SOS>'],
        # eos_idx=cipher_vocab.char2id['<EOS>']
        eos_idx=plain_vocab.char2id['<EOS>']
    ).to(device)

    model = torch.jit.script(model)
    
    criterion = nn.CrossEntropyLoss(ignore_index=plain_vocab.char2id['<PAD>'])

    # a small weight_decay (L2 regularization) to prevent weights from growing too large
    optimizer = optim.Adam(model.parameters(), lr=config.get('lr', 0.001), weight_decay=1e-5)
    
    # 4. Training Loop
    if mode in ['train', 'both']:
        wandb.init(project="inlp-assignment3", name="lstm-task1_kaggle", entity="inlp-assignment3", config=config)
        
        epochs = config.get('epochs', 10)

        #to avoid overfitting: early stop
        patience = config.get('patience',3) 
        patience_counter = 0

        best_val_loss = float("inf")


        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            
            for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                src, tgt = src.to(device), tgt.to(device)
                
                optimizer.zero_grad()

                current_ratio = get_teacher_forcing_ratio(epoch, epochs)
                output = model(src, tgt, teacher_forcing_ratio=current_ratio) 
                # output = model(src, tgt, teacher_forcing_ratio=0.5)
                
                # # Slicing the sequence dimension (dim=1) to skip the <SOS> token
                # output = output[:, 1:, :] 
                tgt = tgt[:, 1:]
                
                # Transpose to [batch, vocab_size, seq_len] for PyTorch CrossEntropyLoss
                output = output.transpose(1, 2)

                min_len = min(output.size(2), tgt.size(1))
                loss = criterion(output[:, :, :min_len], tgt[:, :min_len])
                
                # loss = criterion(output, tgt)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
            
            # avg_loss = epoch_loss / len(train_loader)
            # wandb.log({"train_loss": avg_loss})
            # print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f}")
            
            # torch.save(model.state_dict(), "lstm_model.pt")

            avg_loss = epoch_loss / len(train_loader)
            # wandb.log({"train_loss": avg_loss})
            print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f}")

            # Save checkpoint
            torch.save(model.state_dict(), "rnn_model_latest.pt")
            avg_train_loss = epoch_loss / len(train_loader)

            #------ validation --------------------------------------
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for src_val, tgt_val in val_loader:
                    src_val, tgt_val = src_val.to(device), tgt_val.to(device)
                    
                    output_val = model(src_val, tgt_val, teacher_forcing_ratio=0.0)
                    # output_val = output_val[:, 1:, :].transpose(1, 2)
                    output_val = output_val.transpose(1, 2)
                    
                    target_val = tgt_val[:, 1:]
                    # v_loss = criterion(output_val, tgt_val)
                    min_len = min(output_val.size(2), target_val.size(1))
                    
                    v_loss = criterion(output_val[:, :, :min_len], target_val[:, :min_len])
                    val_loss += v_loss.item()

            avg_val_loss = val_loss / len(val_loader)

            wandb.log({"train_loss": avg_train_loss, "val_loss": avg_val_loss})
            print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

            # always save latest
            torch.save(model.state_dict(), "lstm_model_latest.pt")

            # save best + patience
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), "lstm_model_best.pt")
                print("  -> Best model saved!")
            else:
                patience_counter += 1
                print(f"  -> No improvement. Patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("Early stopping triggered!")
                    break

            
        wandb.finish()
        print("Training complete. Model saved to lstm_model_best.pt")

    # 5. Evaluation Loop
    if mode in ['evaluate', 'both']:
        print("Starting Evaluation...")
        if mode == 'evaluate':
            try:
                model.load_state_dict(torch.load("lstm_model_best.pt", map_location=device))
                print("Loaded 'lstm_model_best.pt' for evaluation.")
            except FileNotFoundError:
                try:
                    model.load_state_dict(torch.load("lstm_model_latest.pt", map_location=device))
                    print("Best model not found. Loaded 'lstm_model_latest.pt' for evaluation.")
                except FileNotFoundError:
                    if mode == 'evaluate':
                        print("No trained model found! Please train first.")
                        return
                    else:
                        print("No checkpoints found. Using current model weights in memory.")
                
                
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for src, tgt in tqdm(val_loader, desc="Evaluating"):
                src, tgt = src.to(device), tgt.to(device)
                
                output = model(src, tgt, teacher_forcing_ratio=0.0)
                # pred_ids = output.argmax(dim=-1) #--- before attention
                pred_ids = model.decode_greedy(src, max_len=300)
                
                for p_ids, t_ids in zip(pred_ids.tolist(), tgt.tolist()):
                    predictions.append(plain_vocab.decode(p_ids))
                    targets.append(plain_vocab.decode(t_ids[1:])) 
        
        metrics = calculate_metrics(predictions, targets)
        print("\n--- Evaluation Results ---")
        print(f"Character Accuracy: {metrics['char_acc'] * 100:.2f}%")
        print(f"Word Accuracy:      {metrics['word_acc'] * 100:.2f}%")
        print(f"Avg Levenshtein:    {metrics['avg_levenshtein']:.2f}")
        
        print("\nSample Decryption:")
        print(f"Target: {targets[0]}")
        print(f"Pred:   {predictions[0]}")
