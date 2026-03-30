import Levenshtein
# def levenshtein_distance(s1: str, s2: str) -> int:
#     if len(s1) < len(s2):
#         return levenshtein_distance(s2, s1)
#     if len(s2) == 0:
#         return len(s1)
        
#     previous_row = range(len(s2) + 1)
#     for i, c1 in enumerate(s1):
#         current_row = [i + 1]
#         for j, c2 in enumerate(s2):
#             insertions = previous_row[j + 1] + 1
#             deletions = current_row[j] + 1
#             substitutions = previous_row[j] + (c1 != c2)
#             current_row.append(min(insertions, deletions, substitutions))
#         previous_row = current_row
#     return previous_row[-1]



# def calculate_metrics(predictions: list[str], targets: list[str]) -> dict:
#     total_chars = 0
#     correct_chars = 0
    
#     total_words = 0
#     correct_words = 0
    
#     total_levenshtein = 0
    
#     for pred, tgt in zip(predictions, targets):
#         # Character Accuracy
#         min_len = min(len(pred), len(tgt))
#         correct_chars += sum(1 for c1, c2 in zip(pred[:min_len], tgt[:min_len]) if c1 == c2)
#         total_chars += max(len(pred), len(tgt))
        
#         # Word Accuracy
#         pred_words = pred.split()
#         tgt_words = tgt.split()
#         min_words = min(len(pred_words), len(tgt_words))
#         correct_words += sum(1 for w1, w2 in zip(pred_words[:min_words], tgt_words[:min_words]) if w1 == w2)
#         total_words += max(len(pred_words), len(tgt_words))
        
#         # Levenshtein Distance
#         total_levenshtein += levenshtein_distance(pred, tgt)
        
#     num_samples = len(predictions) if len(predictions) > 0 else 1
    
#     return {
#         "char_acc": correct_chars / total_chars if total_chars > 0 else 0.0,
#         "word_acc": correct_words / total_words if total_words > 0 else 0.0,
#         "avg_levenshtein": total_levenshtein / num_samples
#     }


def calculate_metrics(predictions, targets):
    char_acc = 0
    word_acc = 0
    total_lev = 0
    n = len(predictions)

    for p_str, t_str in zip(predictions, targets):
        # 1. Clean strings (remove special tokens like <SOS>, <EOS>, <PAD>)
        # Usually, your .decode() method might already handle this, 
        # but it's safer to ensure they are clean:
        p_clean = p_str.replace('<SOS>', '').replace('<EOS>', '').replace('<PAD>', '').strip()
        t_clean = t_str.replace('<SOS>', '').replace('<EOS>', '').replace('<PAD>', '').strip()

        # 2. Character Accuracy
        if len(t_clean) > 0:
            correct = sum(1 for a, b in zip(p_clean, t_clean) if a == b)
            char_acc += correct / max(len(t_clean), len(p_clean))

        # 3. Word Accuracy
        p_words = p_clean.split()
        t_words = t_clean.split()
        if len(t_words) > 0:
            correct_words = sum(1 for pw, tw in zip(p_words, t_words) if pw == tw)
            word_acc += correct_words / len(t_words)

        # 4. LEVENSHTEIN DISTANCE (Using the library)
        total_lev += Levenshtein.distance(p_clean, t_clean)

    return {
        'char_acc': char_acc / n,
        'word_acc': word_acc / n,
        'avg_levenshtein': total_lev / n
    }