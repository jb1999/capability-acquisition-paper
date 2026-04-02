"""Evaluation for algorithmic tasks.

Per-task×level: exact-match accuracy, token-level accuracy, mean log-prob of
correct output tokens, per-item correctness flags.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F

from geometric.algo.tokenizer import AlgoTokenizer
from geometric.algo.model import AlgoTransformer
from geometric.algo import MAX_SEQ_LEN, TASK_NAMES, TASK_LEVELS


class PrecomputedTestSet:
    """Pre-encode test data once for fast repeated evaluation."""

    def __init__(
        self,
        test_data: dict[tuple[str, int], list[tuple[str, str]]],
        tokenizer: AlgoTokenizer,
    ):
        self.tokenizer = tokenizer
        self.keys = []      # "TASK_LN" label for each sample
        self.input_ids = []  # flat list of token ID sequences
        self.ans_start = []  # answer start position for each sample
        self.ans_len = []    # answer length for each sample
        self.key_to_indices = {}  # "TASK_LN" -> list of indices

        eq_id = tokenizer.token_to_id["="]
        space_id = tokenizer.token_to_id[" "]
        idx = 0

        for (task, level), samples in sorted(test_data.items()):
            key = f"{task}_L{level}"
            indices = []

            for full_text, answer_text in samples:
                ids = tokenizer.encode(full_text)
                ids = tokenizer.pad(ids, MAX_SEQ_LEN)

                # Find answer start
                ans_start = MAX_SEQ_LEN  # default: invalid
                for j in range(len(ids) - 1):
                    if ids[j] == eq_id and j + 1 < len(ids) and ids[j + 1] == space_id:
                        ans_start = j + 2
                        break

                answer_ids = tokenizer.encode(answer_text, add_bos=False, add_eos=False)

                self.input_ids.append(ids)
                self.ans_start.append(ans_start)
                self.ans_len.append(len(answer_ids))
                self.keys.append(key)
                indices.append(idx)
                idx += 1

            self.key_to_indices[key] = indices

        self.input_ids_tensor = torch.tensor(self.input_ids)
        self.n_samples = len(self.input_ids)

    def get_task_keys(self) -> list[str]:
        return sorted(self.key_to_indices.keys())


@torch.no_grad()
def evaluate_all_tasks(
    model: AlgoTransformer,
    test_data: dict[tuple[str, int], list[tuple[str, str]]] | PrecomputedTestSet,
    tokenizer: AlgoTokenizer,
    device: str = "cuda",
    batch_size: int = 512,
) -> dict:
    """Evaluate on all task×level combinations in large batches.

    Accepts either raw test_data dict or PrecomputedTestSet (faster for repeated calls).
    Returns dict mapping "TASK_L{level}" -> evaluation results.
    """
    model.eval()

    if not isinstance(test_data, PrecomputedTestSet):
        test_data = PrecomputedTestSet(test_data, tokenizer)

    n = test_data.n_samples
    all_input_ids = test_data.input_ids_tensor

    # Run forward in large batches across ALL tasks at once
    all_preds = torch.zeros(n, MAX_SEQ_LEN, dtype=torch.long)
    all_log_probs_full = torch.zeros(n, MAX_SEQ_LEN)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_ids = all_input_ids[start:end].to(device)
        logits, _ = model(batch_ids)  # (B, T, V)

        preds = logits.argmax(dim=-1).cpu()  # (B, T)
        log_probs = F.log_softmax(logits, dim=-1)

        # Gather log-probs for the actual target tokens (shifted by 1)
        targets = batch_ids[:, 1:]  # (B, T-1)
        # log_probs at position t predicts token at position t+1
        lp = log_probs[:, :-1]  # (B, T-1, V)
        target_lp = lp.gather(2, targets.unsqueeze(-1)).squeeze(-1).cpu()  # (B, T-1)

        all_preds[start:end, :] = preds
        # Store target log-probs (shifted: position i stores log-prob of predicting token at i+1)
        all_log_probs_full[start:end, :MAX_SEQ_LEN - 1] = target_lp

    # Now aggregate per task×level
    results = {}
    for key, indices in sorted(test_data.key_to_indices.items()):
        n_correct = 0
        tok_correct = 0
        tok_total = 0
        log_prob_sum = 0.0
        per_item = []

        for idx in indices:
            ans_start = test_data.ans_start[idx]
            ans_len = test_data.ans_len[idx]
            ans_end = ans_start + ans_len

            if ans_end > MAX_SEQ_LEN or ans_start >= MAX_SEQ_LEN:
                per_item.append(False)
                tok_total += max(ans_len, 1)
                continue

            # Predictions: logits at position (ans_start-1) predict token at ans_start
            pred_tokens = all_preds[idx, ans_start - 1 : ans_end - 1]
            actual_tokens = all_input_ids[idx, ans_start : ans_end]

            match = (pred_tokens == actual_tokens)
            correct = match.all().item()
            per_item.append(bool(correct))
            n_correct += int(correct)
            tok_correct += int(match.sum().item())
            tok_total += ans_len

            # Log-probs: stored at positions (ans_start-1) to (ans_end-2) in shifted array
            lp_slice = all_log_probs_full[idx, ans_start - 1 : ans_end - 1]
            log_prob_sum += lp_slice.sum().item() / max(ans_len, 1)

        n_items = len(indices)
        results[key] = {
            "accuracy": n_correct / max(n_items, 1),
            "token_accuracy": tok_correct / max(tok_total, 1),
            "mean_log_prob": log_prob_sum / max(n_items, 1),
            "n_samples": n_items,
            "n_correct": n_correct,
            "per_item_correct": per_item,
        }

    return results
