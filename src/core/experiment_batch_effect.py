"""
Experiment: batch size effect on GNN inference

Hypothesis: batch_size=1 is disadvantageous because cross-patient
information flow through shared modality nodes is lost.

Compares AUROC/PR-AUC between batch_size=1 and batch_size=N,
stratified by missing modality pattern.

Usage:
    PYTHONPATH=/Users/seojunha/Projects/MUSE \
    python src/core/experiment_batch_effect.py \
        --checkpoint /path/to/best.ckpt \
        --task mortality \
        --batch_size 512
"""

import argparse
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mimic4_model import MIMIC4Backbone
from src.dataset.mimic4_dataset import MIMIC4Dataset
from src.dataset.utils import mimic4_collate_fn
from src.metrics import get_metrics_binary
from src.utils import set_seed, project_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--task", type=str, default="mortality")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--code_layers", type=int, default=2)
    parser.add_argument("--code_heads", type=int, default=2)
    parser.add_argument("--bert_type", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--rnn_layers", type=int, default=1)
    parser.add_argument("--rnn_type", type=str, default="GRU")
    parser.add_argument("--rnn_bidirectional", action="store_true", default=True)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--gnn_norm", type=str, default=None)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_inference(model, loader, device):
    """Returns ids, labels, scores, and per-sample modality flags."""
    model.eval()
    all_ids, all_ys, all_scores = [], [], []
    all_codes_flag, all_lab_flag, all_note_flag = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader):
            ids = batch["id"]
            y = batch["label"]
            y_score, _ = model.inference(**batch)

            all_ids.extend(ids)
            all_ys.append(y.cpu().numpy())
            all_scores.append(y_score.cpu().numpy())
            all_codes_flag.extend(batch["codes_flag"].tolist())
            all_lab_flag.extend(batch["labvectors_flag"].tolist())
            all_note_flag.extend(batch["discharge_flag"].tolist())

    return (
        np.array(all_ids),
        np.concatenate(all_ys),
        np.concatenate(all_scores),
        np.array(all_codes_flag, dtype=bool),
        np.array(all_lab_flag, dtype=bool),
        np.array(all_note_flag, dtype=bool),
    )


def print_metrics(label, ys, scores):
    if len(set(ys)) < 2:
        print(f"  {label}: [skipped — only one class]")
        return
    m = get_metrics_binary(ys, scores, bootstrap=False)
    print(f"  {label} (n={len(ys)}): AUROC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}")


def evaluate_by_modality(tag, ys, scores, codes_flag, lab_flag, note_flag):
    print(f"\n{'='*55}")
    print(f" {tag}")
    print(f"{'='*55}")

    groups = {
        "All present       (C+L+N)": codes_flag & lab_flag & note_flag,
        "Missing lab       (C+N)  ": codes_flag & ~lab_flag & note_flag,
        "Missing note      (C+L)  ": codes_flag & lab_flag & ~note_flag,
        "Missing lab+note  (C)    ": codes_flag & ~lab_flag & ~note_flag,
        "ALL patients              ": np.ones(len(ys), dtype=bool),
    }

    for name, mask in groups.items():
        if mask.sum() == 0:
            continue
        print_metrics(name, ys[mask], scores[mask])


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Dataset
    test_set = MIMIC4Dataset(split="test", task=args.task)
    tokenizer = test_set.tokenizer

    # Model
    model = MIMIC4Backbone(
        tokenizer=tokenizer,
        embedding_size=args.embedding_size,
        code_pretrained_embedding=True,
        code_layers=args.code_layers,
        code_heads=args.code_heads,
        bert_type=args.bert_type,
        dropout=args.dropout,
        rnn_layers=args.rnn_layers,
        rnn_type=args.rnn_type,
        rnn_bidirectional=args.rnn_bidirectional,
        gnn_layers=args.gnn_layers,
        gnn_norm=args.gnn_norm,
        device=device,
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # ── batch_size = N ──────────────────────────────────────
    loader_n = DataLoader(
        test_set,
        batch_size=args.batch_size,
        collate_fn=mimic4_collate_fn,
        shuffle=False,
        num_workers=0,
    )
    ids, ys, scores_n, codes_flag, lab_flag, note_flag = run_inference(model, loader_n, device)
    evaluate_by_modality(f"batch_size = {args.batch_size}", ys, scores_n, codes_flag, lab_flag, note_flag)

    # ── batch_size = 1 ──────────────────────────────────────
    loader_1 = DataLoader(
        test_set,
        batch_size=1,
        collate_fn=mimic4_collate_fn,
        shuffle=False,
        num_workers=0,
    )
    _, _, scores_1, _, _, _ = run_inference(model, loader_1, device)
    evaluate_by_modality("batch_size = 1", ys, scores_1, codes_flag, lab_flag, note_flag)

    # ── Delta 요약 ───────────────────────────────────────────
    print(f"\n{'='*55}")
    print(" Delta: batch_N - batch_1  (양수 = batch_N이 유리)")
    print(f"{'='*55}")
    groups = {
        "All present  ": codes_flag & lab_flag & note_flag,
        "Missing lab  ": codes_flag & ~lab_flag & note_flag,
        "Missing note ": codes_flag & lab_flag & ~note_flag,
        "Missing both ": codes_flag & ~lab_flag & ~note_flag,
        "ALL          ": np.ones(len(ys), dtype=bool),
    }
    for name, mask in groups.items():
        if mask.sum() < 2 or len(set(ys[mask])) < 2:
            continue
        m_n = get_metrics_binary(ys[mask], scores_n[mask], bootstrap=False)
        m_1 = get_metrics_binary(ys[mask], scores_1[mask], bootstrap=False)
        delta_roc = m_n["roc_auc"] - m_1["roc_auc"]
        delta_pr = m_n["pr_auc"] - m_1["pr_auc"]
        print(f"  {name} (n={mask.sum():5d}): ΔAUROC={delta_roc:+.4f}  ΔPR-AUC={delta_pr:+.4f}")


if __name__ == "__main__":
    main()
