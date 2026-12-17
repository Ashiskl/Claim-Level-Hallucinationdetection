"""
Dataset Preparation Utilities
=============================

Loads and prepares the educational claims dataset and knowledge base for
training/evaluation of the claim-level hallucination detector.

Provides:
  - load_claims_dataset() -> list of claim dicts from data/educational_claims.csv
  - split_train_test()    -> stratified train/test split by domain + verdict
  - evaluate()            -> compute precision/recall/F1/accuracy vs ground truth
  - export_for_hf()       -> format for Hugging Face datasets (optional)
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict

from claim_detector import HallucinationDetector, VerificationResult


BASE_DIR = Path(__file__).resolve().parent
CLAIMS_CSV = BASE_DIR / "data" / "educational_claims.csv"
KB_DIR = BASE_DIR / "data" / "knowledge_base"


def load_claims_dataset(csv_path: Path = CLAIMS_CSV) -> List[Dict[str, str]]:
    """Load the curated educational claims dataset from CSV."""
    claims = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            claims.append({
                "claim_id": row["claim_id"],
                "domain": row["domain"],
                "subdomain": row.get("subdomain", ""),
                "text": row["claim_text"],
                "ground_truth": row["ground_truth"],
                "source_document": row["source_document"],
                "confidence": float(row["confidence"]) if row.get("confidence") else 1.0,
                "explanation": row.get("explanation", ""),
            })
    return claims


def split_train_test(
    claims: List[Dict[str, str]],
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Stratified train/test split by (domain, ground_truth)."""
    random.seed(seed)
    buckets: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for c in claims:
        key = (c["domain"], c["ground_truth"])
        buckets[key].append(c)

    train, test = [], []
    for key, items in buckets.items():
        random.shuffle(items)
        n_test = max(1, int(len(items) * test_size)) if len(items) > 1 else 0
        test.extend(items[:n_test])
        train.extend(items[n_test:])

    random.shuffle(train)
    random.shuffle(test)
    return train, test


def evaluate(
    detector: HallucinationDetector,
    test_claims: List[Dict[str, str]],
) -> Dict[str, float]:
    """
    Evaluate the detector against ground-truth labels.
    Returns precision, recall, F1, accuracy per class and macro/micro averages.
    """
    y_true: List[str] = []
    y_pred: List[str] = []

    for c in test_claims:
        res = detector.analyze_claim(c["text"], c["domain"])
        pred = res.claims[0].verdict if res.claims else "No Evidence"
        y_true.append(c["ground_truth"])
        y_pred.append(pred)

    labels = ["Supported", "Contradicted", "No Evidence"]
    per_class: Dict[str, Dict[str, float]] = {}

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == label),
        }

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0.0

    # Macro averages
    macro_precision = sum(v["precision"] for v in per_class.values()) / len(labels)
    macro_recall = sum(v["recall"] for v in per_class.values()) / len(labels)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(labels)

    # Micro averages
    tp_total = sum(
        1 for t, p in zip(y_true, y_pred) if t == p
    )
    # For micro, precision=recall=accuracy in multi-class single-label
    micro = accuracy

    return {
        "accuracy": round(accuracy, 4),
        "micro_precision": round(micro, 4),
        "micro_recall": round(micro, 4),
        "micro_f1": round(micro, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "total_samples": len(y_true),
    }


def print_evaluation_report(metrics: Dict) -> None:
    """Pretty-print evaluation metrics."""
    print("\n" + "=" * 60)
    print(" CLAIM-LEVEL HALLUCINATION DETECTION - EVALUATION REPORT")
    print("=" * 60)
    print(f"Total test samples : {metrics['total_samples']}")
    print(f"Accuracy           : {metrics['accuracy']:.4f}")
    print(f"Micro F1           : {metrics['micro_f1']:.4f}")
    print(f"Macro F1           : {metrics['macro_f1']:.4f}")
    print(f"Macro Precision    : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall       : {metrics['macro_recall']:.4f}")
    print("-" * 60)
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")
    print("-" * 60)
    for label, m in metrics["per_class"].items():
        print(
            f"{label:<20} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} {m['support']:>8}"
        )
    print("=" * 60 + "\n")


def export_for_hf(claims: List[Dict[str, str]], out_path: Path) -> None:
    """Export claims to a JSONL format compatible with Hugging Face datasets."""
    with open(out_path, "w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Exported {len(claims)} claims to {out_path}")


if __name__ == "__main__":
    claims = load_claims_dataset()
    print(f"Loaded {len(claims)} claims from {CLAIMS_CSV}")
    domain_counts = Counter(c["domain"] for c in claims)
    verdict_counts = Counter(c["ground_truth"] for c in claims)
    print("By domain:", dict(domain_counts))
    print("By verdict:", dict(verdict_counts))

    train, test = split_train_test(claims)
    print(f"Train: {len(train)}, Test: {len(test)}")

    det = HallucinationDetector(KB_DIR)
    metrics = evaluate(det, test)
    print_evaluation_report(metrics)
