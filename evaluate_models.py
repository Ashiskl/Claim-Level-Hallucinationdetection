"""
Reproducible Model Evaluation & Proof Generator
===============================================

Runs a complete, auditable benchmark of the Claim-Level Hallucination Detection
framework (Rule-Based Baseline vs. Hybrid Transformer: all-MiniLM-L6-v2 +
cross-encoder/nli-deberta-v3-base) across:
  1. 40-claim stratified test split (data/educational_claims.csv, seed=42)
  2. Full 200-claim curated benchmark (data/educational_claims.csv)
  3. Built-in 12-case validation suite (tests/test_cases.json)

Saves auditable proof artifacts in ./evaluation_results/:
  - EVALUATION_PROOF.md       (teacher-ready report with tables & embedded plots)
  - evaluation_summary.json   (complete metrics + confusion matrices)
  - predictions_200_hybrid.csv & predictions_200_rule.csv (per-claim audit log)
  - accuracy_comparison.png   (Rule vs. Hybrid Transformer metric chart)
  - confusion_matrices.png    (side-by-side confusion matrices)
  - domain_accuracy.png       (accuracy breakdown across STEM/History/Medicine/Programming)

Run:
    python evaluate_models.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from claim_detector import HallucinationDetector, VERDICT_LABELS
from dataset_prep import load_claims_dataset, split_train_test

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "data" / "knowledge_base"
TEST_CASES_JSON = BASE_DIR / "tests" / "test_cases.json"
OUT_DIR = BASE_DIR / "evaluation_results"


def compute_detailed_metrics(
    detector: HallucinationDetector,
    claims: List[Dict[str, str]],
) -> Tuple[Dict, List[Dict]]:
    """Run detector on claims and compute accuracy, precision/recall/F1, confusion matrix, and per-domain scores."""
    y_true: List[str] = []
    y_pred: List[str] = []
    rows: List[Dict] = []

    domain_hits: Dict[str, int] = defaultdict(int)
    domain_totals: Dict[str, int] = defaultdict(int)

    for item in claims:
        res = detector.analyze_claim(item["text"], item["domain"])
        c = res.claims[0] if res.claims else None
        pred = c.verdict if c else "No Evidence"
        conf = c.confidence if c else 0.0
        method = c.method if c else detector.mode
        ev = c.evidence if c else ""
        src = c.source_document if c else ""
        gt = item["ground_truth"]
        correct = pred == gt

        y_true.append(gt)
        y_pred.append(pred)

        base_domain = item["domain"].split("/")[0]
        domain_totals[base_domain] += 1
        if correct:
            domain_hits[base_domain] += 1

        rows.append({
            "claim_id": item["claim_id"],
            "domain": item["domain"],
            "claim_text": item["text"],
            "ground_truth": gt,
            "predicted_verdict": pred,
            "correct": correct,
            "confidence": round(conf, 4),
            "method": method,
            "source_document": src,
            "retrieved_evidence": ev,
        })

    per_class: Dict[str, Dict[str, float]] = {}
    for label in VERDICT_LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == label),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    total = len(y_true)
    correct_count = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct_count / total if total else 0.0
    macro_p = sum(v["precision"] for v in per_class.values()) / len(VERDICT_LABELS)
    macro_r = sum(v["recall"] for v in per_class.values()) / len(VERDICT_LABELS)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(VERDICT_LABELS)

    # Confusion matrix: rows = ground truth, cols = predicted
    label_idx = {lbl: i for i, lbl in enumerate(VERDICT_LABELS)}
    cm = [[0 for _ in VERDICT_LABELS] for _ in VERDICT_LABELS]
    for t, p in zip(y_true, y_pred):
        if t in label_idx and p in label_idx:
            cm[label_idx[t]][label_idx[p]] += 1

    per_domain = {
        d: {
            "correct": domain_hits[d],
            "total": domain_totals[d],
            "accuracy": round(domain_hits[d] / domain_totals[d], 4) if domain_totals[d] else 0.0,
        }
        for d in sorted(domain_totals.keys())
    }

    metrics = {
        "total_samples": total,
        "correct": correct_count,
        "accuracy": round(accuracy, 4),
        "micro_f1": round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": VERDICT_LABELS,
        "per_domain": per_domain,
    }
    return metrics, rows


def run_test_suite(detector: HallucinationDetector) -> Dict:
    """Evaluate against tests/test_cases.json."""
    data = json.loads(TEST_CASES_JSON.read_text(encoding="utf-8"))
    cases = data["test_cases"]
    results = []
    passed = 0
    for tc in cases:
        if "input_response" in tc:
            res = detector.analyze_response(tc["input_response"], tc["domain"])
            sup = sum(1 for c in res.claims if c.verdict == "Supported")
            con = sum(1 for c in res.claims if c.verdict == "Contradicted")
            ok = (
                sup == tc.get("expected_supported_count", sup)
                and con == tc.get("expected_contradicted_count", con)
            )
            results.append({
                "id": tc["id"],
                "type": "response",
                "expected": f"Supported={tc.get('expected_supported_count')}, Contradicted={tc.get('expected_contradicted_count')}",
                "got": f"Supported={sup}, Contradicted={con}",
                "passed": ok,
            })
        else:
            res = detector.analyze_claim(tc["input_claim"], tc["domain"])
            c = res.claims[0]
            ok = (
                c.verdict == tc["expected_verdict"]
                and c.confidence >= tc.get("expected_confidence_min", 0.0)
            )
            results.append({
                "id": tc["id"],
                "type": "claim",
                "expected": f"{tc['expected_verdict']} (>= {tc.get('expected_confidence_min', 0.0):.2f})",
                "got": f"{c.verdict} ({c.confidence:.2f})",
                "passed": ok,
            })
        if ok:
            passed += 1
    return {
        "passed": passed,
        "total": len(cases),
        "pass_rate": round(passed / len(cases), 4) if cases else 0.0,
        "cases": results,
    }


def save_predictions_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_accuracy_comparison(rule_test: Dict, hyb_test: Dict, rule_all: Dict, hyb_all: Dict, out_path: Path) -> None:
    categories = [
        "Test Split\nAccuracy (n=40)",
        "Full Dataset\nAccuracy (n=200)",
        "Test Split\nMacro F1",
        "Supported\nF1 (n=200)",
        "Hallucination\nRecall (n=200)",
    ]
    rule_vals = [
        rule_test["accuracy"] * 100,
        rule_all["accuracy"] * 100,
        rule_test["macro_f1"] * 100,
        rule_all["per_class"]["Supported"]["f1"] * 100,
        rule_all["per_class"]["Contradicted"]["recall"] * 100,
    ]
    hyb_vals = [
        hyb_test["accuracy"] * 100,
        hyb_all["accuracy"] * 100,
        hyb_test["macro_f1"] * 100,
        hyb_all["per_class"]["Supported"]["f1"] * 100,
        hyb_all["per_class"]["Contradicted"]["recall"] * 100,
    ]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    b1 = ax.bar(x - width / 2, rule_vals, width, label="Rule-Based Baseline", color="#5d8aa8", edgecolor="white")
    b2 = ax.bar(x + width / 2, hyb_vals, width, label="Hybrid Transformer (DeBERTa-v3-MNLI + MiniLM)", color="#1f3a5f", edgecolor="white")

    ax.axhline(85, color="#1e7a3d", linestyle="--", linewidth=1.2, alpha=0.75, label="Accuracy Target (85%)")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Claim-Level Hallucination Detection: Baseline vs. Hybrid Transformer", fontsize=13, fontweight="bold", color="#1f3a5f", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrices(rule_all: Dict, hyb_all: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    short_labels = ["Supported", "Contradicted", "No Evidence"]

    for ax, title, m in [
        (axes[0], f"Rule-Based Baseline (Acc: {rule_all['accuracy']*100:.1f}%)", rule_all),
        (axes[1], f"Hybrid Transformer (Acc: {hyb_all['accuracy']*100:.1f}%)", hyb_all),
    ]:
        cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1f3a5f", pad=10)
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, fontsize=9.5)
        ax.set_yticklabels(short_labels, fontsize=9.5)
        ax.set_xlabel("Predicted Verdict", fontsize=10, fontweight="bold")
        ax.set_ylabel("Ground Truth Verdict", fontsize=10, fontweight="bold")

        thresh = cm.max() / 2.0 if cm.max() else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "#1f2937"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.suptitle("Confusion Matrices on Full 200-Claim Educational Benchmark", fontsize=13, fontweight="bold", color="#1f3a5f", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_domain_accuracy(rule_all: Dict, hyb_all: Dict, out_path: Path) -> None:
    domains = sorted(hyb_all["per_domain"].keys())
    rule_acc = [rule_all["per_domain"][d]["accuracy"] * 100 for d in domains]
    hyb_acc = [hyb_all["per_domain"][d]["accuracy"] * 100 for d in domains]
    counts = [hyb_all["per_domain"][d]["total"] for d in domains]
    labels = [f"{d}\n(n={n})" for d, n in zip(domains, counts)]

    x = np.arange(len(domains))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=160)
    b1 = ax.bar(x - width / 2, rule_acc, width, label="Rule-Based Baseline", color="#5d8aa8")
    b2 = ax.bar(x + width / 2, hyb_acc, width, label="Hybrid Transformer (DeBERTa-v3-MNLI)", color="#1e7a3d")

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Per-Domain Verification Accuracy (200 Educational Claims)", fontsize=13, fontweight="bold", color="#1f3a5f", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_markdown_report(summary: Dict, out_path: Path) -> None:
    rt = summary["rule_test_40"]
    ht = summary["hybrid_test_40"]
    ra = summary["rule_all_200"]
    ha = summary["hybrid_all_200"]
    ts_r = summary["test_suite_rule"]
    ts_h = summary["test_suite_hybrid"]

    lines = [
        "# Model Accuracy & Evaluation Proof Report",
        "",
        f"**Generated:** {summary['timestamp']}  ",
        f"**Dataset:** `data/educational_claims.csv` (200 curated claims across STEM, History, Medicine, Programming)  ",
        f"**Validation Suite:** `tests/test_cases.json` (12 single-claim & multi-claim response test cases)  ",
        f"**Models Evaluated:**",
        "- **Rule-Based Baseline:** Token overlap + difflib similarity + negation/antonym/numeric heuristics",
        "- **Hybrid Transformer (Primary):** `sentence-transformers/all-MiniLM-L6-v2` (RAG retrieval) + `cross-encoder/nli-deberta-v3-base` (NLI verifier) with rule-based fallback",
        "",
        "---",
        "",
        "## 1. Executive Summary (Key Accuracy Metrics)",
        "",
        "| Benchmark | Metric | Rule-Based Baseline | Hybrid Transformer (Primary) | Target Threshold |",
        "|---|---|---:|---:|---:|",
        f"| **40-Claim Stratified Test Split** | **Overall Accuracy** | {rt['accuracy']*100:.2f}% ({rt['correct']}/40) | **{ht['accuracy']*100:.2f}% ({ht['correct']}/40)** | ≥ 85.00% |",
        f"| **40-Claim Stratified Test Split** | **Macro F1-Score** | {rt['macro_f1']:.4f} | **{ht['macro_f1']:.4f}** | — |",
        f"| **Full 200-Claim Dataset** | **Overall Accuracy** | {ra['accuracy']*100:.2f}% ({ra['correct']}/200) | **{ha['accuracy']*100:.2f}% ({ha['correct']}/200)** | ≥ 85.00% |",
        f"| **Full 200-Claim Dataset** | **Supported F1-Score** | {ra['per_class']['Supported']['f1']:.4f} | **{ha['per_class']['Supported']['f1']:.4f}** | ≥ 0.80 |",
        f"| **Full 200-Claim Dataset** | **Hallucination Detection Recall (`Contradicted`)** | {ra['per_class']['Contradicted']['recall']*100:.2f}% ({ra['per_class']['Contradicted']['tp']}/12) | **{ha['per_class']['Contradicted']['recall']*100:.2f}% ({ha['per_class']['Contradicted']['tp']}/12)** | ≥ 90.00% |",
        f"| **Built-In Validation Suite (`test_cases.json`)** | **Pass Rate** | {ts_r['passed']}/{ts_r['total']} ({ts_r['pass_rate']*100:.1f}%) | **{ts_h['passed']}/{ts_h['total']} ({ts_h['pass_rate']*100:.1f}%)** | — |",
        "",
        "![Accuracy Comparison](accuracy_comparison.png)",
        "",
        "---",
        "",
        "## 2. Per-Class Classification Report (Hybrid Transformer — Full 200 Claims)",
        "",
        "| Verdict Class | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
    ]

    for lbl in VERDICT_LABELS:
        m = ha["per_class"][lbl]
        lines.append(f"| **{lbl}** | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")

    lines += [
        "",
        "### Confusion Matrices (200 Claims)",
        "![Confusion Matrices](confusion_matrices.png)",
        "",
        "---",
        "",
        "## 3. Per-Domain Accuracy Breakdown (200 Claims)",
        "",
        "| Domain | Claims | Rule-Based Accuracy | Hybrid Transformer Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for d in sorted(ha["per_domain"].keys()):
        rd = ra["per_domain"][d]
        hd = ha["per_domain"][d]
        lines.append(
            f"| **{d}** | {hd['total']} | {rd['accuracy']*100:.2f}% ({rd['correct']}/{rd['total']}) | **{hd['accuracy']*100:.2f}% ({hd['correct']}/{hd['total']})** |"
        )

    lines += [
        "",
        "![Per-Domain Accuracy](domain_accuracy.png)",
        "",
        "---",
        "",
        "## 4. Built-In Test Suite Results (`tests/test_cases.json` — Hybrid Transformer)",
        "",
        "| Test ID | Type | Expected | Model Output | Result |",
        "|---|---|---|---|---|",
    ]
    for tc in ts_h["cases"]:
        status = "PASS" if tc["passed"] else "FAIL"
        lines.append(f"| `{tc['id']}` | {tc['type']} | {tc['expected']} | {tc['got']} | {status} |")

    lines += [
        "",
        "---",
        "",
        "## 5. How to Reproduce Live in Front of Teachers",
        "",
        "1. **Command-line full benchmark & chart generation:**",
        "   ```bash",
        "   python evaluate_models.py",
        "   ```",
        "2. **Interactive Streamlit UI verification:**",
        "   - Open the **📦 Batch CSV** tab and upload `data/educational_claims.csv` to compute live Accuracy, Precision, Recall, and F1 on screen.",
        "   - Open the **🧪 Test Suite** tab and click **Run all tests** to validate all 12 curated test cases live.",
        "   - Open the **🧠 SHAP & LIME (XAI)** tab to show token-level Shapley and LIME explanations for any claim.",
        "3. **Per-claim audit logs (every prediction saved):**",
        "   - `evaluation_results/predictions_200_hybrid.csv`",
        "   - `evaluation_results/predictions_200_rule.csv`",
        "   - `evaluation_results/evaluation_summary.json`",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    claims = load_claims_dataset()
    _, test_claims = split_train_test(claims, test_size=0.2, seed=42)

    print(f"Loaded {len(claims)} claims ({len(test_claims)} in stratified test split).")

    print("\n[1/2] Evaluating Rule-Based Baseline...")
    det_rule = HallucinationDetector(KB_DIR, mode="rule")
    rule_test, _ = compute_detailed_metrics(det_rule, test_claims)
    rule_all, rule_rows = compute_detailed_metrics(det_rule, claims)
    ts_rule = run_test_suite(det_rule)
    save_predictions_csv(rule_rows, OUT_DIR / "predictions_200_rule.csv")

    print("[2/2] Evaluating Hybrid Transformer (all-MiniLM-L6-v2 + cross-encoder/nli-deberta-v3-base)...")
    det_hybrid = HallucinationDetector(KB_DIR, mode="hybrid")
    det_hybrid._ensure_transformers()
    hyb_test, _ = compute_detailed_metrics(det_hybrid, test_claims)
    hyb_all, hyb_rows = compute_detailed_metrics(det_hybrid, claims)
    ts_hybrid = run_test_suite(det_hybrid)
    save_predictions_csv(hyb_rows, OUT_DIR / "predictions_200_hybrid.csv")

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "data/educational_claims.csv",
        "models": {
            "embedding": "sentence-transformers/all-MiniLM-L6-v2",
            "nli": "cross-encoder/nli-deberta-v3-base",
        },
        "rule_test_40": rule_test,
        "hybrid_test_40": hyb_test,
        "rule_all_200": rule_all,
        "hybrid_all_200": hyb_all,
        "test_suite_rule": ts_rule,
        "test_suite_hybrid": ts_hybrid,
    }

    (OUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_accuracy_comparison(rule_test, hyb_test, rule_all, hyb_all, OUT_DIR / "accuracy_comparison.png")
    plot_confusion_matrices(rule_all, hyb_all, OUT_DIR / "confusion_matrices.png")
    plot_domain_accuracy(rule_all, hyb_all, OUT_DIR / "domain_accuracy.png")
    write_markdown_report(summary, OUT_DIR / "EVALUATION_PROOF.md")

    print("\n" + "=" * 66)
    print("  EVALUATION PROOF GENERATED SUCCESSFULLY")
    print("=" * 66)
    print(f"Rule-Based  | Test(40): {rule_test['accuracy']*100:5.2f}% | Full(200): {rule_all['accuracy']*100:5.2f}% | Halluc. Recall: {rule_all['per_class']['Contradicted']['recall']*100:5.2f}% | Suite: {ts_rule['passed']}/{ts_rule['total']}")
    print(f"Hybrid NLI  | Test(40): {hyb_test['accuracy']*100:5.2f}% | Full(200): {hyb_all['accuracy']*100:5.2f}% | Halluc. Recall: {hyb_all['per_class']['Contradicted']['recall']*100:5.2f}% | Suite: {ts_hybrid['passed']}/{ts_hybrid['total']}")
    print(f"Saved report & charts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
