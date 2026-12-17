"""
SHAP & LIME Explainability Engine for Claim-Level Hallucination Detection
=========================================================================

Provides genuine model-agnostic token-level XAI explanations using:
  - SHAP (shap.Explainer + shap.maskers.Text): Shapley values per token
  - LIME (lime.lime_text.LimeTextExplainer): local linear surrogate weights

Works seamlessly with both:
  - Local Transformer NLI verifier (DeBERTa-MNLI) via batched inference
  - Rule-based heuristic verifier via smooth calibrated probabilities
"""

from __future__ import annotations

import html as ihtml
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

VERDICT_LABELS = ["Supported", "Contradicted", "No Evidence"]

# ---------------------------------------------------------------------------
# Optional XAI library imports (graceful degradation)
# ---------------------------------------------------------------------------
try:
    import shap  # type: ignore

    _SHAP_AVAILABLE = True
    _SHAP_VERSION: Optional[str] = getattr(shap, "__version__", "installed")
except Exception:  # pragma: no cover
    shap = None
    _SHAP_AVAILABLE = False
    _SHAP_VERSION = None

try:
    import lime  # type: ignore
    from lime.lime_text import LimeTextExplainer  # type: ignore

    _LIME_AVAILABLE = True
    _LIME_VERSION: Optional[str] = getattr(lime, "__version__", "installed")
except Exception:  # pragma: no cover
    lime = None
    LimeTextExplainer = None
    _LIME_AVAILABLE = False
    _LIME_VERSION = None


# ---------------------------------------------------------------------------
# Result data models
# ---------------------------------------------------------------------------

@dataclass
class SHAPResult:
    """Token-level SHAP explanation for a single claim against its retrieved evidence."""

    claim_text: str
    evidence: str
    verdict: str
    method: str  # 'transformer' or 'rule'
    tokens: List[str] = field(default_factory=list)
    values_by_class: Dict[str, List[float]] = field(default_factory=dict)
    base_values: Dict[str, float] = field(default_factory=dict)
    predicted_probs: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None

    def top_tokens(self, target_class: Optional[str] = None, top_k: int = 12) -> List[Tuple[str, float]]:
        cls = target_class or self.verdict
        vals = self.values_by_class.get(cls, [])
        items: List[Tuple[str, float]] = []
        for tok, val in zip(self.tokens, vals):
            clean = tok.strip()
            if not clean or not re.search(r"[A-Za-z0-9]", clean):
                continue
            items.append((clean, float(val)))
        items.sort(key=lambda x: abs(x[1]), reverse=True)
        return items[:top_k]

    def word_attribution_map(self, target_class: Optional[str] = None) -> Dict[str, float]:
        """Aggregate Shapley values by lowercased word (additive property of Shapley values)."""
        cls = target_class or self.verdict
        vals = self.values_by_class.get(cls, [])
        agg: Dict[str, float] = {}
        for tok, val in zip(self.tokens, vals):
            for w in re.findall(r"[A-Za-z0-9]+", tok.lower()):
                agg[w] = agg.get(w, 0.0) + float(val)
        return agg

    def highlighted_html(self, target_class: Optional[str] = None) -> str:
        """
        Render inline token heatmap matching SHAP's standard color convention:
          - Red/Coral (+): pushes predicted probability of target_class UP
          - Blue (-):      pushes predicted probability of target_class DOWN
        """
        cls = target_class or self.verdict
        vals = self.values_by_class.get(cls, [])
        if not self.tokens or not vals:
            return f"<span>{ihtml.escape(self.claim_text)}</span>"

        max_abs = max((abs(v) for v in vals), default=1e-6) or 1e-6
        spans: List[str] = []
        for tok, v in zip(self.tokens, vals):
            escaped = ihtml.escape(tok)
            if not tok.strip():
                spans.append(escaped)
                continue
            norm = min(1.0, abs(v) / max_abs)
            alpha = 0.08 + 0.52 * norm
            if v >= 0:
                bg = f"rgba(220, 53, 69, {alpha:.2f})"
                border = "rgba(220, 53, 69, 0.55)" if norm > 0.25 else "transparent"
            else:
                bg = f"rgba(30, 136, 229, {alpha:.2f})"
                border = "rgba(30, 136, 229, 0.55)" if norm > 0.25 else "transparent"
            spans.append(
                f"<span title='SHAP ({ihtml.escape(cls)}): {v:+.4f}' "
                f"style='background:{bg}; border-bottom:2px solid {border}; "
                f"padding:2px 4px; margin:1px; border-radius:4px; display:inline-block; "
                f"color:#1f2937; font-weight:{600 if norm > 0.45 else 400};'>"
                f"{escaped}</span>"
            )
        return "<div style='line-height:2.1; font-size:1.02rem;'>" + "".join(spans) + "</div>"


@dataclass
class LIMEResult:
    """Local Interpretable Model-agnostic Explanations (LIME) result for a single claim."""

    claim_text: str
    evidence: str
    verdict: str
    method: str  # 'transformer' or 'rule'
    word_weights_by_class: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    intercept_by_class: Dict[str, float] = field(default_factory=dict)
    local_pred_by_class: Dict[str, float] = field(default_factory=dict)
    r2_score: float = 0.0
    predicted_probs: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None

    def top_words(self, target_class: Optional[str] = None, top_k: int = 12) -> List[Tuple[str, float]]:
        cls = target_class or self.verdict
        items = list(self.word_weights_by_class.get(cls, []))
        items.sort(key=lambda x: abs(x[1]), reverse=True)
        return items[:top_k]

    def word_attribution_map(self, target_class: Optional[str] = None) -> Dict[str, float]:
        cls = target_class or self.verdict
        agg: Dict[str, float] = {}
        for word, wt in self.word_weights_by_class.get(cls, []):
            key = word.strip().lower()
            if key:
                agg[key] = agg.get(key, 0.0) + float(wt)
        return agg

    def highlighted_html(self, target_class: Optional[str] = None) -> str:
        """
        Render inline token heatmap using LIME's standard color convention:
          - Green (+):  supports / increases target_class probability
          - Orange (-): opposes / decreases target_class probability
        """
        cls = target_class or self.verdict
        weights = self.word_attribution_map(cls)
        if not weights:
            return f"<span>{ihtml.escape(self.claim_text)}</span>"

        max_abs = max((abs(v) for v in weights.values()), default=1e-6) or 1e-6
        parts = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", self.claim_text)
        spans: List[str] = []
        for part in parts:
            key = part.lower()
            if key in weights and re.match(r"^[A-Za-z0-9]+$", part):
                w = weights[key]
                norm = min(1.0, abs(w) / max_abs)
                alpha = 0.10 + 0.50 * norm
                if w >= 0:
                    bg = f"rgba(30, 122, 61, {alpha:.2f})"
                    border = "rgba(30, 122, 61, 0.60)" if norm > 0.25 else "transparent"
                else:
                    bg = f"rgba(230, 126, 34, {alpha:.2f})"
                    border = "rgba(230, 126, 34, 0.60)" if norm > 0.25 else "transparent"
                spans.append(
                    f"<span title='LIME ({ihtml.escape(cls)}): {w:+.4f}' "
                    f"style='background:{bg}; border-bottom:2px solid {border}; "
                    f"padding:2px 4px; margin:1px; border-radius:4px; display:inline-block; "
                    f"color:#1f2937; font-weight:{600 if norm > 0.45 else 400};'>"
                    f"{ihtml.escape(part)}</span>"
                )
            else:
                spans.append(ihtml.escape(part))
        return "<div style='line-height:2.1; font-size:1.02rem;'>" + "".join(spans) + "</div>"


# ---------------------------------------------------------------------------
# SHAP Claim Explainer
# ---------------------------------------------------------------------------

class SHAPClaimExplainer:
    """Computes genuine token-level Shapley values via shap.Explainer + Text masker."""

    def explain(
        self,
        claim_text: str,
        evidence: str,
        predict_proba_fn: Callable[[List[str]], np.ndarray],
        verdict: str,
        method: str,
        max_evals: int = 64,
    ) -> SHAPResult:
        if not _SHAP_AVAILABLE:
            return SHAPResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error="SHAP package is not installed. Run: pip install shap",
            )
        if not claim_text.strip() or not evidence.strip():
            return SHAPResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error="Both claim text and retrieved evidence are required for SHAP explanation.",
            )

        def _wrapped_predict(texts) -> np.ndarray:
            text_list = [str(t) for t in texts]
            probs = predict_proba_fn(text_list)
            arr = np.asarray(probs, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr

        try:
            masker = shap.maskers.Text(r"\W+")
            explainer = shap.Explainer(
                _wrapped_predict,
                masker=masker,
                output_names=VERDICT_LABELS,
            )
            try:
                sv = explainer([claim_text], max_evals=max_evals, silent=True)
            except TypeError:
                sv = explainer([claim_text], max_evals=max_evals)

            tokens = [str(t) for t in sv.data[0]]
            raw_vals = np.asarray(sv.values[0], dtype=np.float64)  # (n_tokens, 3)
            raw_base = np.asarray(sv.base_values[0], dtype=np.float64)  # (3,)
            pred = _wrapped_predict([claim_text])[0]

            values_by_class: Dict[str, List[float]] = {}
            base_values: Dict[str, float] = {}
            predicted_probs: Dict[str, float] = {}

            for idx, lbl in enumerate(VERDICT_LABELS):
                col = raw_vals[:, idx] if raw_vals.ndim == 2 and idx < raw_vals.shape[1] else np.zeros(len(tokens))
                values_by_class[lbl] = [round(float(v), 5) for v in col]
                base_values[lbl] = round(float(raw_base[idx]) if idx < len(raw_base) else 0.0, 4)
                predicted_probs[lbl] = round(float(pred[idx]) if idx < len(pred) else 0.0, 4)

            return SHAPResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                tokens=tokens,
                values_by_class=values_by_class,
                base_values=base_values,
                predicted_probs=predicted_probs,
            )
        except Exception as e:  # pragma: no cover
            return SHAPResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error=f"SHAP computation failed: {e}",
            )


# ---------------------------------------------------------------------------
# LIME Claim Explainer
# ---------------------------------------------------------------------------

class LIMEClaimExplainer:
    """Computes genuine local linear surrogate explanations via lime.lime_text.LimeTextExplainer."""

    def explain(
        self,
        claim_text: str,
        evidence: str,
        predict_proba_fn: Callable[[List[str]], np.ndarray],
        verdict: str,
        method: str,
        num_samples: int = 80,
        num_features: int = 10,
    ) -> LIMEResult:
        if not _LIME_AVAILABLE:
            return LIMEResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error="LIME package is not installed. Run: pip install lime",
            )
        if not claim_text.strip() or not evidence.strip():
            return LIMEResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error="Both claim text and retrieved evidence are required for LIME explanation.",
            )

        def _wrapped_predict(texts: List[str]) -> np.ndarray:
            probs = predict_proba_fn([str(t) for t in texts])
            arr = np.asarray(probs, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr

        try:
            explainer = LimeTextExplainer(
                class_names=VERDICT_LABELS,
                split_expression=r"\W+",
                bow=False,
                random_state=42,
            )
            exp = explainer.explain_instance(
                claim_text,
                _wrapped_predict,
                num_features=num_features,
                num_samples=num_samples,
                labels=(0, 1, 2),
            )
            pred = _wrapped_predict([claim_text])[0]

            word_weights_by_class: Dict[str, List[Tuple[str, float]]] = {}
            intercept_by_class: Dict[str, float] = {}
            local_pred_by_class: Dict[str, float] = {}
            predicted_probs: Dict[str, float] = {}

            for idx, lbl in enumerate(VERDICT_LABELS):
                word_weights_by_class[lbl] = [
                    (str(w), round(float(wt), 5)) for w, wt in exp.as_list(label=idx)
                ]
                intercept_by_class[lbl] = round(float(exp.intercept.get(idx, 0.0)), 4)
                lp = getattr(exp, "local_pred", None)
                if isinstance(lp, dict):
                    val = lp.get(idx, 0.0)
                    local_pred_by_class[lbl] = round(float(val[0] if isinstance(val, (list, np.ndarray)) else val), 4)
                elif isinstance(lp, (list, np.ndarray)) and len(lp) > 0:
                    local_pred_by_class[lbl] = round(float(lp[0]), 4)
                else:
                    local_pred_by_class[lbl] = 0.0
                predicted_probs[lbl] = round(float(pred[idx]) if idx < len(pred) else 0.0, 4)

            verdict_idx = VERDICT_LABELS.index(verdict) if verdict in VERDICT_LABELS else 0
            raw_score = getattr(exp, "score", 0.0)
            if isinstance(raw_score, dict):
                r2 = float(raw_score.get(verdict_idx, next(iter(raw_score.values()), 0.0)))
            else:
                r2 = float(raw_score) if raw_score is not None else 0.0

            return LIMEResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                word_weights_by_class=word_weights_by_class,
                intercept_by_class=intercept_by_class,
                local_pred_by_class=local_pred_by_class,
                r2_score=round(r2, 4),
                predicted_probs=predicted_probs,
            )
        except Exception as e:  # pragma: no cover
            return LIMEResult(
                claim_text=claim_text,
                evidence=evidence,
                verdict=verdict,
                method=method,
                error=f"LIME computation failed: {e}",
            )


# ---------------------------------------------------------------------------
# Cross-Method Comparison Helper (SHAP vs. LIME)
# ---------------------------------------------------------------------------

def compare_shap_lime(
    shap_res: SHAPResult,
    lime_res: LIMEResult,
    target_class: Optional[str] = None,
    top_k: int = 10,
) -> Dict:
    """Align SHAP and LIME word attributions for side-by-side comparison."""
    cls = target_class or shap_res.verdict
    s_map = shap_res.word_attribution_map(cls)
    l_map = lime_res.word_attribution_map(cls)

    all_words = set(s_map.keys()) | set(l_map.keys())
    rows = []
    for w in all_words:
        sv = s_map.get(w, 0.0)
        lw = l_map.get(w, 0.0)
        rows.append({
            "word": w,
            "shap": round(sv, 5),
            "lime": round(lw, 5),
            "magnitude": abs(sv) + abs(lw),
            "same_direction": (sv >= 0 and lw >= 0) or (sv <= 0 and lw <= 0),
        })
    rows.sort(key=lambda r: r["magnitude"], reverse=True)
    top_rows = rows[:top_k]

    shared = [r for r in rows if r["word"] in s_map and r["word"] in l_map]
    sign_agreement = (
        sum(1 for r in shared if r["same_direction"]) / len(shared)
        if shared else 0.0
    )

    corr: Optional[float] = None
    if len(shared) >= 3:
        s_vec = np.array([r["shap"] for r in shared], dtype=np.float64)
        l_vec = np.array([r["lime"] for r in shared], dtype=np.float64)
        if np.std(s_vec) > 1e-9 and np.std(l_vec) > 1e-9:
            corr = round(float(np.corrcoef(s_vec, l_vec)[0, 1]), 4)

    return {
        "target_class": cls,
        "rows": top_rows,
        "shared_words": len(shared),
        "sign_agreement": round(sign_agreement, 4),
        "pearson_correlation": corr,
    }
