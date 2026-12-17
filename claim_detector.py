"""
Claim-Level Hallucination Detection Engine
==========================================

A Retrieval-Augmented Verification Framework for Educational Language Models.

Pipeline (Claim-Level):
  1. Claim Decomposition      - split response into atomic propositions
  2. Retrieval (RAG)          - fetch relevant evidence from curriculum KB
  3. Augmented Verification   - NLI / rule-based classification (Supported / Contradicted / No Evidence)
  4. Explainability           - feature attribution per claim (why this verdict?)
  5. Scoring & Attribution    - factuality score, hallucination rate, source citation

Modes (all API-free, runs locally):
  - 'rule'       : Rule-based retrieval + heuristic verification
  - 'transformer': sentence-transformers retrieval + DeBERTa-MNLI NLI verification
  - 'hybrid'     : Transformer verification with rule-based fallback (recommended)
"""

from __future__ import annotations

import re
import json
import math
import html as ihtml
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional transformer imports (graceful degradation)
# ---------------------------------------------------------------------------
try:
    import torch  # noqa: F401
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    from sentence_transformers import SentenceTransformer, util as st_util
    _TRANSFORMERS_AVAILABLE = True
except Exception:  # pragma: no cover
    _TRANSFORMERS_AVAILABLE = False

try:
    import numpy as np  # noqa: F401
    _NUMPY_AVAILABLE = True
except Exception:
    _NUMPY_AVAILABLE = False

from xai_explainer import (
    SHAPClaimExplainer,
    LIMEClaimExplainer,
    SHAPResult,
    LIMEResult,
    compare_shap_lime,
    _SHAP_AVAILABLE,
    _SHAP_VERSION,
    _LIME_AVAILABLE,
    _LIME_VERSION,
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

VERDICT_LABELS = ["Supported", "Contradicted", "No Evidence"]

NLI_LABEL_MAP = {
    "entailment": "Supported",
    "contradiction": "Contradicted",
    "neutral": "No Evidence",
    "label_0": "Contradicted",
    "label_1": "No Evidence",
    "label_2": "Supported",
}

DOMAIN_ALIASES = {
    "OPERATING SYSTEMS": "OS",
    "OPERATING SYSTEM": "OS",
    "OS": "OS",
    "DATA STRUCTURES & ALGORITHMS": "DS_ALGOS",
    "DATA STRUCTURES AND ALGORITHMS": "DS_ALGOS",
    "DSA": "DS_ALGOS",
    "DS_ALGOS": "DS_ALGOS",
}


def _normalize_domain(domain: Optional[str]) -> str:
    if not domain:
        return ""
    base = domain.split("/")[0].strip().upper()
    return DOMAIN_ALIASES.get(base, base)


@dataclass
class Claim:
    """A single atomic claim with full RAG traceability and explainability."""
    claim_id: str
    text: str
    domain: str
    verdict: str = "No Evidence"
    confidence: float = 0.0
    evidence: str = ""
    source_document: str = ""
    explanation: str = ""
    matched_sentence: str = ""
    method: str = "rule"  # 'rule' or 'transformer'

    # ---- Retrieval-Augmented fields ----
    retrieval_score: float = 0.0
    retrieved_candidates: List[Tuple[str, str, str, float]] = field(default_factory=list)
    label_probabilities: Dict[str, float] = field(default_factory=dict)

    # ---- Explainability fields ----
    explain_features: Dict[str, float] = field(default_factory=dict)
    explain_html: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class VerificationResult:
    claims: List[Claim] = field(default_factory=list)
    overall_factuality: float = 0.0
    hallucination_rate: float = 0.0
    supported_count: int = 0
    contradicted_count: int = 0
    no_evidence_count: int = 0
    total_claims: int = 0
    domain: str = ""
    mode: str = "rule"

    def to_dict(self) -> Dict:
        return {
            "claims": [c.to_dict() for c in self.claims],
            "overall_factuality": round(self.overall_factuality, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "supported_count": self.supported_count,
            "contradicted_count": self.contradicted_count,
            "no_evidence_count": self.no_evidence_count,
            "total_claims": self.total_claims,
            "domain": self.domain,
            "mode": self.mode,
        }


# ---------------------------------------------------------------------------
# Knowledge Base Loader (RAG Corpus)
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """
    Loads curriculum documents from data/knowledge_base/*.txt.
    Acts as the external knowledge corpus for the RAG retrieval step.
    """

    def __init__(self, kb_dir: str | Path):
        self.kb_dir = Path(kb_dir)
        self.documents: Dict[str, str] = {}
        self.sentences: List[Tuple[str, str, str]] = []  # (sentence, domain, source_file)
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if not self.kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_dir}")

        for txt_file in sorted(self.kb_dir.glob("*.txt")):
            text = txt_file.read_text(encoding="utf-8").strip()
            if not text:
                continue
            domain = txt_file.stem.upper()
            self.documents[txt_file.name] = text
            for sent in self._split_sentences(text):
                self.sentences.append((sent, domain, txt_file.name))

        self._loaded = True

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        text = re.sub(r"[ \t]+", " ", text)
        paragraphs = re.split(r"\n\s*\n", text)
        sentences: List[str] = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            for line in para.split("\n"):
                line = line.strip(" \t")
                if not line:
                    continue
                if re.match(r"^#{1,6}\s", line):
                    sentences.append(line)
                    continue
                parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", line)
                for p in parts:
                    p = p.strip(" \t")
                    if len(p) > 10:
                        sentences.append(p)
        return sentences

    def get_document(self, domain: str) -> str:
        base = _normalize_domain(domain)
        for fname, text in self.documents.items():
            if Path(fname).stem.upper() == base:
                return text
        return ""

    # ---- Rule-based retrieval (difflib / token overlap) ----
    def retrieve_rule(self, query: str, top_k: int = 5,
                      domain: Optional[str] = None) -> List[Tuple[str, str, str, float]]:
        if not self._loaded:
            self.load()
        query_tokens = set(self._tokenize(query.lower()))
        if not query_tokens:
            return []
        candidates = self.sentences
        if domain:
            base_domain = _normalize_domain(domain)
            candidates = [s for s in self.sentences if s[1].upper() == base_domain]

        scored: List[Tuple[str, str, str, float]] = []
        for sentence, dom, src in candidates:
            sent_tokens = set(self._tokenize(sentence.lower()))
            if not sent_tokens:
                continue
            overlap = len(query_tokens & sent_tokens)
            union = len(query_tokens | sent_tokens)
            jaccard = overlap / union if union else 0.0
            seq_ratio = __import__("difflib").SequenceMatcher(None, query.lower(), sentence.lower()).ratio()
            score = 0.6 * jaccard + 0.4 * seq_ratio
            if score > 0.10:
                scored.append((sentence, dom, src, score))

        scored.sort(key=lambda x: x[3], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------------------
# Embedding-based Retriever (sentence-transformers)
# ---------------------------------------------------------------------------

class EmbeddingRetriever:
    """
    Semantic retrieval layer of the RAG framework.
    Uses sentence-transformers (all-MiniLM-L6-v2) for cosine-similarity search.
    """

    def __init__(self, kb: KnowledgeBase,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.kb = kb
        self.model_name = model_name
        self.model = None
        self.embeddings = None
        self.kb_sentences: List[Tuple[str, str, str]] = []
        self._ready = False
        self._error: Optional[str] = None

    def load(self) -> bool:
        if not _TRANSFORMERS_AVAILABLE:
            self._error = "transformers/torch not installed"
            return False
        try:
            self.model = SentenceTransformer(self.model_name)
            self.kb.load()
            self.kb_sentences = self.kb.sentences
            texts = [s for s, _, _ in self.kb_sentences]
            if texts:
                self.embeddings = self.model.encode(texts, convert_to_tensor=True,
                                                    show_progress_bar=False)
            self._ready = True
            return True
        except Exception as e:
            self._error = str(e)
            return False

    def retrieve(self, query: str, top_k: int = 5,
                 domain: Optional[str] = None) -> List[Tuple[str, str, str, float]]:
        if not self._ready or not _NUMPY_AVAILABLE:
            return []
        import numpy as np
        q_emb = self.model.encode(query, convert_to_tensor=True)
        cos = st_util.cos_sim(q_emb, self.embeddings)[0]
        cos = cos.cpu().numpy() if hasattr(cos, "cpu") else np.array(cos)

        candidates = list(range(len(self.kb_sentences)))
        if domain:
            base_domain = _normalize_domain(domain)
            candidates = [i for i, (_, d, _) in enumerate(self.kb_sentences)
                          if d.upper() == base_domain]

        scored: List[Tuple[str, str, str, float]] = []
        for i in candidates:
            sentence, dom, src = self.kb_sentences[i]
            score = float(cos[i])
            if score > 0.25:
                scored.append((sentence, dom, src, score))

        scored.sort(key=lambda x: x[3], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Rule-Based Verifier (heuristic, no downloads)
# ---------------------------------------------------------------------------

class RuleBasedVerifier:
    NEGATION_WORDS = r"\b(not|never|no|none|neither|nor|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|unable|ineffective|incapable|unsuccessful|fails to|does not work|is not effective)\b"
    CONTRAST_PHRASES = r"\b(rather than|instead of|in place of|as opposed to|not \w+ but)\b"
    ANTONYM_PAIRS = [
        ("single", "multiple"), ("few", "many"), ("all", "none"),
        ("always", "never"), ("can", "cannot"), ("able", "unable"),
        ("include", "exclude"), ("allow", "deny"), ("permit", "forbid"),
        ("true", "false"), ("yes", "no"), ("on", "off"), ("static", "dynamic"),
        ("mutable", "immutable"), ("override", "overload"),
    ]
    STOPWORDS = set("""
        a an the and or but if then else for on in at to of with by from as is are was were be been being
        have has had do does did will would could should may might must shall can need ought used using use
        it its they them their there here this that these those what which who whom whose where when why how
        all any both each few more most other some such own same so than too very just now also only even
        back over under again further once into out off up down
    """.split())

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def verify(self, claim_text: str, domain: str):
        """
        Returns (verdict, confidence, evidence, source, matched_sentence,
                 retrieval_score, candidates, features, label_probs).
        """
        self.kb.load()
        retrieved = self.kb.retrieve_rule(claim_text, top_k=5, domain=domain)
        if not retrieved:
            return ("No Evidence", 0.30, "", "", "", 0.0, retrieved, {}, {})

        best_sent, best_dom, best_src, best_score = retrieved[0]
        is_contradiction = self._is_contradiction(claim_text, best_sent)

        HIGH = 0.50
        MOD = 0.25
        features = self._extract_rule_features(claim_text, best_sent, best_score, is_contradiction)

        if best_score >= HIGH:
            if is_contradiction:
                return ("Contradicted", min(0.95, 0.62 + best_score * 0.33),
                        best_sent, best_src, best_sent, best_score, retrieved,
                        features, {})
            return ("Supported", min(0.97, 0.58 + best_score * 0.39),
                    best_sent, best_src, best_sent, best_score, retrieved,
                    features, {})

        if best_score >= MOD:
            key_coverage = features.get("key_term_coverage", 0.0)
            if is_contradiction:
                return ("Contradicted", min(0.88, 0.52 + best_score * 0.30 + key_coverage * 0.10),
                        best_sent, best_src, best_sent, best_score, retrieved,
                        features, {})
            if key_coverage >= 0.5:
                return ("Supported", min(0.85, 0.45 + best_score * 0.30 + key_coverage * 0.10),
                        best_sent, best_src, best_sent, best_score, retrieved,
                        features, {})
            return "No Evidence", round(best_score, 2), best_sent, best_src, best_sent, best_score, retrieved, features, {}

        return "No Evidence", round(best_score, 2), best_sent, best_src, best_sent, best_score, retrieved, features, {}

    def _extract_rule_features(self, claim: str, evidence: str, score: float,
                               is_contradiction: bool) -> Dict[str, float]:
        """Explainability: rule-based feature attribution."""
        claim_lower = claim.lower()
        ev_lower = evidence.lower()

        claim_tokens = set(re.findall(r"[a-z0-9]+", claim_lower))
        ev_tokens = set(re.findall(r"[a-z0-9]+", ev_lower))
        overlap = len(claim_tokens & ev_tokens) / len(claim_tokens | ev_tokens) if (claim_tokens | ev_tokens) else 0.0

        claim_has_neg = bool(re.search(self.NEGATION_WORDS, claim_lower)) or bool(
            re.search(self.CONTRAST_PHRASES, claim_lower)
        )
        ev_has_neg = bool(re.search(self.NEGATION_WORDS, ev_lower)) or bool(
            re.search(self.CONTRAST_PHRASES, ev_lower)
        )
        neg_mismatch = 1.0 if (claim_has_neg != ev_has_neg) and overlap > 0.20 else 0.0

        antonym_mismatch = 0.0
        for a, b in self.ANTONYM_PAIRS:
            ca = bool(re.search(r"\b" + re.escape(a) + r"\b", claim_lower))
            cb = bool(re.search(r"\b" + re.escape(b) + r"\b", claim_lower))
            ea = bool(re.search(r"\b" + re.escape(a) + r"\b", ev_lower))
            eb = bool(re.search(r"\b" + re.escape(b) + r"\b", ev_lower))
            if ((ca and eb) or (cb and ea)) and overlap > 0.22:
                antonym_mismatch = 1.0
                break

        claim_nums = set(re.findall(r"\d{4}|\d+\.?\d*", claim_lower))
        ev_nums = set(re.findall(r"\d{4}|\d+\.?\d*", ev_lower))
        num_mismatch = 1.0 if (claim_nums and ev_nums and not claim_nums.intersection(ev_nums)
                               and overlap > 0.18) else 0.0

        key_terms = self._key_terms(claim)
        ev_terms = self._key_terms(evidence)
        key_cov = (len(key_terms & ev_terms) / len(key_terms)) if key_terms else 0.0

        return {
            "token_overlap": round(overlap, 3),
            "negation_mismatch": neg_mismatch,
            "antonym_mismatch": antonym_mismatch,
            "numeric_mismatch": num_mismatch,
            "key_term_coverage": round(key_cov, 3),
            "retrieval_similarity": round(score, 3),
        }

    @staticmethod
    def _key_terms(text: str) -> set:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return tokens - RuleBasedVerifier.STOPWORDS

    def _is_contradiction(self, claim: str, evidence: str) -> bool:
        claim_lower = claim.lower()
        ev_lower = evidence.lower()
        claim_has_neg = bool(re.search(self.NEGATION_WORDS, claim_lower)) or bool(
            re.search(self.CONTRAST_PHRASES, claim_lower)
        )
        ev_has_neg = bool(re.search(self.NEGATION_WORDS, ev_lower)) or bool(
            re.search(self.CONTRAST_PHRASES, ev_lower)
        )
        topic_overlap = self._token_overlap(claim_lower, ev_lower)
        if claim_has_neg != ev_has_neg and topic_overlap > 0.20:
            return True
        for a, b in self.ANTONYM_PAIRS:
            ca = bool(re.search(r"\b" + re.escape(a) + r"\b", claim_lower))
            cb = bool(re.search(r"\b" + re.escape(b) + r"\b", claim_lower))
            ea = bool(re.search(r"\b" + re.escape(a) + r"\b", ev_lower))
            eb = bool(re.search(r"\b" + re.escape(b) + r"\b", ev_lower))
            if ((ca and eb) or (cb and ea)) and topic_overlap > 0.22:
                return True
        if re.search(self.CONTRAST_PHRASES, ev_lower) and topic_overlap > 0.25:
            m = re.search(r"(?:rather than|instead of)\s+([a-z0-9 ]+)", ev_lower)
            if m and m.group(1).strip() in claim_lower:
                return True
        claim_nums = set(re.findall(r"\d{4}|\d+\.?\d*", claim_lower))
        ev_nums = set(re.findall(r"\d{4}|\d+\.?\d*", ev_lower))
        if claim_nums and ev_nums and not claim_nums.intersection(ev_nums):
            if topic_overlap > 0.18:
                return True
        return False

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta = set(re.findall(r"[a-z0-9]+", a))
        tb = set(re.findall(r"[a-z0-9]+", b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def predict_proba_for_evidence(self, claim_text: str, evidence: str) -> List[float]:
        """
        Smooth 3-class probabilities [P(Supported), P(Contradicted), P(No Evidence)]
        for a (possibly perturbed) claim against a fixed evidence sentence.
        Used by SHAP and LIME in rule-based mode.
        """
        if not claim_text or not claim_text.strip() or not evidence or not evidence.strip():
            return [0.05, 0.05, 0.90]

        claim_lower = claim_text.lower()
        ev_lower = evidence.lower()
        overlap = self._token_overlap(claim_lower, ev_lower)
        seq_ratio = __import__("difflib").SequenceMatcher(None, claim_lower, ev_lower).ratio()
        sim = 0.6 * overlap + 0.4 * seq_ratio

        key_terms = self._key_terms(claim_text)
        ev_terms = self._key_terms(evidence)
        key_cov = (len(key_terms & ev_terms) / len(key_terms)) if key_terms else 0.0

        is_contra = self._is_contradiction(claim_text, evidence)
        feats = self._extract_rule_features(claim_text, evidence, sim, is_contra)
        contra_signals = (
            feats.get("negation_mismatch", 0.0)
            + feats.get("antonym_mismatch", 0.0)
            + feats.get("numeric_mismatch", 0.0)
            + (0.8 if is_contra else 0.0)
        )

        # Logits tuned to align with RuleBasedVerifier decisions while varying smoothly
        support_logit = 3.2 * sim + 1.8 * key_cov - 2.6 * min(1.5, contra_signals)
        contra_logit = 2.8 * min(1.5, contra_signals) + 1.6 * sim - 1.1
        no_ev_logit = 2.6 * (1.0 - sim) + 1.0 * (1.0 - key_cov) - 0.8

        logits = [support_logit, contra_logit, no_ev_logit]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        total = sum(exps) or 1.0
        return [e / total for e in exps]

    def predict_proba_batch(self, claim_texts: List[str], evidence: str) -> List[List[float]]:
        return [self.predict_proba_for_evidence(t, evidence) for t in claim_texts]


# ---------------------------------------------------------------------------
# Transformer NLI Verifier (DeBERTa-MNLI)
# ---------------------------------------------------------------------------

class NLITransformerVerifier:
    """
    Augmented verification using DeBERTa-MNLI.
    Premise = retrieved evidence sentence. Hypothesis = claim.
    Output: label probabilities for explainability.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._ready = False
        self._error: Optional[str] = None

    def load(self) -> bool:
        if not _TRANSFORMERS_AVAILABLE:
            self._error = "transformers/torch not installed"
            return False
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()
            self._ready = True
            return True
        except Exception as e:
            self._error = str(e)
            return False

    def verify(self, claim_text: str, evidence: str):
        """
        Returns (verdict, confidence, evidence, source, matched_sentence,
                 retrieval_score, candidates, features, label_probs).
        """
        if not self._ready or not evidence or self.tokenizer is None or self.model is None:
            return ("No Evidence", 0.30, "", "", "", 0.0, [], {}, {})

        try:
            inputs = self.tokenizer(
                evidence,
                claim_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                logits = self.model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1).tolist()

            id2label = getattr(self.model.config, "id2label", None) or {}
            label_probs: Dict[str, float] = {
                "Supported": 0.0,
                "Contradicted": 0.0,
                "No Evidence": 0.0,
            }
            for idx, prob in enumerate(probs):
                raw = str(id2label.get(idx, id2label.get(str(idx), f"LABEL_{idx}"))).lower()
                mapped = NLI_LABEL_MAP.get(raw, "No Evidence")
                label_probs[mapped] = round(float(prob), 4)

            verdict = max(label_probs, key=lambda k: label_probs[k])
            confidence = float(label_probs[verdict])
            return verdict, confidence, evidence, "transformer_kb", evidence, 0.0, [], {}, label_probs
        except Exception:
            return "No Evidence", 0.30, "", "", "", 0.0, [], {}, {}

    def predict_proba_batch(
        self,
        claim_texts: List[str],
        evidence: str,
        batch_size: int = 16,
    ) -> List[List[float]]:
        """
        Batched 3-class probabilities [P(Supported), P(Contradicted), P(No Evidence)]
        for SHAP / LIME perturbations against a fixed evidence sentence.
        """
        if not self._ready or not evidence or self.tokenizer is None or self.model is None:
            return [[0.05, 0.05, 0.90] for _ in claim_texts]

        id2label = getattr(self.model.config, "id2label", None) or {}
        idx_to_out: Dict[int, int] = {}
        out_order = {"Supported": 0, "Contradicted": 1, "No Evidence": 2}
        num_labels = getattr(self.model.config, "num_labels", 3)
        for idx in range(num_labels):
            raw = str(id2label.get(idx, id2label.get(str(idx), f"LABEL_{idx}"))).lower()
            mapped = NLI_LABEL_MAP.get(raw, "No Evidence")
            idx_to_out[idx] = out_order[mapped]

        results: List[List[float]] = []
        for start in range(0, len(claim_texts), batch_size):
            batch = [t if t and t.strip() else " " for t in claim_texts[start:start + batch_size]]
            premises = [evidence] * len(batch)
            inputs = self.tokenizer(
                premises,
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                ordered = [0.0, 0.0, 0.0]
                for i, p in enumerate(row):
                    ordered[idx_to_out.get(i, 2)] += float(p)
                results.append(ordered)
        return results


# ---------------------------------------------------------------------------
# Claim Decomposer
# ---------------------------------------------------------------------------

class ClaimDecomposer:
    CONJUNCTIONS = r"\b(?:and|but|however|therefore|moreover|furthermore|in addition|on the other hand|while|whereas|although|because|since)\b"

    def __init__(self, llm_model_name: Optional[str] = None):
        self.llm = None
        self.llm_model_name = llm_model_name
        if llm_model_name and _TRANSFORMERS_AVAILABLE:
            try:
                self.llm = pipeline("text2text-generation", model=llm_model_name)
            except Exception:
                self.llm = None

    def decompose(self, text: str) -> List[str]:
        if self.llm is not None:
            try:
                return self._decompose_llm(text)
            except Exception:
                pass
        return self._decompose_rule(text)

    def _decompose_llm(self, text: str) -> List[str]:
        prompt = (
            "Break the following text into independent, atomic, verifiable claims. "
            "Return one claim per line, no numbering, no extra explanation:\n\n"
            f"{text}"
        )
        out = self.llm(prompt, max_length=512, do_sample=False)
        generated = out[0]["generated_text"] if isinstance(out, list) else str(out)
        claims = [c.strip("-• \t") for c in generated.split("\n") if c.strip()]
        claims = [c for c in claims if len(c) >= 8]
        return claims or self._decompose_rule(text)

    def _decompose_rule(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        text = re.sub(r"\s+", " ", text.strip())
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text)
        claims: List[str] = []
        for sent in raw_sentences:
            sent = sent.strip()
            if len(sent) < 8:
                continue
            parts = re.split(self.CONJUNCTIONS, sent, flags=re.IGNORECASE)
            for part in parts:
                part = part.strip(" ,;:.-")
                if len(part) >= 8:
                    claims.append(part)
        seen = set()
        unique: List[str] = []
        for c in claims:
            key = c.lower()
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique


# ---------------------------------------------------------------------------
# Explainability Builder (SHAP-style lightweight feature attribution)
# ---------------------------------------------------------------------------

class ClaimExplainer:
    """
    Builds human-readable and chart-ready explanations for each claim verdict.
    Direction convention: positive values push toward 'Contradicted',
    negative values push toward 'Supported'.
    """

    @staticmethod
    def build_explanation(claim_text: str, verdict: str, confidence: float,
                          method: str, features: Dict[str, float],
                          label_probs: Dict[str, float],
                          retrieval_score: float,
                          candidates: List[Tuple[str, str, str, float]]) -> Tuple[Dict[str, float], str]:
        """
        Returns (chart_features, explain_html).
        chart_features: dict of feature_name -> signed value for bar chart.
        """
        chart: Dict[str, float] = {}
        html_parts: List[str] = []

        html_parts.append(f"<b>Verdict:</b> {verdict}  |  <b>Confidence:</b> {confidence:.2f}  |  <b>Method:</b> {method.title()}")
        html_parts.append("<hr>")

        if method == "rule":
            # Rule-based feature attribution
            overlap = features.get("token_overlap", 0.0)
            key_cov = features.get("key_term_coverage", 0.0)
            neg = features.get("negation_mismatch", 0.0)
            ant = features.get("antonym_mismatch", 0.0)
            num = features.get("numeric_mismatch", 0.0)
            sim = features.get("retrieval_similarity", 0.0)

            chart["Token Overlap (→ Supported)"] = -overlap
            chart["Key Term Coverage (→ Supported)"] = -key_cov
            chart["Negation Mismatch (→ Contradicted)"] = neg
            chart["Antonym Mismatch (→ Contradicted)"] = ant
            chart["Numeric Mismatch (→ Contradicted)"] = num

            html_parts.append("<b>Rule-Based Evidence Features:</b>")
            html_parts.append(f"<ul>"
                              f"<li>Token overlap with evidence: {overlap:.2f}</li>"
                              f"<li>Key-term coverage: {key_cov:.2f}</li>"
                              f"<li>Negation mismatch: {'Yes' if neg else 'No'}</li>"
                              f"<li>Antonym mismatch: {'Yes' if ant else 'No'}</li>"
                              f"<li>Numeric mismatch: {'Yes' if num else 'No'}</li>"
                              f"</ul>")

            if verdict == "Contradicted":
                html_parts.append("<p style='color:#c0392b;'><b>Reason:</b> The claim conflicts with retrieved curriculum evidence "
                                  "(negation, antonym, or numeric mismatch detected).</p>")
            elif verdict == "Supported":
                html_parts.append("<p style='color:#1e7a3d;'><b>Reason:</b> Strong textual overlap with retrieved evidence; "
                                  "claim is entailed by the knowledge base.</p>")
            else:
                html_parts.append("<p style='color:#b7950b;'><b>Reason:</b> Insufficient evidence in curriculum knowledge base to verify.</p>")

        else:
            # Transformer explainability
            retr = retrieval_score if retrieval_score else 0.0
            chart["Retrieval Cosine (→ Supported)"] = -retr
            if label_probs:
                chart["NLI: Entailment (→ Supported)"] = -label_probs.get("Supported", 0.0)
                chart["NLI: Contradiction (→ Contradicted)"] = label_probs.get("Contradicted", 0.0)
                chart["NLI: Neutral (→ No Evidence)"] = label_probs.get("No Evidence", 0.0)

            html_parts.append("<b>Transformer (DeBERTa-MNLI) NLI Probabilities:</b>")
            html_parts.append("<ul>")
            for lbl in ["Supported", "Contradicted", "No Evidence"]:
                p = label_probs.get(lbl, 0.0)
                html_parts.append(f"<li>{lbl}: {p:.3f}</li>")
            html_parts.append("</ul>")

            if candidates:
                html_parts.append("<b>Top Retrieved Evidence (RAG):</b>")
                html_parts.append("<ul>")
                for sent, dom, src, sc in candidates[:3]:
                    html_parts.append(f"<li><i>{ihtml.escape(sent[:150])}</i> <small>(score: {sc:.3f}, source: {ihtml.escape(src)})</small></li>")
                html_parts.append("</ul>")

        explain_html = "\n".join(html_parts)
        return chart, explain_html


# ---------------------------------------------------------------------------
# Main Detection Engine
# ---------------------------------------------------------------------------

class HallucinationDetector:
    """
    Retrieval-Augmented Verification Framework orchestrator.
    mode: 'rule' | 'transformer' | 'hybrid'
    """

    def __init__(self, kb_dir: str | Path,
                 mode: str = "hybrid",
                 nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
                 embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 llm_model_name: Optional[str] = None):
        self.kb = KnowledgeBase(kb_dir)
        self.mode = mode
        self.use_transformers = mode in ("transformer", "hybrid")

        self.rule_verifier = RuleBasedVerifier(self.kb)
        self.decomposer = ClaimDecomposer(llm_model_name)
        self.explainer = ClaimExplainer()
        self.shap_explainer = SHAPClaimExplainer()
        self.lime_explainer = LIMEClaimExplainer()

        # Transformer components (lazy-loaded)
        self.embed_retriever: Optional[EmbeddingRetriever] = None
        self.nli_verifier: Optional[NLITransformerVerifier] = None
        self._transformer_loaded = False
        self._nli_model_name = nli_model_name
        self._embed_model_name = embed_model_name

    def _ensure_transformers(self) -> bool:
        if self._transformer_loaded:
            return (self.embed_retriever is not None and self.embed_retriever._ready) or \
                   (self.nli_verifier is not None and self.nli_verifier._ready)
        self._transformer_loaded = True
        if not _TRANSFORMERS_AVAILABLE:
            return False
        ok = False
        if self.mode in ("transformer", "hybrid"):
            self.embed_retriever = EmbeddingRetriever(self.kb, self._embed_model_name)
            if self.embed_retriever.load():
                ok = True
            self.nli_verifier = NLITransformerVerifier(self._nli_model_name)
            if self.nli_verifier.load():
                ok = True
        return ok

    def _build_claim(self, claim_id: str, text: str, domain: str,
                     verdict: str, confidence: float, evidence: str,
                     src: str, matched: str, method: str,
                     retrieval_score: float, candidates: List,
                     features: Dict, label_probs: Dict) -> Claim:
        chart_features, explain_html = self.explainer.build_explanation(
            text, verdict, confidence, method, features, label_probs,
            retrieval_score, candidates
        )
        return Claim(
            claim_id=claim_id,
            text=text,
            domain=domain,
            verdict=verdict,
            confidence=round(confidence, 4),
            evidence=evidence,
            source_document=src,
            explanation=self._build_explanation(verdict, confidence, evidence),
            matched_sentence=matched,
            method=method,
            retrieval_score=round(retrieval_score, 4),
            retrieved_candidates=candidates,
            label_probabilities=label_probs,
            explain_features=chart_features,
            explain_html=explain_html,
        )

    @staticmethod
    def _build_explanation(verdict: str, confidence: float, evidence: str) -> str:
        if verdict == "Supported":
            return f"Claim is supported by curriculum knowledge base (confidence {confidence:.2f}). Evidence: {evidence[:160]}..."
        if verdict == "Contradicted":
            return f"Claim contradicts curriculum knowledge base (confidence {confidence:.2f}). Evidence: {evidence[:160]}..."
        return f"No sufficient evidence found in curriculum knowledge base (confidence {confidence:.2f})."

    def _compute_aggregates(self, result: VerificationResult) -> None:
        total = len(result.claims)
        result.total_claims = total
        if total == 0:
            result.overall_factuality = 0.0
            result.hallucination_rate = 0.0
            return
        supported = sum(1 for c in result.claims if c.verdict == "Supported")
        contradicted = sum(1 for c in result.claims if c.verdict == "Contradicted")
        no_evidence = sum(1 for c in result.claims if c.verdict == "No Evidence")
        result.supported_count = supported
        result.contradicted_count = contradicted
        result.no_evidence_count = no_evidence
        denom = supported + contradicted
        result.overall_factuality = round(supported / denom, 4) if denom else 0.0
        result.hallucination_rate = round(contradicted / total, 4)

    def analyze_claim(self, claim_text: str, domain: str = "STEM") -> VerificationResult:
        claim_id = f"CLM_{abs(hash(claim_text)) % 100000:05d}"
        method = "rule"
        verdict, confidence = "No Evidence", 0.30
        evidence, src, matched = "", "", ""
        retrieval_score, candidates = 0.0, []
        features, label_probs = {}, {}

        if self.use_transformers:
            self._ensure_transformers()
            if (self.embed_retriever is not None and self.embed_retriever._ready and
                    self.nli_verifier is not None and self.nli_verifier._ready):
                retrieved = self.embed_retriever.retrieve(claim_text, top_k=5, domain=domain)
                if retrieved:
                    best_sent, best_dom, best_src, best_score = retrieved[0]
                    v, c, _, _, _, _, _, _, lp = self.nli_verifier.verify(claim_text, best_sent)
                    verdict, confidence = v, c
                    evidence, src, matched = best_sent, best_src, best_sent
                    retrieval_score, candidates = best_score, retrieved
                    label_probs = lp
                    method = "transformer"
                if confidence < 0.45:
                    rv, rc, re_, rs, rm, rscore, rcand, rfeat, _ = self.rule_verifier.verify(claim_text, domain)
                    if rc > confidence:
                        verdict, confidence = rv, rc
                        evidence, src, matched = re_, rs, rm
                        retrieval_score, candidates = rscore, rcand
                        features = rfeat
                        method = "rule"
                        label_probs = {}
            else:
                verdict, confidence, evidence, src, matched, retrieval_score, candidates, features, label_probs = \
                    self.rule_verifier.verify(claim_text, domain)
                method = "rule"
        else:
            verdict, confidence, evidence, src, matched, retrieval_score, candidates, features, label_probs = \
                self.rule_verifier.verify(claim_text, domain)
            method = "rule"

        claim = self._build_claim(claim_id, claim_text, domain, verdict, confidence,
                                  evidence, src, matched, method, retrieval_score,
                                  candidates, features, label_probs)
        result = VerificationResult(claims=[claim], domain=domain, mode=self.mode)
        self._compute_aggregates(result)
        return result

    def analyze_response(self, response_text: str, domain: str = "STEM") -> VerificationResult:
        self.kb.load()
        claim_texts = self.decomposer.decompose(response_text)
        claims: List[Claim] = []
        for idx, ctext in enumerate(claim_texts, start=1):
            claim_id = f"CLM_{idx:03d}"
            method = "rule"
            verdict, confidence = "No Evidence", 0.30
            evidence, src, matched = "", "", ""
            retrieval_score, candidates = 0.0, []
            features, label_probs = {}, {}

            if self.use_transformers:
                self._ensure_transformers()
                if (self.embed_retriever is not None and self.embed_retriever._ready and
                        self.nli_verifier is not None and self.nli_verifier._ready):
                    retrieved = self.embed_retriever.retrieve(ctext, top_k=5, domain=domain)
                    if retrieved:
                        best_sent, best_dom, best_src, best_score = retrieved[0]
                        v, c, _, _, _, _, _, _, lp = self.nli_verifier.verify(ctext, best_sent)
                        verdict, confidence = v, c
                        evidence, src, matched = best_sent, best_src, best_sent
                        retrieval_score, candidates = best_score, retrieved
                        label_probs = lp
                        method = "transformer"
                    if confidence < 0.45:
                        rv, rc, re_, rs, rm, rscore, rcand, rfeat, _ = self.rule_verifier.verify(ctext, domain)
                        if rc > confidence:
                            verdict, confidence = rv, rc
                            evidence, src, matched = re_, rs, rm
                            retrieval_score, candidates = rscore, rcand
                            features = rfeat
                            method = "rule"
                            label_probs = {}
                else:
                    verdict, confidence, evidence, src, matched, retrieval_score, candidates, features, label_probs = \
                        self.rule_verifier.verify(ctext, domain)
                    method = "rule"
            else:
                verdict, confidence, evidence, src, matched, retrieval_score, candidates, features, label_probs = \
                    self.rule_verifier.verify(ctext, domain)
                method = "rule"

            claims.append(self._build_claim(claim_id, ctext, domain, verdict, confidence,
                                            evidence, src, matched, method, retrieval_score,
                                            candidates, features, label_probs))

        result = VerificationResult(claims=claims, domain=domain, mode=self.mode)
        self._compute_aggregates(result)
        return result

    def batch_verify(self, claims: List[Dict[str, str]]) -> List[VerificationResult]:
        return [self.analyze_claim(item.get("text", ""), item.get("domain", "STEM"))
                for item in claims]

    def _make_xai_predictor(self, claim: Claim):
        """Return (predict_proba_fn, active_method) for SHAP / LIME on a verified claim."""
        evidence = claim.evidence
        use_nli = (
            claim.method == "transformer"
            and self.nli_verifier is not None
            and self.nli_verifier._ready
        )
        if use_nli:
            def _predict_nli(texts: List[str]):
                return self.nli_verifier.predict_proba_batch(texts, evidence)
            return _predict_nli, "transformer"

        def _predict_rule(texts: List[str]):
            return self.rule_verifier.predict_proba_batch(texts, evidence)
        return _predict_rule, "rule"

    def explain_claim_shap(self, claim: Claim, max_evals: int = 64) -> SHAPResult:
        """Compute genuine token-level SHAP values for a verified Claim."""
        predict_fn, method = self._make_xai_predictor(claim)
        return self.shap_explainer.explain(
            claim_text=claim.text,
            evidence=claim.evidence,
            predict_proba_fn=predict_fn,
            verdict=claim.verdict,
            method=method,
            max_evals=max_evals,
        )

    def explain_claim_lime(
        self,
        claim: Claim,
        num_samples: int = 80,
        num_features: int = 10,
    ) -> LIMEResult:
        """Compute genuine token-level LIME weights for a verified Claim."""
        predict_fn, method = self._make_xai_predictor(claim)
        return self.lime_explainer.explain(
            claim_text=claim.text,
            evidence=claim.evidence,
            predict_proba_fn=predict_fn,
            verdict=claim.verdict,
            method=method,
            num_samples=num_samples,
            num_features=num_features,
        )


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    det = HallucinationDetector(base_dir / "data" / "knowledge_base", mode="rule")
    for text, dom in [
        ("Java supports multiple inheritance of classes.", "JAVA"),
        ("A primary key cannot contain NULL values.", "DBMS"),
        ("Deadlock has four necessary conditions.", "OS"),
    ]:
        res = det.analyze_claim(text, dom)
        c = res.claims[0]
        print(f"[{c.verdict}] {c.confidence:.2f} ({c.method}) | {text}")
        print(f"    Explain features: {c.explain_features}")
