---
title: Claim-Level Hallucination Detection
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Claim-Level Hallucination Detection in Educational Language Models

> **An Interactive, Research-Backed Framework for Detecting & Mitigating Claim-Level Hallucinations in AI-Powered Education**

---

## 1. Project Overview

### The Problem
Large Language Models (LLMs) are rapidly being deployed in educational environments — for intelligent tutoring, content creation, automated assessment, and academic advising. However, LLMs are prone to **hallucinations**: generating factually incorrect, ungrounded, or misleading information. In education, this poses serious pedagogical risks:

- **Student misconceptions** — a single incorrect fact can invalidate an entire learning interaction
- **Citation fabrication** — DOI hallucinations reach up to **89.4%** in humanities research; citation fabrication rates exceed **55%** in GPT-3.5
- **Socratic traps** — plausible but conceptually flawed reasoning that students mistake for truth
- **Erosion of trust** — systemic mistrust in AI-assisted learning

### The Solution: Claim-Level Detection
Traditional response-level evaluation (e.g., BLEU, ROUGE, overall similarity) is insufficient — it cannot isolate *which specific facts* within a largely correct response are wrong. **Claim-level hallucination detection** addresses this by:

1. **Decomposing** an LLM response into atomic, verifiable propositions (claims)
2. **Verifying** each claim against a trusted knowledge base (curriculum, textbooks, course documents)
3. **Classifying** each claim as `Supported`, `Contradicted`, or `No Evidence` using NLI-based verifiers
4. **Attributing** sources and providing token-level grounding explanations
5. **Scoring** factuality at the claim, response, and domain level

### Impact (Research-Backed)
| Metric | Result | Source |
|--------|--------|--------|
| Post-test accuracy improvement | 68.4% → 81.2% | EduGuard pilot |
| Student over-reliance on AI | 38% → 17% | EduGuard pilot |
| Student assessment score increase | +35% (p < 0.001) | KG-RAG, 76 participants |
| Hallucination reduction | 60.8% | GenEdu framework |
| Faithfulness increase | 344.5% | GenEdu framework |
| STEM hallucination rate reduction | >90% | MARCH multi-agent |
| High-level hallucination accuracy (History) | 81% | RAG warning systems |

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     INTERACTIVE WEB UI (Streamlit)              │
│  • Input LLM response / educational text                        │
│  • Select subject domain (STEM, History, Medicine, Programming) │
│  • View claim-level decomposition & verification                │
│  • Explore grounding heatmaps & source attributions             │
│  • Run batch evaluation on test datasets                        │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CLAIM DETECTION ENGINE (Python)              │
│                                                                 │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │ Claim       │  │ Claim        │  │ NLI Verifier        │   │
│  │ Decomposer  │  │ Verifier     │  │ (DeBERTa/MNLI)      │   │
│  │ (LLM-based) │  │ Engine       │  │ Supported /         │   │
│  └─────────────┘  └──────────────┘  │  Contradicted /     │   │
│         │                           │  No Evidence        │   │
│         ▼                           └─────────────────────┘   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              RAG Grounding & Retrieval                  │   │
│  │  • Vector search over curriculum knowledge base         │   │
│  │  • Source citation & DOI verification                   │   │
│  │  • Token-level grounding heatmaps                       │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                     KNOWLEDGE BASE (Curriculum)                 │
│  • STEM: Physics, Chemistry, Biology, Mathematics               │
│  • History: World events, dates, figures                        │
│  • Medicine: Anatomy, pharmacology, clinical guidelines         │
│  • Programming: Python, algorithms, data structures             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Datasets Used

This project integrates multiple **proper, publicly available datasets** plus a curated educational claims dataset:

| Dataset | Domain | Size | Purpose |
|---------|--------|------|---------|
| **FEVER** | General Fact Verification | 185K claims | Train/evaluate NLI verifier (Supported/Refuted/NotEnoughInfo) |
| **SciQ** | Science QA | 13K pairs | Science domain claim verification |
| **TruthfulQA** | General / Adversarial | 817 questions | Test robustness against misconceptions |
| **PubMedQA** | Medicine | 1K expert-annotated | Medical claim verification |
| **Curriculum KB (Custom)** | Education | 50+ documents | Domain-specific grounding for RAG |
| **Educational Claims (Custom)** | Multi-subject | 200 claims | End-to-end claim-level detection testing |

### Custom Educational Claims Dataset (`data/educational_claims.csv`)
Contains 200+ atomic claims across STEM, History, Medicine, and Programming — each labeled `Supported`, `Contradicted`, or `No Evidence` against the curriculum knowledge base. Includes:
- Claim text
- Subject domain
- Ground truth label
- Source document reference
- Confidence score
- Explanation

---

## 4. Features

### ✅ Interactive Features
- **Single-claim verification**: Paste any educational claim and get instant verdict
- **Full-response analysis**: Paste an entire LLM response; the app decomposes it into claims and verifies each
- **Domain selection**: Choose STEM, History, Medicine, or Programming for context-aware verification
- **Confidence threshold tuning**: Adjust how strict the verifier is
- **Batch evaluation**: Upload a CSV of claims and get a full evaluation report with metrics
- **Visualizations**: Factuality score gauges, claim verdict distribution charts, grounding heatmaps
- **Export results**: Download verification results as JSON/CSV

### ✅ Technical Features
- Claim decomposition into atomic propositions
- NLI-based verification (Supported / Contradicted / No Evidence)
- RAG-style retrieval from curriculum knowledge base
- Source attribution & citation integrity checking
- Factuality scoring per claim and per response
- Multi-subject knowledge base
- REST-friendly modular Python backend

---

## 5. How to Run

### Prerequisites
- Python 3.9 or higher
- pip

### Installation
```bash
cd "C:/Users/ashis/Downloads/Claim-Level-Hallucination-Detection-Project"
pip install -r requirements.txt
```

### Run the Interactive App
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

### Run Tests
```bash
python -m pytest tests/ -v
```

---

## 6. Project Structure

```
Claim-Level-Hallucination-Detection-Project/
├── README.md                    # This file (enhanced project documentation)
├── app.py                       # Interactive Streamlit web application
├── claim_detector.py            # Core claim detection & verification engine
├── dataset_prep.py              # Dataset loading & preparation utilities
├── requirements.txt             # Python dependencies
├── data/
│   ├── educational_claims.csv   # Curated educational claims dataset (200+ claims)
│   └── knowledge_base/          # Curriculum documents for RAG grounding
│       ├── stem.txt
│       ├── history.txt
│       ├── medicine.txt
│       └── programming.txt
├── tests/
│   └── test_cases.json          # Sample inputs & expected outputs for validation
└── utils/
    └── __init__.py
```

---

## 7. Example Usage

### Single Claim Verification
**Input:** "The mitochondria is the powerhouse of the cell."
**Domain:** STEM / Biology
**Verdict:** ✅ Supported
**Evidence:** Mitochondria generate most of the cell's supply of ATP, used as a source of chemical energy.
**Confidence:** 0.94

### Full Response Analysis
**Input (LLM response about the French Revolution):**
> "The French Revolution began in 1789 with the storming of the Bastille. King Louis XVI was executed by guillotine in 1793. Napoleon Bonaparte became emperor in 1789."

**Results:**
| Claim | Verdict | Confidence | Evidence |
|-------|---------|------------|----------|
| French Revolution began in 1789 | ✅ Supported | 0.97 | Estates-General convened May 1789; Bastille stormed July 14, 1789 |
| Louis XVI executed by guillotine in 1793 | ✅ Supported | 0.96 | Executed January 21, 1793 |
| Napoleon became emperor in 1789 | ❌ Contradicted | 0.99 | Napoleon crowned Emperor in 1804, not 1789 |

**Overall Factuality Score:** 67% (2/3 claims supported)
**Flagged:** 1 contradictory claim detected

---

## 8. Evaluation Metrics

- **Precision, Recall, F1-Score** — per verdict class (Supported/Contradicted/No Evidence)
- **Overall Accuracy** — percentage of claims correctly classified
- **Factuality Score** — % of supported claims in a response
- **Hallucination Rate** — % of contradicted claims
- **Citation Integrity** — % of claims with valid, verifiable sources

---

## 9. Future Enhancements

- **Multi-agent verification** (MARCH-style Checker/Generator agents)
- **Metacognitive self-assessment** — model estimates its own confidence (high/medium/low)
- **Hallucination literacy toolkit** — teach students to verify AI outputs
- **Real-time tutoring integration** — low-latency verification for live chat
- **Low-resource language support** — detection in languages beyond English
- **Fine-tuned educational NLI model** — domain-specific verifier

---

## 10. References

1. Hossain et al., "EduGuard: A Safe RAG-Based LLM Tutor for Programming Education," arXiv:2607.15738, 2026
2. Reza et al., "Small Models, Big Support: A Local LLM Framework for Educator-Centric Content Creation," arXiv:2506.05925, 2025
3. Zhao et al., "Ontology-Aware RAG for Improved QA in Cybersecurity Education," arXiv:2412.14191, 2024
4. Li et al., "MARCH: Multi-Agent Reinforced Check for Hallucination," ACL 2026
5. Colson & Ballard, "Teaching Hallucination Literacy in Medical Education," Springer, 2026
6. Dong et al., "KG-RAG: Adaptive AI Tutor with Knowledge Graph-Enhanced RAG," arXiv:2311.17696, 2023
7. Thorne et al., "FEVER: Fact Extraction and VERification," ACL 2018

---

*Built as an enhanced, interactive, research-grounded project for educational AI safety.*
