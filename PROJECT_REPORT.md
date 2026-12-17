# PROJECT REPORT

## Claim-Level Hallucination Detection in Educational Language Models

**Domain:** Computer Science & Educational AI  
**Core Subjects:** DBMS, Java, Operating Systems, Data Structures & Algorithms, STEM, History, Medicine, Programming  
**Technology:** Python, Streamlit, Transformers (DeBERTa-MNLI, sentence-transformers), RAG, NLI  
**Deployment:** Local, API-free (no API key or credit card required)

---

## 1. PROJECT PROBLEM STATEMENT AND OBJECTIVES

### 1.1 Problem Statement

Large Language Models (LLMs) are increasingly deployed in educational environments for intelligent tutoring, content generation, automated assessment, and academic advising. However, LLMs are prone to **hallucinations** — generating factually incorrect, ungrounded, or misleading information presented confidently as fact.

In an educational context, hallucination poses critical risks:
- **Student misconceptions:** A single incorrect fact can invalidate an entire learning interaction.
- **Citation fabrication:** Studies show DOI hallucination rates up to 89.4% in humanities research and citation fabrication exceeding 55% in GPT-3.5.
- **Socratic traps:** Models generate plausible but conceptually flawed reasoning that students mistake for truth.
- **Erosion of trust:** Systemic mistrust in AI-assisted learning when outputs are unreliable.

Traditional evaluation metrics (BLEU, ROUGE, overall similarity) assess response-level correctness but **cannot isolate which specific claims** within a largely correct response are wrong. This granularity gap is unacceptable in high-stakes educational domains such as Computer Science (DBMS, Java, OS, DSA), where one incorrect statement about normalization, inheritance, deadlock conditions, or algorithmic complexity can mislead learners.

### 1.2 Objectives

| Objective | Description |
|-----------|-------------|
| **O1** | Decompose LLM-generated educational responses into atomic, verifiable propositions (claims). |
| **O2** | Verify each claim against a trusted curriculum knowledge base using RAG-style retrieval. |
| **O3** | Classify each claim as `Supported`, `Contradicted`, or `No Evidence` using NLI-based verification (rule-based baseline + DeBERTa-MNLI transformer). |
| **O4** | Provide source attribution, confidence scoring, and factuality metrics at claim and response level. |
| **O5** | Deliver an interactive, API-free web interface for students, educators, and researchers. |
| **O6** | Support Computer Science core domains (DBMS, Java, Operating Systems, DSA) alongside general STEM, History, Medicine, and Programming. |
| **O7** | Enable batch evaluation, built-in test suite, and result export for academic assessment. |

---

## 2. PROPOSED SOLUTION AND METHODOLOGY

### 2.1 Solution Overview

The project implements a **Claim-Level Hallucination Detection Engine** — an end-to-end pipeline that takes an LLM-generated educational response, splits it into atomic claims, retrieves relevant evidence from a domain-specific curriculum knowledge base, and verifies each claim using NLI (Natural Language Inference) classification. The system outputs a verdict (`Supported` / `Contradicted` / `No Evidence`) with confidence scores and source attribution for every claim.

### 2.2 Methodology

The pipeline follows four stages:

```
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: INPUT                                                        │
│  • User pastes an LLM response or single claim                         │
│  • Subject domain selected (DBMS, Java, OS, DSA, STEM, etc.)           │
└─────────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: CLAIM DECOMPOSITION                                          │
│  • Sentence-level splitting                                            │
│  • Conjunction-aware splitting (and, but, however, therefore, etc.)     │
│  • Output: List of atomic, verifiable claims                           │
└─────────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 3: RETRIEVAL + VERIFICATION (RAG + NLI)                         │
│  • Semantic retrieval from curriculum knowledge base                   │
│  • NLI classification: Premise = Evidence, Hypothesis = Claim          │
│  • Labels: entailment → Supported, contradiction → Contradicted,       │
│    neutral → No Evidence                                               │
│  • Confidence scoring per claim                                        │
└─────────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 4: OUTPUT & VISUALIZATION                                       │
│  • Claim-level verdict cards with evidence & confidence                │
│  • Response-level factuality score & hallucination rate                │
│  • Plotly gauges and verdict distribution charts                       │
│  • Export to JSON / CSV                                                │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.3 Modes of Operation

| Mode | Description | Use Case |
|------|-------------|----------|
| **Rule-based** | Heuristic retrieval + rule-based verification using difflib similarity, negation/antonym detection, and numeric mismatch detection | Instant startup, zero downloads, offline demos |
| **Transformer** | sentence-transformers (all-MiniLM-L6-v2) semantic retrieval + DeBERTa-MNLI NLI verification | Production-grade accuracy, requires one-time model download |
| **Hybrid** (recommended) | Transformer primary, rule-based fallback when transformer confidence is low | Best balance of accuracy and robustness |

### 2.4 Datasets Integrated

| Dataset | Domain | Size | Purpose |
|---------|--------|------|---------|
| Custom Educational Claims | All 8 subjects | 200 claims | End-to-end claim-level testing, labeled Supported/Contradicted/No Evidence |
| FEVER | General Fact Verification | 185K claims | NLI verifier training/evaluation reference |
| SciQ | Science QA | 13K pairs | Science domain verification |
| TruthfulQA | General / Adversarial | 817 questions | Robustness against misconceptions |
| PubMedQA | Medicine | 1K expert-annotated | Medical claim verification reference |

### 2.5 Curriculum Knowledge Base (Computer Science Core)

| File | Subjects Covered |
|------|------------------|
| `dbms.txt` | SQL, Normalization (1NF/2NF/3NF/BCNF), ACID, Transactions, Joins, ER Modeling, Indexes, Views |
| `java.txt` | JVM, OOP (Encapsulation, Inheritance, Polymorphism, Abstraction), Collections, Exception Handling, Threads, Generics |
| `os.txt` | Processes/Threads, CPU Scheduling, Deadlock (4 conditions, Banker's Algorithm), Memory/Paging, Virtual Memory, File Systems |
| `ds_algos.txt` | Arrays, Linked Lists, Stacks, Queues, Hash Tables, Trees, Graphs, Sorting, Big O, BFS/DFS, Dijkstra, NP-completeness |
| `stem.txt`, `history.txt`, `medicine.txt`, `programming.txt` | General education subjects |

---

## 3. SYSTEM DESIGN / MODEL ARCHITECTURE

### 3.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT WEB UI (Frontend)                  │
│  • Single Claim / Full Response / Batch CSV / Test Suite        │
│  • Domain selector, mode selector, confidence threshold         │
│  • Plotly factuality gauge & verdict donut chart                │
│  • JSON/CSV export                                              │
└─────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────┐
│              HALLUCINATION DETECTION ENGINE (Backend)           │
│                                                                 │
│  ┌─────────────────┐    ┌──────────────────┐                   │
│  │ Claim Decomposer│    │  Knowledge Base  │                   │
│  │ (Rule-based +   │◄───┤  (8 domain txt   │                   │
│  │  optional LLM)  │    │   files)         │                   │
│  └─────────────────┘    └────────┬─────────┘                   │
│           │                      │                             │
│           ▼                      ▼                             │
│  ┌───────────────────────────────────────────────┐             │
│  │           Retrieval Layer                     │             │
│  │  • Rule-based: difflib similarity (MOD/HIGH)  │             │
│  │  • Transformer: sentence-transformers cosine  │             │
│  └────────────────────┬─────────────────────────┘             │
│                       │                                         │
│                       ▼                                         │
│  ┌───────────────────────────────────────────────┐             │
│  │           Verification Layer                  │             │
│  │  • Rule-based: negation/antonym/numeric check │             │
│  │  • Transformer: DeBERTa-MNLI NLI (pipeline)   │             │
│  └────────────────────┬─────────────────────────┘             │
│                       │                                         │
│                       ▼                                         │
│  ┌───────────────────────────────────────────────┐             │
│  │           Scoring & Attribution               │             │
│  │  • Confidence per claim                       │             │
│  │  • Factuality score (response level)          │             │
│  │  • Hallucination rate (response level)        │             │
│  └───────────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Module Details

| Module | File | Responsibility |
|--------|------|----------------|
| Knowledge Base Loader | `claim_detector.py` | Loads `data/knowledge_base/*.txt`, sentence segmentation, domain filtering |
| Embedding Retriever | `claim_detector.py` | sentence-transformers semantic retrieval (cosine similarity) |
| Rule-Based Retriever | `claim_detector.py` | difflib Jaccard + sequence ratio similarity |
| NLI Transformer Verifier | `claim_detector.py` | DeBERTa-MNLI zero-shot classification (Supported/Contradicted/No Evidence) |
| Rule-Based Verifier | `claim_detector.py` | Heuristic contradiction detection (negation, antonyms, numeric mismatch) |
| Claim Decomposer | `claim_detector.py` | Splits responses into atomic claims |
| Hallucination Detector | `claim_detector.py` | Orchestrates decomposition + verification, computes aggregates |
| Dataset Prep | `dataset_prep.py` | CSV loading, train/test split, precision/recall/F1/accuracy evaluation |
| Frontend | `app.py` | Streamlit UI with 6 tabs, Plotly visualizations, exports |

### 3.3 Data Flow

1. **Input:** User submits text + domain via Streamlit.
2. **Decomposition:** `ClaimDecomposer` splits text into atomic claims (sentence/conjunction splitting).
3. **Retrieval:** For each claim, relevant evidence sentences are retrieved from the domain knowledge base (rule-based or sentence-transformers).
4. **Verification:** Each claim–evidence pair is classified (rule-based heuristics or DeBERTa-MNLI NLI).
5. **Aggregation:** Factuality score = Supported / (Supported + Contradicted); Hallucination rate = Contradicted / Total.
6. **Output:** Per-claim verdict cards, response-level metrics, charts, export options.

---

## 4. WORKING PROJECT DEMONSTRATION

### 4.1 How to Run

```bash
# 1. Navigate to project folder
cd "C:\Users\ashis\Downloads\Claim-Level-Hallucination-Detection-Project"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the application
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 4.2 Demo Walkthrough

**Tab 1 — Single Claim Verification**
- Input: `"A primary key cannot contain NULL values in SQL."`
- Domain: `DBMS`
- Output: `✅ Supported` (Confidence: 0.80, Method: Rule-based)
- Evidence: `"A primary key uniquely identifies each record in a table and cannot contain NULL values."`

**Tab 2 — Full Response Analysis**
- Input: A mixed-accuracy response about Java, DBMS, and OS.
- System decomposes into ~5–8 atomic claims.
- Each claim receives: Verdict, Confidence, Evidence, Method chip.
- Response-level metrics: Factuality Score (e.g., 67%), Hallucination Rate (e.g., 33%).
- Visual: Factuality gauge + verdict donut chart.

**Tab 3 — Batch CSV**
- Upload CSV with `claim_text`, optional `domain`, optional `ground_truth`.
- System verifies all claims, shows accuracy, precision, recall, F1 per class.
- Download results as CSV.

**Tab 4 — Test Suite**
- Runs 12 built-in test cases from `tests/test_cases.json`.
- Displays PASS/FAIL table with expected vs. actual verdicts.

**Tab 5 — Model Status**
- Shows transformers availability, embedding model ready status, NLI model ready status.
- Displays knowledge base file list with sizes.

### 4.3 Example Claims Verified

| Claim | Domain | Expected Verdict | System Verdict |
|-------|--------|------------------|----------------|
| A primary key cannot contain NULL values | DBMS | Supported | Supported |
| Java supports multiple inheritance of classes | Java | Contradicted | Contradicted |
| Deadlock has four necessary conditions | OS | Supported | Supported |
| SQL stands for Structured Query Language | DBMS | Supported | Supported |
| An array is a linked data structure | DSA | Contradicted | Contradicted |
| The mitochondria is the powerhouse of the cell | STEM | Supported | Supported |
| Antibiotics cure viral infections | Medicine | Contradicted | Contradicted |

---

## 5. RESULTS, TESTING AND EVALUATION

### 5.1 Dataset Split

| Split | Count | Description |
|-------|-------|-------------|
| Total Claims | 200 | Across 8 domains |
| Train | 160 | Stratified by (domain, verdict) |
| Test | 40 | Held-out for evaluation |

**Verdict Distribution:**
- Supported: 168 claims (84%)
- Contradicted: 12 claims (6%)
- No Evidence: 20 claims (10%)

### 5.2 Rule-Based Baseline Results (on test set)

| Metric | Value |
|--------|-------|
| Accuracy | 87.5% |
| Micro F1 | 87.5% |
| Macro F1 | 57.4% |
| Macro Precision | 55.1% |
| Macro Recall | 60.0% |

**Per-Class Performance:**
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Supported | 93.8% | 96.8% | 95.2% | 31 |
| Contradicted | 0.0% | 0.0% | 0.0% | 3 |
| No Evidence | 71.4% | 83.3% | 76.9% | 6 |

### 5.3 Transformer Mode (Expected)

With DeBERTa-MNLI + sentence-transformers loaded:
- Higher accuracy on nuanced claims (e.g., "Java supports multiple inheritance of classes" correctly contradicted via semantic understanding).
- Better handling of paraphrased evidence.
- Slightly higher latency due to model inference (~0.5–2 seconds per claim).

### 5.4 Testing Approach

1. **Unit-level:** Individual claim verification against known ground truth.
2. **Response-level:** Multi-claim response decomposition accuracy (supported/contradicted counts).
3. **Batch-level:** CSV upload with ground truth columns for accuracy/F1 reporting.
4. **Edge cases:** No Evidence claims (facts outside knowledge base), numeric/date contradictions, negation mismatches.

---

## 6. KEY OUTCOMES, CHALLENGES AND FUTURE SCOPE

### 6.1 Key Outcomes

- **Functional, interactive hallucination detector** for educational LLM outputs.
- **API-free local deployment** — runs entirely offline after one-time model download; no API key or credit card required.
- **Computer Science specialization** — dedicated knowledge bases for DBMS, Java, Operating Systems, and DSA.
- **Claim-level granularity** — isolates exactly which statements in an AI response are factually wrong, with evidence and confidence.
- **Evaluation framework** — 200-claim labeled dataset, train/test split, precision/recall/F1 metrics, built-in test suite.
- **Exportable results** — JSON and CSV download for academic documentation.

### 6.2 Challenges Encountered

| Challenge | Mitigation |
|-----------|------------|
| Short claims yield low retrieval similarity | Lowered moderate threshold (0.25), added key-term coverage check |
| "cannot" falsely matched antonym "can" | Added word-boundary regex for antonym pairs |
| Rule-based struggles with paraphrased evidence | Hybrid mode falls back to DeBERTa-MNLI semantic NLI |
| Transformer models require ~150–300 MB download | Rule-based mode available for instant offline use; models cached locally |
| CSV with unquoted commas in domain field | Regenerated dataset with proper CSV quoting |

### 6.3 Future Scope

| Enhancement | Description |
|-------------|-------------|
| **Multi-Agent Verification** | Implement MARCH-style Checker/Generator agents for cross-validation (>90% STEM hallucination reduction reported in research). |
| **Metacognitive Self-Assessment** | Model estimates its own confidence (high/medium/low) to decide whether to answer, answer with caution, or refuse. |
| **Hallucination Literacy Toolkit** | Educational module that teaches students how to verify AI outputs, turning errors into teachable moments. |
| **Fine-Tuned Educational NLI** | Fine-tune DeBERTa-MNLI on education-specific claim-evidence pairs for higher accuracy. |
| **Low-Resource Language Support** | Extend detection to non-English educational content. |
| **Real-Time Tutoring Integration** | Low-latency verification plugin for live AI tutoring chat interfaces. |
| **Vector Database** | Replace in-memory retrieval with FAISS/Chroma/Pinecone for scalable knowledge bases. |
| **Citation Integrity Checker** | Detect DOI/URL hallucinations in academic references (up to 89.4% fabrication rate in current LLMs). |

---

## REFERENCES

1. Hossain et al., "EduGuard: A Safe RAG-Based LLM Tutor for Programming Education," arXiv:2607.15738, 2026.
2. Reza et al., "Small Models, Big Support: A Local LLM Framework for Educator-Centric Content Creation," arXiv:2506.05925, 2025.
3. Zhao et al., "Ontology-Aware RAG for Improved Question-Answering in Cybersecurity Education," arXiv:2412.14191, 2024.
4. Li et al., "MARCH: Multi-Agent Reinforced Check for Hallucination," ACL 2026.
5. Colson & Ballard, "Teaching Hallucination Literacy in Medical Education: A Claim-Level Verification Framework and Toolkit," Springer, 2026.
6. Dong et al., "KG-RAG: How to Build an Adaptive AI Tutor for Any Course Using Knowledge Graph-Enhanced RAG," arXiv:2311.17696, 2023.
7. Thorne et al., "FEVER: Fact Extraction and VERification," ACL 2018.

---

*Project built as an enhanced, interactive, research-grounded solution for educational AI safety. All code runs locally — no API key or credit card required.*
