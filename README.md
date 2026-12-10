# BanglaMedGuard: A Retrieval-Augmented Small Language Model Framework for Health Misinformation Detection in Bangla Social Media

**Authors:** Tasnim Rahman, Fayruz Humayra, Tamim Tanjil Molla, and Alin  
**Affiliation:** Department of Computer Science and Engineering, University of Information Technology and Sciences (UITS), Dhaka, Bangladesh

---

## Overview

Health misinformation on Bangla social media poses serious public health risks—such as delayed medical consultation and vaccine hesitancy—while informal Bangla text (spelling variations, transliteration, code-mixing) and scarce annotated data make automated verification challenging.

**BanglaMedGuard** investigates whether retrieval-augmented generation (RAG) using a compact instruction-tuned small language model (**Qwen2.5-1.5B-Instruct**) and cross-lingual dense retrieval over English medical fact-checking evidence (**PUBHEALTH**) improves distinguishing **FALSE** from **MISLEADING** Bangla health claims compared to standalone SLMs and supervised transformer/linear baselines.

> **Disclaimer:** This project is a research prototype designed to assess already disputed claims across two unreliable categories (`FALSE` vs. `MISLEADING`). It is **not** a general medical fact-checker for verifying true claims or a clinical decision-support tool.

---

## Datasets & Preprocessing

### 1. Bangla Claims — BD-FakeDetect (Health Subset)
- Source dataset starts with **5,929** Bangla fact-checking records (`content/text`, `label`, `claim_type`).
- Missing text is converted to empty strings and duplicate texts are removed (**5,886** rows remaining).
- Label mapping & filtering:
  - `FALSE`, `SCAM` $\rightarrow$ `FALSE`
  - `MISLEADING`, `ALTERED` $\rightarrow$ `MISLEADING`
  - Other labels are excluded.
- Filtering `claim_type` with keywords (`health|medical|medicine|covid|vaccine`) yields **764** health claims (**621** `FALSE`, **143** `MISLEADING`).
- **Final 5-System Split (`random_state=42`, stratified 64/16/20):**

| Split | FALSE | MISLEADING | Total |
| :--- | :---: | :---: | :---: |
| **Training** | 397 | 91 | 488 |
| **Validation** | 100 | 23 | 123 |
| **Test** | 124 | 29 | 153 |
| **Total** | **621** | **143** | **764** |

*(Note: A preliminary TF-IDF + Logistic Regression baseline experiment instead uses all **611** non-test claims for training/cross-validation.)*

### 2. English Evidence Corpus — PUBHEALTH
- Cleaned and mapped (`false` $\rightarrow$ `FALSE`, `mixture` $\rightarrow$ `MISLEADING`), yielding **4,435** train, **544** dev, and **589** test records.
- `main_text` source documents are split into **120-word** passages with a **30-word** overlap and deduplicated into **54,366** evidence segments indexed for retrieval (not used to train the Bangla classifiers).

---

## Methodology & Models Evaluated

1. **Preliminary Baseline:** TF-IDF (max 10,000 features, 1–2 n-grams, sublinear TF) + class-balanced Logistic Regression (`max_iter=1000`), evaluated with 5-fold stratified CV and an 80/20 split.
2. **Fine-Tuned Transformer Baselines** (using `csebuetnlp/normalizer`, `max_length=256`, 4 epochs, batch size 16, LR `2e-5`, weight decay `0.01`, class-weighted cross-entropy loss $w_c = N / (2n_c)$ with $N=488$, best checkpoint by validation Macro F1):
   - **BanglaBERT** (`csebuetnlp/banglabert`)
   - **mBERT** (`bert-base-multilingual-cased`)
   - **XLM-RoBERTa** (`xlm-roberta-base`)
3. **Standalone Small Language Model (SLM):** Zero-shot prompt-based **Qwen2.5-1.5B-Instruct** with greedy decoding (max 10 new tokens) on normalized test claims.
4. **RAG + SLM (`BanglaMedGuard`):**
   - Passages and queries embedded with `intfloat/multilingual-e5-small` (384-dim normalized vectors with `passage:` and `query:` prefixes) and indexed in a **FAISS** `IndexFlatIP` index (cosine similarity).
   - Top-3 retrieved passages are combined with the claim in a structured prompt for **Qwen2.5-1.5B-Instruct** (max input 2,048 tokens, max output 120 new tokens).
   - A best-passage similarity threshold of **0.40** logs a diagnostic `FOUND` vs. `NEI` (Not Enough Evidence) flag without blocking generation; unrecognized verdict strings default to `FALSE` during evaluation.

---

## Experimental Results

### Classification Comparison (153 Bangla Test Claims)

| System | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **BanglaBERT** | 0.6732 | 0.5371 | 0.5474 | 0.5369 |
| **mBERT** | 0.6405 | 0.5458 | 0.5669 | 0.5383 |
| **XLM-RoBERTa** | 0.6667 | 0.5592 | 0.5830 | **0.5575** |
| **SLM Only (Qwen2.5-1.5B)** | **0.8105** | 0.4052 | 0.5000 | 0.4477 |
| **RAG + SLM** | 0.5948 | 0.4993 | 0.4990 | 0.4836 |

- **Key Takeaways:**
  - **XLM-RoBERTa** achieves the highest Macro F1 (**0.5575**) among the five final systems; **BanglaBERT** achieves the highest ROC-AUC (**0.6482**) among the three transformers (vs. **0.6026** for XLM-RoBERTa and **0.5859** for mBERT).
  - The **preliminary TF-IDF + Logistic Regression** baseline achieves **0.552 ± 0.027** 5-fold CV Macro F1 and **0.5629** holdout Macro F1 under its separate 611-sample training setup.
  - **Standalone SLM** suffers from majority-class collapse (predicting `FALSE` for all 153 test claims). Adding **RAG** increases Macro F1 to **0.4836** and recovers **10/29** (`0.3448` recall) `MISLEADING` claims, but drops overall accuracy to **0.5948** as `FALSE` recall decreases from `1.0000` to `0.6532` (`81/124`).

### RAG & Explanation Metrics

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Precision@1 (PUBHEALTH)** | 0.7436 | Evaluated over 589 English PUBHEALTH test queries |
| **Precision@3 (PUBHEALTH)** | 0.6746 | Gold claim ID overlap proxy |
| **Precision@5 (PUBHEALTH)** | 0.6041 | Gold claim ID overlap proxy |
| **Explanation ROUGE-L** | 0.1757 | Computed on 100 sampled PUBHEALTH test claims (`seed=42`) |
| **Grounding Similarity** | 0.8959 | Cosine similarity between generated explanations and retrieved evidence |
| **Evidence FOUND / NEI Rate** | 1.0000 / 0.0000 | All 153 Bangla test claims exceeded the `0.40` similarity threshold |

---

## Limitations & Future Work

- **Class Imbalance & Label Space:** Only `FALSE` and `MISLEADING` claims are evaluated (no `TRUE` or `NEI` ground-truth labels in the Bangla evaluation set), with strong majority skew (`621` vs. `143`).
- **Cross-Lingual & Known-Corpus Retrieval:** Evidence comes from an English benchmark (PUBHEALTH) whose test documents were indexed, which may retrieve topically similar passages that do not directly verify Bangla claims or independent medical sources.
- **Evaluation Scope:** Single-split runs without repeated seeds, statistical significance tests, strict verdict-parsing isolation, or clinical validation.
- **Future Directions:** Incorporate `TRUE` and `INSUFFICIENT EVIDENCE` labels, balance classes, build a native Bangla medical evidence corpus, run controlled ablations and multi-seed evaluations, and improve verdict parsing and domain-specific instruction tuning.
