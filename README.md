# RAG Faithfulness Evaluation

A modular, reproducible evaluation pipeline for measuring **faithfulness and attribution** in Retrieval-Augmented Generation (RAG) systems.

> Evaluates whether LLM generators actually use retrieved documents or silently fall back on parametric memory.

---

## Overview

This project implements three custom metrics — **Faithfulness**, **Attribution Precision (AttrP)**, and **Retrieval-Faithfulness Gap (RFG)** — and runs five controlled ablation experiments across retrievers, generators, prompt styles, top-k settings, and adversarial retrieval conditions.

**Key findings:**
- Faithfulness is uniformly low under plain prompting
- Grounding instructions improve faithfulness; CoT counterintuitively reduces it
- More passages improve faithfulness but worsen the grounding gap
- Adversarial passages cause faithfulness to double — a calibration failure
- NLI-based metrics systematically under-count faithfulness by penalising correct abstention

---

## Project Structure

```
rag_faithfulness/
├── src/
│   ├── run_eval.py          # Main evaluation script
│   ├── metrics.py           # Faithfulness, AttrP, RFG, tau sweep
│   ├── generators.py        # LLaMA and Mistral generators
│   ├── retrievers.py        # BM25 retriever with caching
│   └── data_loader.py       # NQ-Open data loader
├── scripts/
│   └── run_ablations.sh     # Full ablation runner
├── configs/                 # Experiment configs
├── results/                 # Output JSONL files (gitignored)
├── logs/                    # Run logs (gitignored)
├── cache/                   # BM25 index cache (gitignored)
├── data/                    # Wikipedia corpus (gitignored)
├── analyze_results.py       # Aggregation + plotting script
└── requirements.txt
```

---

## Metrics

Given question `q`, retrieved passages `D`, and generated answer `a`, each sentence of `a` is treated as an atomic claim.

**Faithfulness** — fraction of claims entailed by at least one passage:
```
Faithfulness(a, D) = |{c_i : ∃ d_j, NLI(d_j, c_i) > τ}| / |C(a)|
```

**Attribution Precision (AttrP)** — numerically identical to Faithfulness under binary τ.

**Retrieval-Faithfulness Gap (RFG)**:
```
RFG = Rel(D, q) - Faithfulness(a, D)
```
- Positive RFG → retrieved passages unused (grounding failure)
- Negative RFG → parametric hallucination
- RFG = 0 → ideal

NLI scoring uses `cross-encoder/nli-deberta-v3-base` — fully reproducible, no LLM API required.

---

## Experiments

| ID | Experiment | Variable |
|----|-----------|----------|
| E1 | Retriever comparison | BM25 vs Contriever |
| E2 | Generator comparison | LLaMA vs Mistral |
| E3 | Prompt style ablation | plain / grounded / cot / cited |
| E4 | Top-k ablation | k = 1, 3, 5, 10 |
| E5 | Adversarial retrieval | FEVER REFUTES passages |

---

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

### Data

Download the Wikipedia DPR passage corpus:
```bash
mkdir -p data/wiki_dpr
wget https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz -P data/wiki_dpr/
gunzip data/wiki_dpr/psgs_w100.tsv.gz
```

### Models

The pipeline uses HuggingFace models — set your token before running:
```bash
export HF_TOKEN=your_token_here
huggingface-cli login
```

Models used:
- `meta-llama/Llama-3.1-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `cross-encoder/nli-deberta-v3-base`

---

## Usage

### Single run

```bash
python src/run_eval.py \
  --num_examples 500 \
  --corpus_size 100000 \
  --top_k 5 \
  --generator mistral \
  --prompt_style grounded \
  --output_path results/bm25/prompt_ablation/n500/grounded_mistral_topk5.jsonl
```

**Prompt styles:** `plain`, `grounded`, `cot`, `cited`  
**Generators:** `mistral`, `llama`, `debug`

### Full ablation

```bash
bash scripts/run_ablations.sh 500 100000
```

Automatically skips existing output files — safe to resume after interruption.

### Multi-GPU

```bash
# Run n500 on GPU 1
CUDA_VISIBLE_DEVICES=1 bash scripts/run_ablations.sh 500 100000

# Run n1000 on GPU 2
CUDA_VISIBLE_DEVICES=2 bash scripts/run_ablations.sh 1000 100000
```

---

## Results

*To be filled after all ablation runs complete.*

### E1 & E2 — Retriever and Generator Comparison

| Retriever | Generator | Faith | Rel | RFG |
|-----------|-----------|-------|-----|-----|
| | | | | |

### E3 — Prompt Style Ablation

| Prompt | Faith | Rel | RFG |
|--------|-------|-----|-----|
| plain | | | |
| grounded | | | |
| cot | | | |
| cited | | | |

### E4 — Top-k Ablation

| k | Faith | Rel | RFG |
|---|-------|-----|-----|
| 1 | | | |
| 3 | | | |
| 5 | | | |
| 10 | | | |

### E5 — Adversarial Retrieval

| Condition | Faith | Rel | RFG |
|-----------|-------|-----|-----|
| Normal RAG | | | |
| Adversarial (FEVER) | | | |

---

## Analysis & Plots

After runs complete:

```bash
python analyze_results.py
```

Outputs to `results/plots/`:
- `tau_curve_*.png` — Faithfulness vs τ sweep per experiment
- `bar_topk_auc_*.png` — AUC vs top-k
- `bar_prompt_auc_*.png` — AUC vs prompt style
- `bar_generator_auc_*.png` — AUC vs generator
- `summary_metrics.csv` — Full results table

---

## Citation

If you use this pipeline, please cite:

```
Chava, S. S., Yun, J., Kathirvel, S., & Gupta, S. (2026).
Evaluating Faithfulness and Attribution in Retrieval-Augmented Generation Systems.
Boston University, Department of Computer Science.
```

---

## Acknowledgements

- [Natural Questions](https://ai.google.com/research/NaturalQuestions) — Kwiatkowski et al., 2019
- [DPR Wikipedia passages](https://github.com/facebookresearch/DPR) — Karpukhin et al., 2020
- [FEVER dataset](https://fever.ai/) — Thorne et al., 2018
- [ASQA](https://github.com/google-research/ASQA) — Stelmakh et al., 2022
- [RAGAS](https://github.com/explodinggradients/ragas) — Es et al., 2024