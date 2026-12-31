# MINDTRACE

## THE LLM X-RAY EXPERIENCE

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lalithesh2006/mindtrace/blob/main/notebooks/MINDTRACE.ipynb)
[![CI](https://github.com/lalithesh2006/mindtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/lalithesh2006/mindtrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)

An interactive, local-first LLM interpretability and mechanistic inspection workbench built on PyTorch, Hugging Face `transformers`, Plotly, and `ipywidgets`.

> Inspect how a causal Transformer tokenizes text, routes attention across layers and heads, shifts next-token probabilities under counterfactual prompts, and evolves token representations in neural space — with zero external LLM APIs.

---

## What MINDTRACE Visualizes

- **Tokenization Engine:** Inspect exact subword splits, token indices, and whitespace markers (`␠`, `↵`, `⇥`).
- **Next-Token Probability Radar:** Ranked top-12 next-token candidates with softmax percentages.
- **Prompt Sensitivity & Context Experiment:** Compare **Prompt A** vs **Prompt B** side-by-side and quantify the distributional shift in bits using **Jensen-Shannon Divergence (JSD)**.
- **Live Continuation:** Sample real next-token text generation directly from the loaded local model (`Qwen/Qwen3-0.6B` by default).
- **Attention Entropy Across Layers:** Measure normalized Shannon entropy per transformer layer to see where attention is broad vs. sharply focused.
- **Representation Evolution (Drift):** Track mean cosine similarity of every layer's hidden states relative to the final layer.
- **Neural Space (2D PCA Map):** Project final-layer token embeddings into 2D principal component space with sequential trajectory lines.
- **Interactive Attention X-Ray:** Explore every `(Layer, Head)` query-key attention matrix interactively.

---

## Quick Start

### Option 1: One-Click Google Colab (Recommended)
Click the **Open In Colab** badge at the top of this README, select a **T4 GPU** runtime (or CPU), and run all cells in `notebooks/MINDTRACE.ipynb`.

### Option 2: Local Python CLI (Standalone HTML Report)
```bash
git clone https://github.com/lalithesh2006/mindtrace.git
cd mindtrace
pip install -e .

python -m mindtrace   "A robot entered the warehouse, detected an obstacle, and changed its route because"   --contrast "A robot entered the warehouse, detected a low battery, and changed its route because"   --output mindtrace_report.html
```
Open `mindtrace_report.html` in any browser to inspect all interactive Plotly charts offline.

---

## Repository Structure

```text
mindtrace/
├── notebooks/
│   └── MINDTRACE.ipynb      Interactive Google Colab / Jupyter X-Ray lab
├── mindtrace/
│   ├── engine.py            Eager-attention PyTorch & Transformers inference engine
│   ├── metrics.py           Attention entropy, cosine drift & Jensen-Shannon divergence
│   ├── visuals.py           Dark-emerald Plotly visualization builders
│   └── cli.py               Standalone CLI exporting self-contained HTML X-Ray reports
├── tests/
│   └── test_metrics.py      Unit tests for math invariants & figure generation
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Interpretability Note

Attention weights and hidden-state projections are **model-internal signals**, not complete or causal explanations of model reasoning. MINDTRACE is built for transparent empirical exploration, teaching, and prompt-sensitivity experiments.

## Privacy & Cost Guarantee

Runs 100% on your local CPU/GPU or free Google Colab runtime using open-weights Hugging Face models. Zero cloud API keys, zero telemetry, **$0** runtime cost.

## License

Licensed under the [MIT License](LICENSE).
