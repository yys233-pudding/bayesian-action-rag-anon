# Bayesian Action-RAG & OPeRA VLM Ablation (Anonymous Code Release)

Official anonymous code and prediction-log release accompanying the double-blind submission:
**"From Believability to Behavioral Fidelity: A Critical Analysis of ShopCART and Bayesian Action-Sequence Retrieval for Human Behavior Simulation."**

## Repository Contents

- `run_vlm_500.py`: Controlled $2 \times 2$ VLM ablation on `NEU-HAI/OPeRA` ($N=500$ paired steps, 50 unseen sessions, `Qwen2.5-VL-3B-Instruct` via Ollama). Reproduces **Table 3**.
- `run_bayesian_action_rag.py`: Complete official `NEU-HAI/ShopCART` test-split benchmark ($N=1{,}147$ causal steps across all 357 unseen sessions; 3,091 disjoint training transitions indexed; zero bias-hint prompts; verbatim Appendix A prompt for both M1 and Stage 2). Reproduces **Table 4**.
- `run_shopcart_full_test.py`: Shared helper module imported by `run_bayesian_action_rag.py` (HF REST dataset fetcher, Compact HTML Product Extractor, topic-free Action-Code & semantic encoders, evaluation metrics, McNemar & 10,000-iteration paired session-permutation tests).
- `reproduce.sh`: End-to-end reproduction script using local Ollama.
- `results/vlm_500/`: Verified summary (`vlm_500_summary.json`) and per-step prediction log (`vlm_500.jsonl`) for Table 3.
- `results/shopcart_1147/`: Verified summaries (`full_1149_summary.json`, `m1_baseline_summary.json`) and per-step logs (`m1_zeroshot.jsonl`, `stage1_probs.jsonl`, `stage2_ground.jsonl`) for Table 4.

## Setup

### 1. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Local Inference Server (Ollama)
Install [Ollama](https://ollama.com/) and pull the exact models used in the paper:
```bash
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```
Ensure Ollama is serving on `http://localhost:11434` (`ollama serve`).

## Reproducing Paper Results

Datasets (`NEU-HAI/OPeRA` and `NEU-HAI/ShopCART`) are automatically downloaded and cached locally via the public Hugging Face Datasets Server API when running the scripts (no raw dataset files or Amazon screenshots are redistributed here).

### Experiment 1: OPeRA $2 \times 2$ VLM Ablation (Table 3, $N=500$)
```bash
python3 run_vlm_500.py \
  --model qwen2.5vl:3b \
  --samples 500 \
  --batch-size 50 \
  --workers 2 \
  --max-html-chars 4800 \
  --max-side 768 \
  --out-dir results_vlm_500_repro
```

### Experiment 2: ShopCART Complete Test-Split Bayesian Action-RAG (Table 4, $N=1{,}147$)
```bash
python3 run_bayesian_action_rag.py \
  --llm-model qwen2.5:7b \
  --embed-model nomic-embed-text \
  --train-rows 4000 \
  --max-test 0 \
  --batch-size 50 \
  --workers 2 \
  --top-k 15 \
  --seed 42 \
  --out-dir results_shopcart_1147_repro \
  --cache-dir results_shopcart_1147_repro/cache
```

Or run both sequentially:
```bash
bash reproduce.sh
```

## Verified Summary Results

### Table 3: OPeRA $2 \times 2$ VLM Ablation ($N=500$, `Qwen2.5-VL-3B-Instruct Q4_K_M`)

| Condition | Micro | Macro | Type | Illegal | Buy | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C1: Text (No Reason) | 4.00% | 7.10% | 13.2% | **2.2%** | 0.0% | 6.7s |
| C2: Text (+ Reason) | **11.20%** | 5.58% | **78.4%** | 54.2% | 2.2% | 9.9s |
| C3: Text+Img (No Reason) | 8.60% | **10.94%** | 35.6% | 24.2% | 0.0% | 17.3s |
| C4: Text+Img (+ Reason) | 9.00% | 5.23% | 69.6% | 81.8% | 3.2% | 20.1s |

### Table 4: ShopCART Complete Official Test Split ($N=1{,}147$, 357 Sessions, `Qwen2.5-7B-Instruct Q4_K_M`)

| Method | Macro | Micro | Out.F1 | FinEx | Cat% | Ill | JSD | Buy% | Trm% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M1: Zero-Shot (App. A, NR) | 4.73% | 4.88% | 36.84% | 9.64% | 26.7% | **8.6%** | 0.4543 | 23.4% | 0.0% |
| M2: Two-Stage (No RAG, $\alpha=0$) | 6.28% | 5.41% | 38.97% | 10.47% | 29.7% | 12.0% | 0.4598 | 24.6% | 0.3% |
| M3: Random-RAG ($\alpha=0.5$) | 7.78% | 6.80% | 38.25% | 15.70% | 30.2% | 10.9% | 0.3381 | 22.6% | 6.5% |
| M4a: Semantic-RAG ($\alpha=0.5$) | 8.77% | 8.37% | 38.66% | 19.56% | 33.5% | 11.8% | 0.2556 | 12.7% | 9.8% |
| M4b: Semantic-RAG ($\alpha=0.7$) | 10.69% | 9.76% | 34.88% | 23.97% | 35.0% | 10.8% | **0.2079** | **7.5%** | 14.9% |
| **M5: Action-Code ($\alpha=0.5$)** | 13.41% | 11.33% | **39.77%** | 29.75% | 34.4% | 9.7% | 0.2821 | 20.7% | 14.0% |
| **M6: Action-Code ($\alpha=0.7$)** | **14.63%** | **11.68%** | 35.90% | **31.13%** | **35.0%** | 9.0% | 0.2270 | 16.6% | **18.3%** |
| *Human Ground Truth* | *100%* | *100%* | *100%* | *100%* | *100%* | *0.0%* | *0.0000* | *3.6%* | *28.1%* |
