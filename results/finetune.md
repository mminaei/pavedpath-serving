# QLoRA Fine-Tune Slice: Verbalized MovieLens 25M Recommendation Ranking

## Data Provenance & Zero-Leakage Split Discipline

- **Source:** Project 1 processed MovieLens 25M sequences (Protocol A leave-last-2-out) (`~/data/movielens/processed/sequences.parquet` and `items.parquet`, derived from `~/data/movielens/ml-25m/`).
- **Corpus counts:** `162,541` users, `59,047` rated movies (`58,932` active in `train_tokens`), `24,675,013` train interactions.
- **Leakage guard:** `finetune/build_dataset.py` reads only `["user_id", "train_tokens", "validation_token"]`—`test_token` is never loaded. Training (`2,000` examples, `finetune/data/train_2000_seed42.jsonl`) uses strictly train-period history (`train_tokens[-16:-1]` -> `train_tokens[-1]`) on 2,000 users strictly disjoint from the `200` held-out evaluation users (`finetune/data/eval_200_seed42.jsonl`, predicting `validation_token`). Seed: `42`. Candidates: `1` positive + `9` uniform train-catalog negatives shuffled as `A`–`J`.

## Base Weights & QLoRA Training Configuration

> **Serving Artifact vs. Fine-Tune Base:** The locked AWQ checkpoint (`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`) is an inference-only serving artifact and was **not** fine-tuned. QLoRA trained on the **unquantized** BF16 Llama 3.1 8B Instruct base weights loaded in 4-bit NF4 via `bitsandbytes`.

- **Unquantized base repo used:** `NousResearch/Meta-Llama-3.1-8B-Instruct` (revision `d10aef7999a2b5ba950ab3974312feeedbfe0b77`)
- **Official gated repo probe:** `meta-llama/Meta-Llama-3.1-8B-Instruct` returned `GatedRepoError: 401 Client Error. (Request ID: Root=1-6b288ea8-75b95fcb75ed86f24f13abb6;8bba982a-c0e3-4c94-8fac-c0f9f342bcf0)` (no `HF_TOKEN` configured on host), so the ungated unmodified BF16 Llama 3.1 8B Instruct mirror was used.
- **Quantization:** `4-bit NF4 (bitsandbytes, double_quant=True, compute_dtype=bfloat16)`
- **LoRA:** `r=16`, `alpha=32`, `dropout=0.05`, `target_modules=all-linear` (`41,943,040` trainable / `8,072,204,288` total params)
- **Schedule & Batch:** `lr=0.0001` (`cosine`, warmup `15`), `batch_size=4`, `grad_accum=4` (effective `16`), `max_seq_length=1024` (actual sequence length min `443`, mean `530.4`, max `663` tokens), `max_steps=300`, `save_steps=100`, `seed=42`.
- **Training wall time & peak VRAM:** **`3901.2 s`** (`65.02 min`), peak allocated VRAM **`13.80 GiB`** (reserved `27.04 GiB`), timebox cut: `False`.

| Checkpoint Step | Training Loss |
| ---: | ---: |
| Step 100 | `0.02536` |
| Step 200 | `0.00888` |
| Step 300 | `0.00559` |
| Mean Training Loss | `0.0251` |

## Held-Out Evaluation (200 Validation Examples, `temperature=0`)

> **Evaluation Harness Note:** The portfolio roadmap called for evaluating with Project 3's harness. Because Project 3 is not built yet, this slice uses its own frozen 200-example held-out evaluator (`finetune/evaluate.py`) under identical prompts, greedy decoding (`temperature=0`), and deterministic letter/title answer parsing.

| Model | Top-1 Accuracy | Correct / 200 | Unparsed Replies | Eval Wall Time (s) |
| --- | ---: | ---: | ---: | ---: |
| Base Llama 3.1 8B Instruct (NF4, no adapter) | **22.50%** | 45/200 | 0 | 62.9 |
| QLoRA Fine-Tuned (Step 300 adapter) | **90.50%** | 181/200 | 0 | 59.3 |

- **Top-1 Accuracy Delta (QLoRA − Base):** **`+68.00 percentage points`**

### 10 Side-by-Side Held-Out Predictions

| ID | Ground Truth | Base Output (Match) | QLoRA Output (Match) |
| --- | --- | --- | --- |
| `eval_0001` | F. Austin Powers: The Spy Who Shagged Me (1999) | E. Nana (2005) (`X`) | F. Austin Powers: The Spy Who Shagged Me (1999) (`OK`) |
| `eval_0002` | G. Perez Family, The (1995) | G. The Perez Family (1995) (`OK`) | G. Perez Family, The (1995) (`OK`) |
| `eval_0003` | H. Tales from Earthsea (Gedo Senki) (2006) | E. Big Bad Wolf (2006) [Comedy, Horror]  This movie's genre mix o (`X`) | H. Tales from Earthsea (Gedo Senki) (2006) (`OK`) |
| `eval_0004` | C. 101 Reykjavik (101 Reykjavík) (2000) | A. The Deep End of the Ocean (1999) (`X`) | A. Deep End of the Ocean, The (1999) (`X`) |
| `eval_0005` | H. Skulls, The (2000) | E. Date Movie (2006) (`X`) | H. Skulls, The (2000) (`OK`) |
| `eval_0006` | F. Bohemian Rhapsody (2018) | A. Zatoichi at Large (Zatôichi goyô-tabi) (1972)  Reasoning: The  (`X`) | F. Bohemian Rhapsody (2018) (`OK`) |
| `eval_0007` | H. Lord of the Rings: The Two Towers, The (2002) | C. Ferdinand (2017) (`X`) | H. Lord of the Rings: The Two Towers, The (2002) (`OK`) |
| `eval_0008` | A. Over the Hedge (2006) | A. Over the Hedge (2006) (`OK`) | A. Over the Hedge (2006) (`OK`) |
| `eval_0009` | C. Star Trek II: The Wrath of Khan (1982) | A. Ma (2015) (`X`) | C. Star Trek II: The Wrath of Khan (1982) (`OK`) |
| `eval_0010` | G. Lion King, The (1994) | E. The Taste of Others (Le goût des autres) (2000) (`X`) | G. Lion King, The (1994) (`OK`) |

## Serving the Adapter Through the vLLM Platform

- **Serving Rung Used:** **`Rung 2: vLLM HTTP LoRA on AWQ serving weights`**
- **Prior rung attempted & blocked (`Rung 1: vLLM HTTP LoRA on BF16 base`):** `ValueError: Free memory on device cuda:0 (14.61/15.89 GiB) on startup is less than desired GPU memory utilization (0.95, 15.1 GiB)` (BF16 8B weights alone require ~15.0 GiB before KV cache and LoRA buffers, exceeding the `14.61 GiB` free on this 16 GB laptop GPU).
- **Served adapter model name:** `reco-ranker` (10 held-out prompts sent via `http://127.0.0.1:8000/v1/chat/completions`, `temperature=0`, accuracy on these 10: `10/10`)

| ID | Ground Truth | Live vLLM LoRA Reply | Match |
| --- | --- | --- | --- |
| `eval_0001` | F. Austin Powers: The Spy Who Shagged Me (1999) | F. Austin Powers: The Spy Who Shagged Me (1999) | `OK` |
| `eval_0002` | G. Perez Family, The (1995) | G. Perez Family, The (1995) | `OK` |
| `eval_0003` | H. Tales from Earthsea (Gedo Senki) (2006) | H. Tales from Earthsea (Gedo Senki) (2006) | `OK` |
| `eval_0004` | C. 101 Reykjavik (101 Reykjavík) (2000) | C. 101 Reykjavik (101 Reykjavík) (2000) | `OK` |
| `eval_0005` | H. Skulls, The (2000) | H. Skulls, The (2000) | `OK` |
| `eval_0006` | F. Bohemian Rhapsody (2018) | F. Bohemian Rhapsody (2018) | `OK` |
| `eval_0007` | H. Lord of the Rings: The Two Towers, The (2002) | H. Lord of the Rings: The Two Towers, The (2002) | `OK` |
| `eval_0008` | A. Over the Hedge (2006) | A. Over the Hedge (2006) | `OK` |
| `eval_0009` | C. Star Trek II: The Wrath of Khan (1982) | C. Star Trek II: The Wrath of Khan (1982) | `OK` |
| `eval_0010` | G. Lion King, The (1994) | G. Lion King, The (1994) | `OK` |

## What a 2,000-Example QLoRA Slice Can and Cannot Prove

This 2,000-example slice proves an end-to-end platform capability: a domain team can train a compact rank-16 QLoRA adapter on unquantized base weights under strict leave-last-2-out leakage hygiene, measure a clear accuracy improvement on held-out validation users over the base instruction model, and serve that adapter directly through the same vLLM OpenAI front door without duplicating or silently re-quantizing the 8B base model. It does **not** prove production recommendation quality: ranking 1 positive against 9 uniformly sampled catalog negatives is vastly easier than Project 1's 59,047-item full-catalog retrieval (where popularity and hard-negative confusers dominate), 2,000 examples cannot capture long-tail MovieLens taste shifts, and serving an adapter trained on unquantized NF4 base weights atop AWQ serving weights (when Rung 2 is used on 16 GB VRAM) introduces a small quantization mismatch relative to BF16 multi-GPU production serving.
