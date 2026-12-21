"""Build fixed verbalized MovieLens 25M recommendation ranking datasets (seed 42).

Split discipline mirrors Project 1 (Protocol A leave-last-2-out):
- Reads ONLY ["user_id", "train_tokens", "validation_token"] from Project 1's processed
  sequences.parquet; test_token is NEVER loaded or touched.
- 200 held-out evaluation examples: history from train_tokens (up to last 15 items),
  positive target = validation_token (second-to-last interaction), plus 9 uniform
  train-catalog distractors excluding the user's history and validation item.
- 2,000 training examples: built strictly from train-period history ONLY on 2,000
  disjoint users (history = train_tokens[-16:-1], target = train_tokens[-1],
  plus 9 uniform train-catalog distractors excluding train_tokens; validation_token untouched).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = Path("~/data/movielens/processed").expanduser()
RAW_ML25M_DIR = Path("~/data/movielens/ml-25m").expanduser()
OUT_DIR = REPO_ROOT / "finetune" / "data"
TRAIN_OUT = OUT_DIR / "train_2000_seed42.jsonl"
EVAL_OUT = OUT_DIR / "eval_200_seed42.jsonl"
MANIFEST_OUT = OUT_DIR / "dataset_manifest.json"

SEED = 42
NUM_TRAIN = 2000
NUM_EVAL = 200
MAX_HISTORY = 15
NUM_CANDIDATES = 10
LETTERS = [chr(ord("A") + i) for i in range(NUM_CANDIDATES)]

SYSTEM_PROMPT = (
    "You are a movie recommendation ranking assistant. "
    "Choose the single candidate movie the user is most likely to watch next."
)


def format_prompt(
    history_items: list[tuple[str, str]],
    candidates: list[dict[str, str]],
) -> str:
    hist_lines = [
        f"{idx}. {title} [{genres.replace('|', ', ')}]"
        for idx, (title, genres) in enumerate(history_items, start=1)
    ]
    cand_lines = [
        f"{c['letter']}. {c['title']} [{c['genres'].replace('|', ', ')}]"
        for c in candidates
    ]
    return (
        "User watch history (oldest to most recent):\n"
        + "\n".join(hist_lines)
        + "\n\nCandidate next movies:\n"
        + "\n".join(cand_lines)
        + "\n\nWhich single candidate movie will this user watch next? "
        "Reply with only the letter and exact movie title (for example: A. Movie Title (Year))."
    )


def build_example(
    example_id: str,
    user_id: int,
    history_tokens: list[int],
    target_token: int,
    exclude_tokens: set[int],
    catalog_pool: list[int],
    item_meta: dict[int, tuple[str, str]],
    rng: random.Random,
) -> dict[str, Any]:
    negatives: list[int] = []
    seen = set(exclude_tokens)
    seen.add(target_token)
    while len(negatives) < NUM_CANDIDATES - 1:
        cand_tok = catalog_pool[rng.randrange(len(catalog_pool))]
        if cand_tok not in seen and cand_tok in item_meta:
            seen.add(cand_tok)
            negatives.append(cand_tok)

    cand_tokens = [target_token] + negatives
    rng.shuffle(cand_tokens)

    candidates: list[dict[str, Any]] = []
    correct_letter = ""
    correct_title = item_meta[target_token][0]
    for letter, tok in zip(LETTERS, cand_tokens):
        title, genres = item_meta[tok]
        candidates.append(
            {
                "letter": letter,
                "token_id": int(tok),
                "title": title,
                "genres": genres,
            }
        )
        if tok == target_token:
            correct_letter = letter

    history_items = [item_meta[t] for t in history_tokens[-MAX_HISTORY:]]
    user_prompt = format_prompt(history_items, candidates)
    target_reply = f"{correct_letter}. {correct_title}"

    return {
        "id": example_id,
        "user_id": int(user_id),
        "history_len": len(history_items),
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "candidates": candidates,
        "correct_letter": correct_letter,
        "correct_title": correct_title,
        "target_reply": target_reply,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seq_path = PROCESSED_DIR / "sequences.parquet"
    items_path = PROCESSED_DIR / "items.parquet"
    if not (seq_path.exists() and items_path.exists()):
        raise FileNotFoundError(
            f"Expected Project 1 processed parquet files at {PROCESSED_DIR}"
        )

    items_tbl = pq.read_table(items_path, columns=["token_id", "title", "genres"])
    item_meta: dict[int, tuple[str, str]] = {}
    for tok, title, genres in zip(
        items_tbl["token_id"].to_pylist(),
        items_tbl["title"].to_pylist(),
        items_tbl["genres"].to_pylist(),
    ):
        item_meta[int(tok)] = (str(title), str(genres))

    # Strict zero-leakage: NEVER read the test_token column from sequences.parquet.
    seq_tbl = pq.read_table(
        seq_path, columns=["user_id", "train_tokens", "validation_token"]
    )
    user_ids = seq_tbl["user_id"].to_pylist()
    train_lists = seq_tbl["train_tokens"].to_pylist()
    val_tokens = seq_tbl["validation_token"].to_pylist()

    total_users = len(user_ids)
    total_train_interactions = sum(len(t) for t in train_lists)

    # Build train-only active catalog pool for uniform negative sampling.
    active_train_set: set[int] = set()
    eligible_eval_indices: list[int] = []
    eligible_train_indices: list[int] = []
    for idx, (tr, val_tok) in enumerate(zip(train_lists, val_tokens)):
        active_train_set.update(tr)
        if len(tr) >= 5 and int(val_tok) in item_meta:
            eligible_eval_indices.append(idx)
        if len(tr) >= 6 and int(tr[-1]) in item_meta:
            eligible_train_indices.append(idx)

    catalog_pool = sorted(t for t in active_train_set if t in item_meta)
    rng = random.Random(SEED)

    # Sample 200 evaluation users first, then 2,000 strictly disjoint training users.
    eval_indices = rng.sample(eligible_eval_indices, NUM_EVAL)
    eval_index_set = set(eval_indices)
    remaining_train_indices = [i for i in eligible_train_indices if i not in eval_index_set]
    train_indices = rng.sample(remaining_train_indices, NUM_TRAIN)

    eval_rows: list[dict[str, Any]] = []
    for i, idx in enumerate(eval_indices, start=1):
        tr = [int(x) for x in train_lists[idx]]
        val_tok = int(val_tokens[idx])
        eval_rows.append(
            build_example(
                example_id=f"eval_{i:04d}",
                user_id=int(user_ids[idx]),
                history_tokens=tr[-MAX_HISTORY:],
                target_token=val_tok,
                exclude_tokens=set(tr),
                catalog_pool=catalog_pool,
                item_meta=item_meta,
                rng=rng,
            )
        )

    train_rows: list[dict[str, Any]] = []
    for i, idx in enumerate(train_indices, start=1):
        tr = [int(x) for x in train_lists[idx]]
        target_tok = tr[-1]
        hist_toks = tr[:-1][-MAX_HISTORY:]
        # validation_token is intentionally NOT used anywhere in training examples.
        train_rows.append(
            build_example(
                example_id=f"train_{i:04d}",
                user_id=int(user_ids[idx]),
                history_tokens=hist_toks,
                target_token=target_tok,
                exclude_tokens=set(tr),
                catalog_pool=catalog_pool,
                item_meta=item_meta,
                rng=rng,
            )
        )

    with TRAIN_OUT.open("w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row) + "\n")
    with EVAL_OUT.open("w", encoding="utf-8") as fh:
        for row in eval_rows:
            fh.write(json.dumps(row) + "\n")

    manifest = {
        "source": "Project 1 processed MovieLens 25M sequences (Protocol A leave-last-2-out)",
        "processed_dir": "~/data/movielens/processed",
        "raw_movielens_dir": "~/data/movielens/ml-25m",
        "total_users": total_users,
        "total_catalog_items": len(item_meta),
        "train_active_catalog_items": len(catalog_pool),
        "total_train_interactions": total_train_interactions,
        "test_token_column_loaded": False,
        "seed": SEED,
        "max_history_items": MAX_HISTORY,
        "num_candidates": NUM_CANDIDATES,
        "negative_sampling": "uniform without replacement over train-active catalog excluding user history and target",
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "disjoint_users_verified": len({r["user_id"] for r in train_rows} & {r["user_id"] for r in eval_rows}) == 0,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
