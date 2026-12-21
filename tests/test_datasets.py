"""CPU-only schema and integrity tests for committed benchmark datasets."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_generation_prompts_dataset() -> None:
    rows = _load_jsonl(REPO_ROOT / "benchmarks" / "prompts_generation_v1.jsonl")
    assert len(rows) == 32
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 32
    categories = {r["category"] for r in rows}
    assert categories == {"short_factual", "medium_explanation", "long_form"}
    for r in rows:
        assert isinstance(r["prompt"], str) and len(r["prompt"].strip()) >= 15


def test_embeddings_texts_dataset() -> None:
    rows = _load_jsonl(REPO_ROOT / "benchmarks" / "texts_embeddings_v1.jsonl")
    assert len(rows) == 128
    id_map = {r["id"]: r for r in rows}
    assert len(id_map) == 128

    paired = [r for r in rows if r["pair_id"] is not None]
    assert len(paired) == 16
    pair_ids = {r["pair_id"] for r in paired}
    assert pair_ids == set(range(1, 9))
    for r in paired:
        twin = id_map[r["twin_id"]]
        assert twin["twin_id"] == r["id"]
        assert twin["pair_id"] == r["pair_id"]
        assert r["text"] != twin["text"]


def test_scoring_dataset() -> None:
    rows = _load_jsonl(REPO_ROOT / "benchmarks" / "scoring_v1.jsonl")
    assert len(rows) == 24
    qids = [r["query_id"] for r in rows]
    assert len(set(qids)) == 24
    for r in rows:
        assert isinstance(r["query"], str) and len(r["query"]) >= 10
        cands = r["candidates"]
        assert len(cands) == 10
        assert sum(1 for c in cands if c["relevant"]) == 1
        assert len({c["cand_id"] for c in cands}) == 10
        for c in cands:
            assert isinstance(c["text"], str) and len(c["text"]) >= 10


def test_extraction_dataset() -> None:
    rows = _load_jsonl(REPO_ROOT / "benchmarks" / "extraction_v1.jsonl")
    assert len(rows) == 40
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 40
    for r in rows:
        assert isinstance(r["document"], str) and len(r["document"]) >= 20
        exp = r["expected"]
        assert set(exp.keys()) == {"name", "date", "city", "amount"}
        assert isinstance(exp["amount"], (int, float))


def test_finetune_movielens_datasets() -> None:
    train_path = REPO_ROOT / "finetune" / "data" / "train_2000_seed42.jsonl"
    eval_path = REPO_ROOT / "finetune" / "data" / "eval_200_seed42.jsonl"
    if not (train_path.exists() and eval_path.exists()):
        return
    train_rows = _load_jsonl(train_path)
    eval_rows = _load_jsonl(eval_path)
    assert len(train_rows) == 2000
    assert len(eval_rows) == 200
    train_users = {r["user_id"] for r in train_rows}
    eval_users = {r["user_id"] for r in eval_rows}
    assert len(train_users) == 2000
    assert len(eval_users) == 200
    assert len(train_users & eval_users) == 0
    for r in train_rows[:50] + eval_rows:
        assert len(r["candidates"]) == 10
        letters = [c["letter"] for c in r["candidates"]]
        assert letters == [chr(ord("A") + i) for i in range(10)]
        match = [c for c in r["candidates"] if c["letter"] == r["correct_letter"]]
        assert len(match) == 1 and match[0]["title"] == r["correct_title"]
