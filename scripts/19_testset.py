"""Build and run the held-out retrieval test set in eval/testset/ (see docs/labelling-protocol.md).

    uv run python scripts/19_testset.py sample     # draw the known-item papers (needs the database)
    uv run python scripts/19_testset.py run        # retrieve for every query, reranker off and on
    uv run python scripts/19_testset.py batches    # blind batches of (question, paper) items to label
    uv run python scripts/19_testset.py collect    # labelled batches -> eval/testset/relevance_labels.csv

sample writes data/testset/sample.json (not in git): 16 papers per area in random order, for
writing the known-item questions. run writes eval/testset/runs/rerank-{off,on}.json (the top 5
of each query) and eval/testset/papers.json (title, year, venue and abstract of every paper to
label). batches and collect prepare and gather the work of the LLM labellers (Claude subagents,
started by hand, one per batch file in data/testset/batches/); nothing here calls an LLM.
"""

import csv
import json
import random
import sys
from pathlib import Path

import yaml

from paper_tutor.corpus import load_config
from paper_tutor.db import connect
from paper_tutor.embed import active_model, load_model
from paper_tutor.evaluation import label_items
from paper_tutor.rag import build_retriever

SEED = 20261110
PER_AREA = 16  # drawn per area; the first 12 usable ones get a question
K = 5
BATCH_SIZE = 45
TESTSET = Path("eval/testset")
WORK = Path("data/testset")  # not in git: the sample, the blind batches and their key

PAPERS_BY_AREA = """
    SELECT p.id, p.title, p.year, p.venue, p.abstract, t.area
    FROM papers p JOIN topics t ON t.id = p.topic_id
    ORDER BY p.id
"""
PAPERS_BY_ID = "SELECT id, title, year, venue, abstract FROM papers WHERE id = ANY(%s) ORDER BY id"


def sample():
    """16 random papers per area (fixed seed), without the papers of the development set."""
    dev_papers = {pid for q in yaml.safe_load(Path("eval/questions.yaml").read_text()) for pid in q["relevant"]}
    with connect() as conn, conn.cursor() as cur:
        cur.execute(PAPERS_BY_AREA)
        rows = [dict(zip(("id", "title", "year", "venue", "abstract", "area"), row)) for row in cur.fetchall()]
    rng = random.Random(SEED)
    drawn = []
    for area in sorted({row["area"] for row in rows}):  # sorted: the draw must not depend on row order
        candidates = [row for row in rows if row["area"] == area and row["id"] not in dev_papers]
        drawn += rng.sample(candidates, PER_AREA)
    out = Path("data/testset/sample.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(drawn, indent=1, ensure_ascii=False))
    print(f"{len(drawn)} papers from {len(rows)} written to {out}")


def run():
    """Top 5 of every query with the reranker off and on; everything else as in the config."""
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    config = load_config()
    embed_model = load_model(active_model(config)[1])
    to_label = {q["seed_paper"] for q in queries if q.get("seed_paper")}
    (TESTSET / "runs").mkdir(exist_ok=True)
    for arm, rerank in (("off", False), ("on", True)):
        retrieve = build_retriever({**config, "retrieval": {**config["retrieval"], "rerank": rerank}}, embed_model)
        results = []
        for i, q in enumerate(queries, start=1):
            papers = retrieve(q["query"], k=K)
            results.append({"id": q["id"], "retrieved": [
                {"id": p["id"], "similarity": round(p["similarity"], 4),
                 **({"rerank_score": round(p["rerank_score"], 4)} if "rerank_score" in p else {})}
                for p in papers
            ]})
            to_label.update(p["id"] for p in papers)
            print(f"rerank {arm} [{i}/{len(queries)}] {len(papers)} papers: {q['query'][:60]}")
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM papers")
            corpus_size = cur.fetchone()[0]
        (TESTSET / "runs" / f"rerank-{arm}.json").write_text(json.dumps(
            {"rerank": rerank, "k": K, "retrieval": {**config["retrieval"], "rerank": rerank},
             "embedding": active_model(config)[0], "corpus_papers": corpus_size, "queries": results},
            indent=1) + "\n")

    with connect() as conn, conn.cursor() as cur:
        cur.execute(PAPERS_BY_ID, (sorted(to_label),))
        papers = {pid: {"title": title, "year": year, "venue": venue, "abstract": abstract}
                  for pid, title, year, venue, abstract in cur.fetchall()}
    (TESTSET / "papers.json").write_text(json.dumps(papers, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(papers)} papers to label written to {TESTSET / 'papers.json'}")


def load_items():
    """Every (query, paper) pair that needs a relevance label."""
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    runs = [json.loads((TESTSET / "runs" / f"rerank-{arm}.json").read_text()) for arm in ("off", "on")]
    return queries, label_items(queries, runs)


def batches():
    """Shuffle the items and deal them into batch files that show one question and one paper per item.

    An item carries only a random id, the question and the paper: not the arm, rank or score, and
    not whether the question was written for this paper. Dealing the items in turn, query after
    query, puts the papers of one query into different batches.
    """
    queries, items = load_items()
    question = {q["id"]: q["query"] for q in queries}
    papers = json.loads((TESTSET / "papers.json").read_text())
    rng = random.Random(SEED)
    item_ids = rng.sample(range(10**6), len(items))  # random ids, so an id says nothing about the query
    n_batches = -(-len(items) // BATCH_SIZE)
    dealt = [[] for _ in range(n_batches)]
    key = {}
    for i, ((query_id, paper_id), number) in enumerate(zip(items, item_ids)):
        item_id = f"item-{number:06d}"
        key[item_id] = {"query_id": query_id, "paper_id": paper_id}
        dealt[i % n_batches].append({"item_id": item_id, "question": question[query_id], **papers[paper_id]})
    (WORK / "batches").mkdir(parents=True, exist_ok=True)
    for number, batch in enumerate(dealt, start=1):
        rng.shuffle(batch)
        (WORK / "batches" / f"batch_{number:02d}.json").write_text(json.dumps(batch, indent=1, ensure_ascii=False))
    (WORK / "label_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} items in {n_batches} batches in {WORK / 'batches'}; key in {WORK / 'label_key.json'}")


def collect():
    """Check that every item has exactly one label and write eval/testset/relevance_labels.csv."""
    key = json.loads((WORK / "label_key.json").read_text())
    rows = {}
    for path in sorted((WORK / "labels").glob("batch_*.json")):
        for label in json.loads(path.read_text()):
            item = key[label["item_id"]]
            if label["item_id"] in rows or not isinstance(label["relevant"], bool):
                raise SystemExit(f"{path}: duplicate or invalid label for {label['item_id']}")
            rows[label["item_id"]] = {**item, "relevant": int(label["relevant"]), "labeller": "claude-subagent",
                                      "reason": " ".join(label["reason"].split())}
    missing = sorted(set(key) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} of {len(key)} items have no label yet, e.g. {missing[:3]}")
    with open(TESTSET / "relevance_labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "paper_id", "relevant", "labeller", "reason"])
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda row: (row["query_id"], row["paper_id"])))
    print(f"{len(rows)} labels ({sum(row['relevant'] for row in rows.values())} relevant) "
          f"written to {TESTSET / 'relevance_labels.csv'}")


if __name__ == "__main__":
    commands = {"sample": sample, "run": run, "batches": batches, "collect": collect}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"Usage: 19_testset.py {' | '.join(commands)}")
    commands[sys.argv[1]]()
