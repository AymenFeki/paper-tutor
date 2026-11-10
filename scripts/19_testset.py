"""Build and run the held-out retrieval test set in eval/testset/ (see docs/labelling-protocol.md).

    uv run python scripts/19_testset.py sample     # draw the known-item papers (needs the database)
    uv run python scripts/19_testset.py run        # retrieve for every query, reranker off and on

sample writes data/testset/sample.json (not in git): 16 papers per area in random order, for
writing the known-item questions. run writes eval/testset/runs/rerank-{off,on}.json (the top 5
of each query) and eval/testset/papers.json (title, year, venue and abstract of every paper to
label). Nothing here calls an LLM.
"""

import json
import random
import sys
from pathlib import Path

import yaml

from paper_tutor.corpus import load_config
from paper_tutor.db import connect
from paper_tutor.embed import active_model, load_model
from paper_tutor.rag import build_retriever

SEED = 20261110
PER_AREA = 16  # drawn per area; the first 12 usable ones get a question
K = 5
TESTSET = Path("eval/testset")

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


if __name__ == "__main__":
    commands = {"sample": sample, "run": run}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"Usage: 19_testset.py {' | '.join(commands)}")
    commands[sys.argv[1]]()
