"""Label test-set items by hand, in the same blind form the LLM labellers saw.

    uv run python scripts/20_label.py relevance        # (question, paper) pairs: relevant or not
    uv run python scripts/20_label.py relevance 50     # stop after 50 items (default 50)
    uv run python scripts/20_label.py answers          # tutor answers: grounded in their sources or not

Shows items in a fixed random order (seed below) that have no human label yet: one question
and one paper, without the arm, rank or score and without the existing LLM label. Each
answer is appended at once to eval/testset/relevance_labels.csv (answers: answer_labels.csv)
with labeller = human, so you can stop with q and continue later. Answers are shown with their
sources, without the verdicts of the two LLM judges. `make eval-report` then adds the human-vs-Claude
agreement. See docs/labelling-protocol.md for the definition of relevant.
"""

import csv
import json
import random
import sys
import textwrap
from pathlib import Path

import yaml

from paper_tutor.evaluation import label_items

SEED = 20261110
TESTSET = Path("eval/testset")
LABELS = TESTSET / "relevance_labels.csv"
FIELDS = ["query_id", "paper_id", "relevant", "labeller", "reason"]


def unlabelled_items():
    """All (query id, paper id) items in a fixed random order, without those a human has labelled."""
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    runs = [json.loads((TESTSET / "runs" / f"rerank-{arm}.json").read_text()) for arm in ("off", "on")]
    items = label_items(queries, runs)
    random.Random(SEED).shuffle(items)  # the same order on every start, so a session can be resumed
    with open(LABELS, newline="") as f:
        done = {(row["query_id"], row["paper_id"]) for row in csv.DictReader(f) if row["labeller"] == "human"}
    return queries, [item for item in items if item not in done]


def label_relevance(limit):
    queries, items = unlabelled_items()
    question = {q["id"]: q["query"] for q in queries}
    papers = json.loads((TESTSET / "papers.json").read_text())
    print("Relevant = a student asking this question would find the paper genuinely useful for answering it.\n"
          "Same topic or keywords is not enough. If in doubt: not relevant.\n"
          "y = relevant, n = not relevant, s = skip, q = quit")
    labelled = 0
    for query_id, paper_id in items:
        if labelled >= limit:
            break
        paper = papers[paper_id]
        print(f"\n{'=' * 100}\n[{labelled + 1}/{limit}]  QUESTION: {question[query_id]}\n")
        print(f"PAPER: {paper['title']} ({paper['year']}, {paper['venue'] or 'unknown venue'})\n")
        print(textwrap.fill(paper["abstract"] or "(no abstract)", width=100))
        answer = ""
        while answer not in ("y", "n", "s", "q"):
            answer = input("\nrelevant? [y/n/s/q] ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        note = input("note (optional, Enter to skip): ").strip()
        with open(LABELS, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(
                {"query_id": query_id, "paper_id": paper_id, "relevant": int(answer == "y"),
                 "labeller": "human", "reason": note})
        labelled += 1
    print(f"\n{labelled} labels added to {LABELS}. Run `make eval-report` to update the agreement.")


def label_answers(limit):
    path = TESTSET / "answer_labels.csv"
    question = {q["id"]: q["query"] for q in yaml.safe_load((TESTSET / "queries.yaml").read_text())}
    answers = [a for a in json.loads((TESTSET / "answers.json").read_text())["answers"] if a["paper_ids"]]
    random.Random(SEED).shuffle(answers)
    with open(path, newline="") as f:
        done = {row["query_id"] for row in csv.DictReader(f) if row["labeller"] == "human"}
    print("Grounded = every claim in the answer is supported by the source it cites (title or abstract).\n"
          "Not grounded: a claim from outside knowledge, a claim without citation, a citation that does not\n"
          "say it. y = grounded, n = not grounded, s = skip, q = quit")
    labelled = 0
    for answer in (a for a in answers if a["id"] not in done):
        if labelled >= limit:
            break
        print(f"\n{'=' * 100}\n[{labelled + 1}/{limit}]  QUESTION: {question[answer['id']]}\n\nSOURCES:\n")
        print("\n\n".join(textwrap.fill(block, width=100) for block in answer["context"].split("\n\n")))
        print(f"\nANSWER:\n\n{textwrap.fill(answer['answer'], width=100)}")
        reply = ""
        while reply not in ("y", "n", "s", "q"):
            reply = input("\ngrounded? [y/n/s/q] ").strip().lower()
        if reply == "q":
            break
        if reply == "s":
            continue
        note = input("note (optional; the first unsupported claim, Enter to skip): ").strip()
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=["query_id", "grounded", "labeller", "reason"]).writerow(
                {"query_id": answer["id"], "grounded": int(reply == "y"), "labeller": "human", "reason": note})
        labelled += 1
    print(f"\n{labelled} labels added to {path}. Run `make eval-report` to update the agreement.")


if __name__ == "__main__":
    modes = {"relevance": label_relevance, "answers": label_answers}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        raise SystemExit("Usage: 20_label.py relevance | answers [number of items]")
    modes[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 50)
