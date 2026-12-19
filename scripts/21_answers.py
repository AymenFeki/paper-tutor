"""Tutor answers for a sample of the test set, judged for groundedness by the Groq judge.

    uv run python scripts/21_answers.py run        # needs the database and GROQ_API_KEY
    uv run python scripts/21_answers.py batches    # blind batches of answers for the Claude labellers
    uv run python scripts/21_answers.py collect    # labelled batches -> eval/testset/answer_labels.csv

run asks the tutor (default settings) 96 in-scope test queries, 12 per research area (7 known-item
and 5 topic-first, drawn with the seed below), and lets the Groq model judge each answer: is
every claim supported by the cited papers? The judge and its prompt are those of
scripts/17_langsmith_eval.py. Results go to eval/testset/answers.json after every query, so
an interrupted run continues where it stopped and never asks the same query twice.

Groq calls: 2 per query (answer, judge), about 4,400 tokens together. The free tier allows
8,000 tokens per minute and 1,000 requests per day, so the script waits PAUSE seconds between
queries: about an hour for all 96.

batches and collect prepare and gather a second, independent judgment of the same answers by
Claude subagents (started by hand, one per file in data/testset/answer_batches/, instructions in
eval/testset/answer_labeller_prompt.md). Their items show the question, the sources and the
answer under a random id, not the Groq verdict.
"""

import csv
import json
import random
import sys
import time
import uuid
from pathlib import Path

import yaml
from groq import RateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from paper_tutor.corpus import load_config
from paper_tutor.evaluation import GROUNDEDNESS_HUMAN, GROUNDEDNESS_SYSTEM, parse_verdict
from paper_tutor.llm import build_llm
from paper_tutor.rag import build_retriever, format_context
from paper_tutor.tutor import build_tutor

SEED = 20261110
PER_AREA = {"known_item": 7, "topic_first": 5}
PAUSE = 35  # seconds between queries: two calls of about 2,200 tokens each stay under 8,000 per minute
JUDGE_MAX_TOKENS = 400  # room for three sentences and the verdict; without a cap Groq may reserve more
# output than its limit allows (200 was too little: a long reasoning got cut off before the verdict)
RETRY = {"retry_if_exception_type": (RateLimitError,), "stop_after_attempt": 6,
         "exponential_jitter_params": {"initial": 10, "max": 60}}
TESTSET = Path("eval/testset")
OUT = TESTSET / "answers.json"
WORK = Path("data/testset")  # not in git
BATCH_SIZE = 8


def sample_queries():
    """12 in-scope queries per area, the same on every run."""
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    rng = random.Random(SEED)
    sample = []
    for area in sorted({q["area"] for q in queries if q["area"]}):
        for stratum, n in PER_AREA.items():
            sample += rng.sample([q for q in queries if q["area"] == area and q["stratum"] == stratum], n)
    return sample


def run():
    config = load_config()
    tutor = build_tutor(config, build_retriever(config))
    prompt = ChatPromptTemplate.from_messages([("system", GROUNDEDNESS_SYSTEM), ("human", GROUNDEDNESS_HUMAN)])
    judge = (prompt | build_llm(config["llm"], max_tokens=JUDGE_MAX_TOKENS) | StrOutputParser()).with_retry(**RETRY)
    # a new thread for every attempt, so a retried question doesn't see its first attempt
    ask = RunnableLambda(lambda question: tutor.invoke(
        {"messages": [("user", question)]}, {"configurable": {"thread_id": str(uuid.uuid4())}},
    )).with_retry(**RETRY)

    results = json.loads(OUT.read_text()) if OUT.exists() else {
        "answer_model": config["llm"]["groq_model"], "judge_model": config["llm"]["groq_model"],
        "prompt": config["llm"]["prompt"], "seed": SEED, "answers": []}
    done = {answer["id"] for answer in results["answers"]}
    todo = [q for q in sample_queries() if q["id"] not in done]
    for i, q in enumerate(todo, start=1):
        result = ask.invoke(q["query"])
        answer = {"id": q["id"], "answer": result["messages"][-1].content,
                  "paper_ids": [p["id"] for p in result["papers"]], "context": format_context(result["papers"])}
        if result["papers"]:  # no papers = the tutor refused; nothing to judge
            reply = judge.invoke({"question": q["query"], "context": answer["context"], "answer": answer["answer"]})
            try:
                verdict = parse_verdict(reply)
                answer["groq_grounded"], answer["groq_reasoning"] = verdict["is_grounded"], verdict["reasoning"]
            except ValueError:  # a reply without a verdict: keep the answer, count it as not judged
                answer["groq_grounded"], answer["groq_reasoning"] = None, reply
        results["answers"].append(answer)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
        print(f"[{len(done) + i}/{len(done) + len(todo)}] grounded={answer.get('groq_grounded')}: {q['query'][:70]}",
              flush=True)
        if i < len(todo):
            time.sleep(PAUSE)
    grounded = sum(bool(answer.get("groq_grounded")) for answer in results["answers"])
    print(f"{len(results['answers'])} answers in {OUT}; the Groq judge calls {grounded} grounded")


def batches():
    """Deal the judged answers, shuffled, into batch files that hide the query id and the Groq verdict."""
    question = {q["id"]: q["query"] for q in yaml.safe_load((TESTSET / "queries.yaml").read_text())}
    answers = [a for a in json.loads(OUT.read_text())["answers"] if a["paper_ids"]]
    rng = random.Random(SEED)
    rng.shuffle(answers)
    numbers = rng.sample(range(10**6), len(answers))
    key = {}
    (WORK / "answer_batches").mkdir(parents=True, exist_ok=True)
    for start in range(0, len(answers), BATCH_SIZE):
        batch = []
        for answer, number in zip(answers[start:start + BATCH_SIZE], numbers[start:start + BATCH_SIZE]):
            key[f"answer-{number:06d}"] = answer["id"]
            batch.append({"item_id": f"answer-{number:06d}", "question": question[answer["id"]],
                          "sources": answer["context"], "answer": answer["answer"]})
        path = WORK / "answer_batches" / f"batch_{start // BATCH_SIZE + 1:02d}.json"
        path.write_text(json.dumps(batch, indent=1, ensure_ascii=False))
    (WORK / "answer_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(answers)} answers in {-(-len(answers) // BATCH_SIZE)} batches in {WORK / 'answer_batches'}")


def collect():
    """Check that every answer has exactly one label and write eval/testset/answer_labels.csv."""
    key = json.loads((WORK / "answer_key.json").read_text())
    rows = {}
    for path in sorted((WORK / "answer_labels").glob("batch_*.json")):
        for label in json.loads(path.read_text()):
            if label["item_id"] in rows or not isinstance(label["grounded"], bool):
                raise SystemExit(f"{path}: duplicate or invalid label for {label['item_id']}")
            rows[label["item_id"]] = {"query_id": key[label["item_id"]], "grounded": int(label["grounded"]),
                                      "labeller": "claude-subagent", "reason": " ".join(label["reason"].split())}
    missing = sorted(set(key) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} of {len(key)} answers have no label yet, e.g. {missing[:3]}")
    with open(TESTSET / "answer_labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "grounded", "labeller", "reason"])
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda row: row["query_id"]))
    print(f"{len(rows)} labels ({sum(row['grounded'] for row in rows.values())} grounded) "
          f"written to {TESTSET / 'answer_labels.csv'}")


if __name__ == "__main__":
    commands = {"run": run, "batches": batches, "collect": collect}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"Usage: 21_answers.py {' | '.join(commands)}")
    commands[sys.argv[1]]()
