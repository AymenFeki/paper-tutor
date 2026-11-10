"""Retrieval and answer metrics shared by the evaluation scripts."""

import math
import re

import yaml

HITS_AT = (1, 5, 10)

# The groundedness judge of scripts/17_langsmith_eval.py and scripts/21_answers.py
GROUNDEDNESS_SYSTEM = """You check whether a study tutor's answer is grounded in its sources.
You get the question, the numbered sources (title and abstract of research papers) and the answer,
which cites sources as [1], [2] and so on.

Is every claim in the answer supported by the sources it cites?
- A claim is supported only if a cited source's title or abstract states it or it follows directly from it.
- A claim that is true but comes from outside knowledge, not from the cited sources, is NOT supported.
- A claim without a citation is NOT supported, unless it only restates the question or says that
  the sources do not cover something.
- Citing a source number that does not exist is NOT supported.

Reply in exactly this format, nothing else:
reasoning: <one to three sentences; if something is unsupported, name the first unsupported claim>
is_grounded: <true only if every claim is supported, otherwise false>"""

GROUNDEDNESS_HUMAN = """Question: {question}

Sources:
{context}

Answer:
{answer}"""


def first_relevant_rank(retrieved_ids, relevant):
    """1-based rank of the first relevant paper in the result list, or None."""
    for rank, paper_id in enumerate(retrieved_ids, start=1):
        if paper_id in relevant:
            return rank
    return None


def metrics(ranks):
    """hit@k and MRR for a list of ranks (None = no relevant paper in the result list)."""
    n = len(ranks)
    result = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in HITS_AT}
    result["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    result["n"] = n
    return result


def pooled_relevant(question, judgments):
    """Relevant paper ids for one item of eval/questions.yaml, with the pooled judgments (a list).

    The papers judged relevant for its question, plus the paper the question was written for
    unless a judgment says it is not relevant (the same rule as scripts/08_pooled_evaluate.py).
    """
    judged = {j["paper_id"]: j["relevant"] for j in judgments if j["question"] == question["question"]}
    relevant = {paper_id for paper_id, is_relevant in judged.items() if is_relevant}
    return relevant | {paper_id for paper_id in question["relevant"] if judged.get(paper_id, True)}


def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def threshold_effect(questions, out_of_scope, min_score):
    """What a minimum score would do, computed from results saved with the threshold off.

    questions: in-scope results from 07_evaluate.py (with "rank" and scored "retrieved" papers).
    out_of_scope: out-of-scope results (with "top_score").
    Returns how many in-scope questions would get no papers, how many top-5 hits would survive,
    and how many out-of-scope questions would get no papers (the goal).
    """
    in_scope_refused = sum(q["retrieved"][0]["score"] < min_score for q in questions)
    hits5_kept = sum(
        q["rank"] is not None and q["rank"] <= 5 and q["retrieved"][q["rank"] - 1]["score"] >= min_score
        for q in questions
    )
    out_of_scope_refused = sum(q["top_score"] < min_score for q in out_of_scope)
    return {
        "in_scope_refused": in_scope_refused,
        "hits5_kept": hits5_kept,
        "out_of_scope_refused": out_of_scope_refused,
    }


def split_sentences(text):
    """Split an answer into sentences, keeping a trailing citation like "... model. [2]" with its sentence.

    Rough on purpose: a new sentence starts after ".", "!", "?" or "]" followed by a space and a
    capital letter, and every line is split separately. Bullet markers are removed.
    """
    sentences = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        sentences.extend(s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", line) if s)
    return sentences


def citations(sentence):
    """Source numbers cited in a sentence: "[1]", "[2][4]" and "[1, 3]" all count. In order, no repeats."""
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", sentence):
        for number in group.split(","):
            if int(number) not in numbers:
                numbers.append(int(number))
    return numbers


def strip_citations(sentence):
    """The sentence without its citation brackets, for the judge."""
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", sentence).strip()


def unjudged_pairs(results, judgments, depth=5):
    """(question, paper) pairs from the top `depth` of the results that nobody has judged yet.

    results: result dictionaries saved by 07_evaluate.py; judgments: the list in eval/judgments.yaml.
    The paper a question was written for is skipped (it is relevant by construction). Each pair
    appears once; pairs are grouped by question and sorted by paper id inside a question, so
    their order does not reveal which retrieval variant found them or at which rank.
    """
    judged = {(j["question"], j["paper_id"]) for j in judgments}
    pairs = {}
    for result in results:
        for q in result["questions"]:
            for paper in q["retrieved"][:depth]:
                key = (q["question"], paper["id"])
                if key not in judged and paper["id"] not in q["relevant"]:
                    pairs[key] = {"question": q["question"], "paper_id": paper["id"], "title": paper["title"]}
    question_order = {}
    for question, _ in pairs:
        question_order.setdefault(question, len(question_order))
    return sorted(pairs.values(), key=lambda p: (question_order[p["question"]], p["paper_id"]))


def judgment_yaml(question, paper_id, relevant):
    """One human judgment as YAML text, ready to append to eval/judgments.yaml."""
    entry = {"question": question, "paper_id": paper_id, "relevant": relevant, "judge": "human"}
    return yaml.safe_dump([entry], sort_keys=False, allow_unicode=True, width=1000)


def label_items(queries, runs, depth=5):
    """(query id, paper id) pairs of the test set that need a relevance label, in a fixed order.

    queries: the list in eval/testset/queries.yaml; runs: the run dictionaries of both arms
    (eval/testset/runs/). For every query: the top `depth` papers of every run, pooled, plus the
    paper a known-item question was written for. Sorted by paper id inside a query, so the order
    does not reveal which arm found a paper or at which rank.
    """
    pools = {q["id"]: {q["seed_paper"]} if q.get("seed_paper") else set() for q in queries}
    for run in runs:
        for result in run["queries"]:
            pools[result["id"]].update(paper["id"] for paper in result["retrieved"][:depth])
    return [(query_id, paper_id) for query_id, pool in pools.items() for paper_id in sorted(pool)]


def parse_verdict(text):
    """{"is_grounded": bool, "reasoning": str} from the judge's reply.

    Parsed from plain text: with structured output (tool calling or JSON schema) the Groq model
    often misnames or drops the boolean field. Raises ValueError if the reply has no verdict.
    """
    verdict = re.search(r"is_grounded\W*(true|false)", text, re.IGNORECASE)
    if not verdict:
        raise ValueError(f"no is_grounded verdict in the judge's reply: {text[:200]!r}")
    before = text[:verdict.start()]
    reasoning = re.search(r"reasoning\W*(.*)", before, re.IGNORECASE | re.DOTALL)
    reasoning = reasoning.group(1) if reasoning else before
    return {"is_grounded": verdict.group(1).lower() == "true", "reasoning": reasoning.strip().rstrip("*").strip()}
