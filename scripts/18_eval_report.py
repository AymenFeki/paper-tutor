"""The statistical evaluation report: every number with its uncertainty, from saved results.

Reads only files in eval/ (no database, no model, no network) and writes
eval/report/report.md and eval/report/numbers.json. The statistics are in
src/paper_tutor/stats.py; this script only assembles them.

    uv run python scripts/18_eval_report.py      (or: make eval-report)

Randomness: the bootstrap intervals use SEED and N_RESAMPLES below; nothing else is random,
so the same input files always give the same report.

Development set: the 34 questions of eval/questions.yaml with the pooled judgments, reranker
off vs on (eval/results/bge-small+threshold.json vs bge-small+rerank+threshold.json, which
differ only in the reranker). The reranker was switched on because of these questions, so
its gain here is likely overstated; this section describes, it does not confirm.
"""

import json
from pathlib import Path

import yaml
from scipy.stats import wilcoxon

from paper_tutor.evaluation import first_relevant_rank, pooled_relevant, wilson_interval
from paper_tutor.stats import bootstrap_mean_ci, mcnemar_exact, mcnemar_power

SEED = 20261110
N_RESAMPLES = 10_000
K = 5  # the tutor answers from the top 5 papers, so everything is scored on the top 5
OUT_DIR = Path("eval/report")


def dev_set_rows():
    """One row per development question: area, rank of the first relevant top-K paper per arm, unjudged papers."""
    questions = {q["question"]: q for q in yaml.safe_load(Path("eval/questions.yaml").read_text())}
    judgments = yaml.safe_load(Path("eval/judgments.yaml").read_text())
    judged = {(j["question"], j["paper_id"]) for j in judgments}
    arms = {"off": "bge-small+threshold", "on": "bge-small+rerank+threshold"}
    rows = {text: {"query": text, "area": q["area"]} for text, q in questions.items()}
    for arm, stem in arms.items():
        for result in json.loads(Path(f"eval/results/{stem}.json").read_text())["questions"]:
            question = questions[result["question"]]
            top = [paper["id"] for paper in result["retrieved"][:K]]
            row = rows[result["question"]]
            row[f"rank_{arm}"] = first_relevant_rank(top, pooled_relevant(question, judgments))
            row[f"unjudged_{arm}"] = sum(
                (result["question"], pid) not in judged and pid not in question["relevant"] for pid in top
            )
    return list(rows.values())


def retrieval_numbers(rows, stratify):
    """All retrieval statistics for one query set: each arm on its own, then the paired comparison.

    stratify: resample the queries inside their research area for the bootstrap. Right for a set
    built with a fixed number of queries per area, as long as the areas are not tiny: with only
    4 queries per area the resamples vary too little and the intervals come out too narrow.
    """
    n = len(rows)
    areas = [row["area"] for row in rows] if stratify else None
    numbers = {"n": n, "k": K, "arms": {}}
    hits, rr = {}, {}
    for arm in ("off", "on"):
        ranks = [row[f"rank_{arm}"] for row in rows]
        hits[arm] = [rank is not None for rank in ranks]
        rr[arm] = [1 / rank if rank else 0.0 for rank in ranks]
        numbers["arms"][arm] = {
            "hits": sum(hits[arm]),
            "hit_rate": sum(hits[arm]) / n,
            "hit_rate_wilson_95": wilson_interval(sum(hits[arm]), n),
            "mrr": sum(rr[arm]) / n,
            "mrr_bootstrap_95": bootstrap_mean_ci(rr[arm], areas, N_RESAMPLES, seed=SEED),
            "unjudged_top_k": sum(row.get(f"unjudged_{arm}", 0) for row in rows),
        }

    # paired: differences per query, reranker on minus off
    hit_diff = [int(on) - int(off) for on, off in zip(hits["on"], hits["off"])]
    rr_diff = [on - off for on, off in zip(rr["on"], rr["off"])]
    mcnemar = mcnemar_exact(hits["on"], hits["off"])  # only_a = fixed by the reranker, only_b = broken
    fixed, broken = mcnemar["only_a"], mcnemar["only_b"]
    numbers["paired"] = {
        "fixed_by_reranker": fixed,
        "broken_by_reranker": broken,
        "mcnemar_exact_p": mcnemar["p_value"],
        "hit_rate_diff": sum(hit_diff) / n,
        "hit_rate_diff_bootstrap_95": bootstrap_mean_ci(hit_diff, areas, N_RESAMPLES, seed=SEED),
        "mrr_diff": sum(rr_diff) / n,
        "mrr_diff_bootstrap_95": bootstrap_mean_ci(rr_diff, areas, N_RESAMPLES, seed=SEED),
        "rr_changed": sum(d != 0 for d in rr_diff),
        "rr_better": sum(d > 0 for d in rr_diff),
        "rr_worse": sum(d < 0 for d in rr_diff),
        # zero differences are dropped (scipy's default); with this many ties the p-value is approximate
        "wilcoxon_p": float(wilcoxon(rr_diff).pvalue) if any(rr_diff) else 1.0,
        # power if the true shares of fixed and broken queries were exactly the observed ones
        "power_at_observed_effect": mcnemar_power(n, fixed / n, broken / n),
    }
    return numbers


def interval(pair, digits=2):
    return f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def retrieval_markdown(numbers):
    n, k, paired = numbers["n"], numbers["k"], numbers["paired"]
    lines = [
        f"| Reranker | hit@{k} | 95% Wilson CI | MRR@{k} | 95% bootstrap CI | unjudged top-{k} papers |",
        "|---|---|---|---|---|---|",
    ]
    for arm, arm_numbers in numbers["arms"].items():
        lines.append(
            f"| {arm} | {arm_numbers['hits']}/{n} ({arm_numbers['hit_rate']:.2f}) "
            f"| {interval(arm_numbers['hit_rate_wilson_95'])} | {arm_numbers['mrr']:.3f} "
            f"| {interval(arm_numbers['mrr_bootstrap_95'])} | {arm_numbers['unjudged_top_k']} |"
        )
    paired_rows = [
        ("Queries only the reranker gets right / only vector search gets right",
         f"{paired['fixed_by_reranker']} / {paired['broken_by_reranker']}"),
        (f"Exact McNemar test on hit@{k}", f"p = {paired['mcnemar_exact_p']:.3f}"),
        (f"Difference in hit@{k}",
         f"{paired['hit_rate_diff']:+.3f}, 95% bootstrap CI {interval(paired['hit_rate_diff_bootstrap_95'], 3)}"),
        (f"Difference in MRR@{k}",
         f"{paired['mrr_diff']:+.3f}, 95% bootstrap CI {interval(paired['mrr_diff_bootstrap_95'], 3)}"),
        ("Queries whose reciprocal rank changed",
         f"{paired['rr_changed']} of {n} ({paired['rr_better']} better, {paired['rr_worse']} worse)"),
        ("Wilcoxon signed-rank test on reciprocal rank (check)", f"p = {paired['wilcoxon_p']:.3f}"),
        ("Power of the McNemar test at this n, if the observed effect were the true one",
         f"{paired['power_at_observed_effect']:.2f}"),
    ]
    lines += ["", "Paired comparison on the same queries (reranker on minus off):", "",
              "| Quantity | Value |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, value in paired_rows]
    return "\n".join(lines)


if __name__ == "__main__":
    dev = retrieval_numbers(dev_set_rows(), stratify=False)  # 4 to 6 questions per area: too few
    report = "\n".join([
        "# Evaluation report",
        "",
        "Generated by `scripts/18_eval_report.py` (`make eval-report`); do not edit by hand.",
        f"Bootstrap intervals: percentile, {N_RESAMPLES:,} resamples of the queries, seed {SEED}.",
        "",
        f"## Development set ({dev['n']} questions, pooled judgments)",
        "",
        "The reranker was switched on because of these questions, so its gain here is likely",
        "overstated, and vector search has unjudged top-5 papers that count as not relevant.",
        "The bootstrap resamples all questions together (4 to 6 per area are too few to stratify).",
        "",
        retrieval_markdown(dev),
        "",
    ])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.md").write_text(report)
    (OUT_DIR / "numbers.json").write_text(json.dumps(
        {"seed": SEED, "n_resamples": N_RESAMPLES, "dev_set": dev}, indent=2) + "\n")
    print(report)
    print(f"Saved {OUT_DIR / 'report.md'} and {OUT_DIR / 'numbers.json'}")
