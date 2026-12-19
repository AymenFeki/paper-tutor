"""The statistical evaluation report: every number with its uncertainty, from saved results.

Reads only files in eval/ (no database, no model, no network) and writes
eval/report/report.md, numbers.json and reranker_effect.png. The statistics are in
src/paper_tutor/stats.py; this script only assembles them.

    uv run python scripts/18_eval_report.py      (or: make eval-report)

Randomness: the bootstrap intervals use SEED and N_RESAMPLES below; nothing else is random,
so the same input files always give the same report.

Test set: the 190 held-out queries of eval/testset/ (docs/labelling-protocol.md), scored with
the claude-subagent relevance labels. Human labels, once they exist in the same file, add a
human-vs-Claude agreement section; they do not change the metrics.

Development set: the 34 questions of eval/questions.yaml with the pooled judgments, reranker
off vs on (eval/results/bge-small+threshold.json vs bge-small+rerank+threshold.json, which
differ only in the reranker). The reranker was switched on because of these questions, so
its gain here is likely overstated; this section describes, it does not confirm.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import yaml
from scipy.stats import wilcoxon

from paper_tutor.evaluation import first_relevant_rank, pooled_relevant, wilson_interval
from paper_tutor.stats import bootstrap_mean_ci, cohen_kappa, kappa_ci, mcnemar_exact, mcnemar_power

SEED = 20261110
N_RESAMPLES = 10_000
K = 5  # the tutor answers from the top 5 papers, so everything is scored on the top 5
OUT_DIR = Path("eval/report")
TESTSET = Path("eval/testset")
FIGURE = OUT_DIR / "reranker_effect.png"
METRIC_LABELLER = "claude-subagent"  # one labeller for all metrics, so every query is scored alike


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


def relevance_labels():
    """labeller -> {(query id, paper id): relevant} from eval/testset/relevance_labels.csv."""
    labels = {}
    with open(TESTSET / "relevance_labels.csv", newline="") as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["labeller"], {})[(row["query_id"], row["paper_id"])] = row["relevant"] == "1"
    return labels


def test_set_rows(labels):
    """One row per test query: stratum, area, papers returned and rank of the first relevant one per arm."""
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    rows = {q["id"]: {"id": q["id"], "query": q["query"], "area": q["area"], "stratum": q["stratum"],
                      "in_scope": not q["stratum"].startswith("out_of_scope"),
                      # a relevant paper is known to exist if any labelled paper of the query is relevant
                      "relevant_known": any(rel for (qid, _), rel in labels.items() if qid == q["id"])}
            for q in queries}
    for arm in ("off", "on"):
        run = json.loads((TESTSET / "runs" / f"rerank-{arm}.json").read_text())
        for result in run["queries"]:
            top = [paper["id"] for paper in result["retrieved"][:K]]
            relevant = {pid for pid in top if labels[(result["id"], pid)]}  # KeyError = a paper without a label
            rows[result["id"]][f"returned_{arm}"] = len(top)
            rows[result["id"]][f"rank_{arm}"] = first_relevant_rank(top, relevant)
    return list(rows.values()), run["corpus_papers"]


def known_positives(labels):
    """How many known-item papers the blind labellers marked relevant for their own question (count, n).

    A check of the labels with a known answer: the question was written for that paper.
    """
    queries = yaml.safe_load((TESTSET / "queries.yaml").read_text())
    seeds = [labels[(q["id"], q["seed_paper"])] for q in queries if q.get("seed_paper")]
    return sum(seeds), len(seeds)


def proportion(successes, n):
    return {"count": successes, "n": n, "wilson_95": wilson_interval(successes, n) if n else None}


def scope_numbers(rows):
    """Answered or refused by the default retriever (reranker on), against what the query should get."""
    numbers = {}
    in_scope = [row for row in rows if row["in_scope"]]
    numbers["in_scope_answered"] = proportion(sum(row["returned_on"] > 0 for row in in_scope), len(in_scope))
    for stratum in ("out_of_scope_far", "out_of_scope_near"):
        group = [row for row in rows if row["stratum"] == stratum]
        numbers[stratum] = {
            "refused": proportion(sum(row["returned_on"] == 0 for row in group), len(group)),
            "answered_without_relevant_paper": sum(row["returned_on"] > 0 and row["rank_on"] is None for row in group),
            "answered_with_relevant_paper": sum(row["rank_on"] is not None for row in group),
        }
    return numbers


def outcome(row):
    """The failure taxonomy: what the default retriever (reranker on) did with one query."""
    if not row["in_scope"]:
        if row["returned_on"] == 0:
            return "out of scope: refused (correct)"
        if row["rank_on"] is None:
            return "out of scope: answered from papers that are not relevant (scope error)"
        return "out of scope by design, but a relevant paper was returned (corpus covers it)"
    if row["returned_on"] == 0:
        return "in scope: refused (scope error)"
    if row["rank_on"] is not None:
        return "in scope: relevant paper in the top 5 (correct)"
    if row["relevant_known"]:
        return "in scope: miss, although a relevant paper is known to be in the corpus (ranking failure)"
    return "in scope: miss, no relevant paper known (coverage gap or retrieval failure)"


def taxonomy_numbers(rows):
    groups = {}
    for row in rows:
        groups.setdefault(outcome(row), []).append(row)
    return {name: {"count": len(group), "by_stratum": dict(Counter(row["stratum"] for row in group)),
                   "queries": [row["query"] for row in group]}
            for name, group in sorted(groups.items())}


def breakdown(rows, key):
    """hit@K per arm for each value of row[key] (descriptive: small groups, wide intervals)."""
    out = {}
    for value in sorted({row[key] for row in rows}):
        group = [row for row in rows if row[key] == value]
        out[value] = {arm: proportion(sum(row[f"rank_{arm}"] is not None for row in group), len(group))
                      for arm in ("off", "on")}
    return out


def power_numbers(n, fixed, broken, dev):
    """Power of the primary test for three assumed true effects, at several numbers of queries.

    The effects: the one observed here, the one observed on the development set, and the
    smallest gap this set detects with 80% power if the share of discordant queries stays as observed.
    """
    discordant = (fixed + broken) / n
    detectable = next((share for share in (step / 1000 for step in range(int(discordant * 500), int(discordant * 1000) + 1))
                       if mcnemar_power(n, share, discordant - share) >= 0.8), discordant)
    dev_paired = dev["paired"]
    scenarios = {
        "observed on this test set": (fixed / n, broken / n),
        "observed on the development set": (dev_paired["fixed_by_reranker"] / dev["n"],
                                            dev_paired["broken_by_reranker"] / dev["n"]),
        "smallest effect detected with 80% power here": (detectable, discordant - detectable),
    }
    return {name: {"p_fixed": a, "p_broken": b,
                   "power": {str(size): mcnemar_power(size, a, b) for size in sorted({dev["n"], n, 2 * n, 4 * n})}}
            for name, (a, b) in scenarios.items()}


def agreement_numbers(labels_a, labels_b):
    """Agreement of two labellers on the items both labelled: kappa with interval and the 2x2 counts."""
    shared = sorted(set(labels_a) & set(labels_b))
    a, b = [labels_a[item] for item in shared], [labels_b[item] for item in shared]
    numbers = {"n": len(shared), "both_yes": sum(x and y for x, y in zip(a, b)),
               "only_first_yes": sum(x and not y for x, y in zip(a, b)),
               "only_second_yes": sum(y and not x for x, y in zip(a, b)),
               "both_no": sum(not x and not y for x, y in zip(a, b))}
    numbers["raw_agreement"] = (numbers["both_yes"] + numbers["both_no"]) / len(shared)
    numbers["kappa"] = cohen_kappa(a, b)
    numbers["kappa_bootstrap_95"] = kappa_ci(a, b, N_RESAMPLES, seed=SEED)
    return numbers


def answer_numbers(rows):
    """The judged tutor answers: both LLM judges, their agreement, and answers against retrieval.

    Returns None until scripts/21_answers.py has produced the answers and the Claude labels.
    """
    if not (TESTSET / "answers.json").exists() or not (TESTSET / "answer_labels.csv").exists():
        return None
    run = json.loads((TESTSET / "answers.json").read_text())
    verdicts = {"groq-judge": {a["id"]: a["groq_grounded"] for a in run["answers"]
                              if a["paper_ids"] and a["groq_grounded"] is not None}}
    reasons = {"groq-judge": {a["id"]: a.get("groq_reasoning", "") for a in run["answers"]}}
    with open(TESTSET / "answer_labels.csv", newline="") as f:
        for row in csv.DictReader(f):
            verdicts.setdefault(row["labeller"], {})[row["query_id"]] = row["grounded"] == "1"
            reasons.setdefault(row["labeller"], {})[row["query_id"]] = row["reason"]
    groq, claude = verdicts["groq-judge"], verdicts[METRIC_LABELLER]
    by_id = {row["id"]: row for row in rows}
    numbers = {
        "answer_model": run["answer_model"], "judge_model": run["judge_model"],
        "asked": len(run["answers"]), "refused": sum(not a["paper_ids"] for a in run["answers"]),
        "grounded_groq_judge": proportion(sum(groq.values()), len(groq)),
        "grounded_claude": proportion(sum(claude.values()), len(claude)),
        "groq_vs_claude": agreement_numbers(groq, claude),
        # do the two judges call the same share of answers grounded? paired, on the answers both judged
        "leniency_mcnemar_p": mcnemar_exact([groq[q] for q in sorted(groq)],
                                            [claude[q] for q in sorted(groq)])["p_value"],
    }
    # answers against retrieval: was a relevant paper among the sources, and what do the judges say?
    table = {}
    for query_id in sorted(groq):
        retrieved = "relevant paper among the sources" if by_id[query_id]["rank_on"] else "no relevant paper among the sources"
        verdict = {2: "grounded (both judges)", 1: "judges disagree", 0: "not grounded (both judges)"}[
            int(groq[query_id]) + int(claude[query_id])]
        table.setdefault(retrieved, {}).setdefault(verdict, []).append(by_id[query_id]["query"])
    numbers["answers_by_retrieval"] = table
    numbers["disagreements"] = [
        {"query": by_id[q]["query"], "groq_judge_grounded": groq[q], "groq_judge_reason": reasons["groq-judge"][q],
         "claude_grounded": claude[q], "claude_reason": reasons[METRIC_LABELLER][q]}
        for q in sorted(groq) if groq[q] != claude[q]]
    if "human" in verdicts:
        numbers["human_vs_groq"] = agreement_numbers(verdicts["human"], groq)
        numbers["human_vs_claude"] = agreement_numbers(verdicts["human"], claude)
    return numbers


def answer_markdown(numbers):
    """The answer section of the report."""
    judged = numbers["grounded_groq_judge"]["n"]
    verdicts = ["grounded (both judges)", "judges disagree", "not grounded (both judges)"]
    lines = [
        (f"The tutor ({numbers['answer_model']}) was asked {numbers['asked']} in-scope test queries, 12 per area; it "
        f"refused {numbers['refused']} and answered {numbers['asked'] - numbers['refused']}. Each answer was judged "
        f"twice: is every claim supported by the cited sources? The Groq judge gave a usable verdict for {judged}."),
        "",
        "| Judge | Answers judged grounded | 95% Wilson CI |", "|---|---|---|",
        (f"| Groq judge ({numbers['judge_model']}, the model that wrote the answers) "
        f"| {numbers['grounded_groq_judge']['count']}/{judged} | {interval(numbers['grounded_groq_judge']['wilson_95'])} |"),
        (f"| Claude subagents (blind to the Groq verdict) | {numbers['grounded_claude']['count']}/{numbers['grounded_claude']['n']} "
        f"| {interval(numbers['grounded_claude']['wilson_95'])} |"),
        "",
        ("**Agreement between the two LLM judges** (not a calibration: neither is a reference, and they can "
        "agree and both be wrong):"),
        "",
        agreement_markdown(numbers["groq_vs_claude"], "Groq judge", "Claude", yes="grounded"),
        "",
        (f"Of the {numbers['groq_vs_claude']['only_first_yes'] + numbers['groq_vs_claude']['only_second_yes']} "
         f"answers they disagree on, the Groq judge is the more lenient one in "
         f"{numbers['groq_vs_claude']['only_first_yes']} (exact McNemar test for equal leniency: "
         f"p = {numbers['leniency_mcnemar_p']:.3f})."),
        "",
        "Answers against retrieval (which failures come from retrieval, which from the answer):",
        "",
        "| Sources (relevance labels) | " + " | ".join(verdicts) + " |", "|---|---|---|---|",
    ]
    for retrieved, cells in numbers["answers_by_retrieval"].items():
        lines.append(f"| {retrieved} | " + " | ".join(str(len(cells.get(v, []))) for v in verdicts) + " |")
    lines += ["", "Examples where the judges disagree (all of them are in `numbers.json`):", ""]
    for case in numbers["disagreements"][:3]:
        lines += [f"- “{case['query']}”",
                  (f"  - Groq judge: {'grounded' if case['groq_judge_grounded'] else 'not grounded'}. "
                  f"{case['groq_judge_reason']}"),
                  f"  - Claude: {'grounded' if case['claude_grounded'] else 'not grounded'}. {case['claude_reason']}"]
    for name, other in (("human_vs_groq", "Groq judge"), ("human_vs_claude", "Claude")):
        if name in numbers:
            lines += ["", f"**Human vs {other}:**", "", agreement_markdown(numbers[name], "human", other, yes="grounded")]
    if "human_vs_groq" not in numbers:
        lines += ["", ("No human labels yet. Label a sample with `uv run python scripts/20_label.py answers` and "
                  "run `make eval-report` again; the human-vs-judge agreement then appears here.")]
    return "\n".join(lines)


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


def count_ci(numbers):
    """ "152/160 (0.95) [0.90, 0.98]" for a proportion dictionary."""
    if not numbers["n"]:
        return "none"
    return f"{numbers['count']}/{numbers['n']} ({numbers['count'] / numbers['n']:.2f}) {interval(numbers['wilson_95'])}"


def breakdown_markdown(title, groups):
    lines = [f"| {title} | hit@{K}, reranker off | hit@{K}, reranker on |", "|---|---|---|"]
    lines += [f"| {name} | {count_ci(arms['off'])} | {count_ci(arms['on'])} |" for name, arms in groups.items()]
    return "\n".join(lines)


def scope_markdown(scope):
    lines = [("| Queries | Correct behaviour | Result, 95% Wilson CI | Answered, no relevant paper "
             "| Answered with a relevant paper |"), "|---|---|---|---|---|",
             f"| in scope | answered | {count_ci(scope['in_scope_answered'])} | | |"]
    for stratum in ("out_of_scope_far", "out_of_scope_near"):
        numbers = scope[stratum]
        lines.append(f"| {stratum} | refused | {count_ci(numbers['refused'])} "
                     f"| {numbers['answered_without_relevant_paper']} | {numbers['answered_with_relevant_paper']} |")
    return "\n".join(lines)


def taxonomy_markdown(taxonomy, examples=3):
    lines = ["| Outcome (default retriever, reranker on) | Queries | By stratum | Examples |", "|---|---|---|---|"]
    for name, group in taxonomy.items():
        strata = ", ".join(f"{stratum} {count}" for stratum, count in sorted(group["by_stratum"].items()))
        shown = "" if "(correct)" in name else "<br>".join(f"“{query}”" for query in group["queries"][:examples])
        lines.append(f"| {name} | {group['count']} | {strata} | {shown} |")
    return "\n".join(lines)


def power_markdown(power):
    sizes = list(next(iter(power.values()))["power"])
    lines = ["| Assumed true effect | fixed / broken by the reranker | "
             + " | ".join(f"n = {size}" for size in sizes) + " |", "|---|---|" + "---|" * len(sizes)]
    for name, scenario in power.items():
        lines.append(f"| {name} | {scenario['p_fixed']:.1%} / {scenario['p_broken']:.1%} | "
                     + " | ".join(f"{scenario['power'][size]:.2f}" for size in sizes) + " |")
    return "\n".join(lines)


def agreement_markdown(numbers, first, second, yes="relevant"):
    return "\n".join([
        f"| {numbers['n']} items | {second}: {yes} | {second}: not {yes} |", "|---|---|---|",
        f"| {first}: {yes} | {numbers['both_yes']} | {numbers['only_first_yes']} |",
        f"| {first}: not {yes} | {numbers['only_second_yes']} | {numbers['both_no']} |", "",
        (f"Raw agreement {numbers['raw_agreement']:.2f}; Cohen's kappa {numbers['kappa']:.2f}, "
        f"95% bootstrap CI {interval(numbers['kappa_bootstrap_95'])}."),
    ])


def effect_figure(dev, test):
    """The paired effect of the reranker with its 95% bootstrap interval, development vs test set."""
    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    sets = [(f"Development set (n = {dev['n']}, used to choose the reranker)", dev, "#eb6834"),
            (f"Held-out test set (n = {test['n']})", test, "#2a78d6")]
    metrics = [(f"hit@{K}", "hit_rate_diff"), (f"MRR@{K}", "mrr_diff")]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    ax.axvline(0, color=muted, linewidth=1)
    for m, (metric, key) in enumerate(metrics):
        for i, (_, numbers, colour) in enumerate(sets):
            y = -(m * 3 + i)
            value = numbers["paired"][key]
            low, high = numbers["paired"][f"{key}_bootstrap_95"]
            ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            ax.plot(value, y, "o", color=colour, markersize=8, markeredgecolor=surface, markeredgewidth=2)
            ax.text(high + 0.012, y, f"{value:+.3f}  [{low:+.3f}, {high:+.3f}]", va="center", color=ink, fontsize=9)
    ax.set_yticks([-0.5, -3.5], [metric for metric, _ in metrics], color=ink, fontsize=10)
    ax.set_ylim(-4.8, 0.8)
    ax.set_xlim(-0.12, 0.47)
    ax.set_xlabel("Reranker on minus off, same queries (point: difference, line: 95% bootstrap interval)",
                  color=muted, fontsize=9)
    ax.tick_params(colors=muted, length=0, labelsize=9)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [plt.Line2D([], [], color=colour, marker="o", linewidth=2, markersize=6, label=label)
               for label, _, colour in sets]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncols=2, frameon=False,
              fontsize=9, labelcolor=ink)
    ax.set_title("The reranker's gain on the development set does not carry over to held-out queries",
                 loc="left", color=ink, fontsize=11, pad=26)
    fig.tight_layout()
    fig.savefig(FIGURE, metadata={"Software": None})  # no version stamp: same input, same file
    plt.close(fig)


if __name__ == "__main__":
    numbers = {"seed": SEED, "n_resamples": N_RESAMPLES}
    report = [
        "# Evaluation report",
        "",
        "Generated by `scripts/18_eval_report.py` (`make eval-report`); do not edit by hand.",
        f"Bootstrap intervals: percentile, {N_RESAMPLES:,} resamples of the queries, seed {SEED}.",
        "",
    ]

    dev = retrieval_numbers(dev_set_rows(), stratify=False)  # 4 to 6 questions per area: too few to stratify
    labels = relevance_labels()
    rows, corpus_papers = test_set_rows(labels[METRIC_LABELLER])
    in_scope = [row for row in rows if row["in_scope"]]
    test = retrieval_numbers(in_scope, stratify=True)
    paired = test["paired"]
    test_numbers = {
        "corpus_papers": corpus_papers, "labeller": METRIC_LABELLER, "labels": len(labels[METRIC_LABELLER]),
        "labels_relevant": sum(labels[METRIC_LABELLER].values()), "retrieval": test,
        "by_stratum": breakdown(in_scope, "stratum"), "by_area": breakdown(in_scope, "area"),
        "scope": scope_numbers(rows), "taxonomy": taxonomy_numbers(rows),
        "power": power_numbers(test["n"], paired["fixed_by_reranker"], paired["broken_by_reranker"], dev),
        "known_item_papers_labelled_relevant": proportion(*known_positives(labels[METRIC_LABELLER])),
    }
    numbers["test_set"] = test_numbers
    report += [
        f"## Test set ({len(rows)} held-out queries, {test['n']} in scope)",
        "",
        "Built and labelled as described in [docs/labelling-protocol.md](../../docs/labelling-protocol.md), on a",
        (f"corpus of {corpus_papers:,} papers. **All {test_numbers['labels']:,} relevance labels "
        f"({test_numbers['labels_relevant']} relevant) are LLM-generated ({METRIC_LABELLER}) and not yet validated "
        "by a human.**"),
        "The bootstrap resamples the queries inside their research area (20 per area).",
        "",
        ("Check of the labels with a known answer: the blind labellers marked "
        f"{count_ci(test_numbers['known_item_papers_labelled_relevant'])} of the papers that known-item "
        "questions were written for as relevant, without knowing which papers those were."),
        "",
        "### Retrieval, reranker off vs on (primary analysis)",
        "",
        retrieval_markdown(test),
        "",
        f"![Effect of the reranker on the development and test set]({FIGURE.name})",
        "",
        "### Power of the primary test",
        "",
        "Probability that the exact McNemar test rejects at the 5% level, by number of in-scope queries:",
        "",
        power_markdown(test_numbers["power"]),
        "",
        "### By stratum and by area (descriptive)",
        "",
        breakdown_markdown("Stratum", test_numbers["by_stratum"]),
        "",
        breakdown_markdown("Area", test_numbers["by_area"]),
        "",
        "### Scope: answered or refused",
        "",
        scope_markdown(test_numbers["scope"]),
        "",
        "### Failure taxonomy",
        "",
        taxonomy_markdown(test_numbers["taxonomy"]),
        "",
        "Every query of every outcome is listed in `numbers.json`.",
        "",
    ]
    answers = answer_numbers(rows)
    if answers:
        test_numbers["answers"] = answers
        report += ["### Answers: groundedness, judged by two LLM judges", "", answer_markdown(answers), ""]
    if "human" in labels:
        agreement = agreement_numbers(labels["human"], labels[METRIC_LABELLER])
        test_numbers["human_vs_claude_relevance"] = agreement
        report += ["### Human vs Claude relevance labels", "",
                   agreement_markdown(agreement, "human", "Claude"), ""]
    else:
        report += ["### Human vs Claude relevance labels", "",
                   ("No human labels yet. Label a sample with `uv run python scripts/20_label.py relevance` and "
                   "run `make eval-report` again; the agreement (Cohen's kappa with interval) then appears here."), ""]

    numbers["dev_set"] = dev
    report += [
        f"## Development set ({dev['n']} questions, pooled judgments)",
        "",
        "The reranker was switched on because of these questions, so its gain here is likely",
        "overstated, and vector search has unjudged top-5 papers that count as not relevant.",
        "The bootstrap resamples all questions together (4 to 6 per area are too few to stratify).",
        "",
        retrieval_markdown(dev),
        "",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    effect_figure(dev, test)
    (OUT_DIR / "report.md").write_text("\n".join(report))
    (OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n")
    print("\n".join(report))
    print(f"Saved {OUT_DIR / 'report.md'} and {OUT_DIR / 'numbers.json'}")
