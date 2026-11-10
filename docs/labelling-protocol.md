# Test set and labelling protocol

How the retrieval test set in `eval/testset/` is built and labelled, and which analysis is
run on it. Written before any query of the test set was run through the retriever, so the
choices below could not be adapted to the results. Back to the [evaluation](../eval/README.md).

**Status of the labels: every label is LLM-generated (Claude subagents) and not yet
validated by a human.** A human sample is planned; see [Human labels](#human-labels).

## Why a new set

The 34 questions in `eval/questions.yaml` are the **development set**: the reranker, the
hybrid switch and the thresholds were all chosen by looking at them. A setting picked because
it looked best on a small sample usually looks worse on new data (the "winner's curse"), so
those questions cannot also confirm the choice. The new set is used only to measure.

## Queries: 190, in four strata

| Stratum | Queries | How they are written |
|---|---|---|
| `known_item` | 96 (12 per area) | One question for a randomly sampled paper, written while reading its title and abstract |
| `topic_first` | 64 (8 per area) | Written from the `learn` items in `config/syllabus.yaml` only, without reading any abstract or search result; 1 to 2 per area are short keyword queries (at most 5 words) |
| `out_of_scope_far` | 15 | Everyday topics the corpus cannot cover (cooking, travel, sport) |
| `out_of_scope_near` | 15 | Academic or technical topics outside the eight areas (biology, law, physics, web development) |

The eight areas are those of the syllabus: statistics, econometrics, machine learning, deep
learning, economics, finance, LLMs and agents, cloud infrastructure. Every area gets the
same number of queries (20), although the areas differ in size (182 to 2,140 papers): the
set measures each study area equally, not each paper equally.

- **Known-item papers** are drawn by `scripts/19_testset.py sample`: 16 papers per area in
  random order (seed 20261110), without the papers of the development set. The first 12
  for which a sensible student question exists are used; a skipped paper is listed with its
  reason in `eval/testset/skipped_papers.yaml`. A paper is skipped only if its abstract is
  not about a topic a student could ask about (an erratum, an editorial, a table of contents).
- **Known-item questions** follow the rules of the development set: plain student language,
  asked before knowing the answer, no distinctive terms from the title. They are still
  written with the abstract in view, so its vocabulary can leak into the question. That is
  why the `topic_first` stratum exists: it has no such leak and is expected to be harder.
- **Order of work**, visible in the git history: the `topic_first` and out-of-scope queries
  were committed before any paper was sampled, and all queries before the first retrieval run.
  No query is changed or removed after that.

All queries were written by Claude (Claude Fable 5.2) in the main working session.

## Relevance labels

- **What is labelled:** for every in-scope query, the top 5 papers of both arms (reranker
  off and on, everything else as in `config/syllabus.yaml`), pooled and deduplicated, plus
  the paper a known-item question was written for. For out-of-scope queries, every paper
  either arm returns.
- **Definition:** a paper is relevant if a student asking this question would find it
  genuinely useful for answering it, judged from title and abstract only. Sharing a topic
  or keywords is not enough: a paper on the same method applied to an unrelated problem is
  relevant only if it explains the method itself. A survey or tutorial that covers the
  question is relevant. If in doubt: not relevant.
- **Labels are binary** (relevant or not), each with a one-sentence reason.
- **Blinding:** each item shown to a labeller is one question and one paper. Items carry a
  random id; nothing shows which arm retrieved the paper, at which rank, or with which
  score, or whether it is the paper the question was written for. Items are shuffled over
  all queries and dealt into batches so that two papers of the same query rarely share a
  batch; the labeller therefore cannot compare the candidates of one query.
- **Labellers:** fresh Claude subagents (Claude Sonnet), one per batch, that see only their
  batch file. They do not see the query-writing session, the retrieval runs or each other's
  labels. Every row in `eval/testset/relevance_labels.csv` has a `labeller` column
  (`claude-subagent` or `human`).
- **Unjudged papers cannot occur**: both arms are judged to the same depth, so neither is
  favoured by missing labels (in the development set, vector search has 13 unjudged top-5
  papers that count against it).

## Scoring

- **hit@5:** at least one paper labelled relevant among the top 5. **Reciprocal rank:**
  1 / rank of the first relevant paper in the top 5, else 0.
- A known-item paper counts like any other: only if its label says relevant.
- **Scope:** a query is *answered* if the default retriever (reranker on) returns at least
  one paper, otherwise *refused*. An in-scope query that is refused is a false refusal and
  scores hit = 0 and reciprocal rank = 0. An out-of-scope query that is answered is a false
  answer, **unless** one of the returned papers is labelled relevant: the corpus then covers
  the query after all, and it is reported in its own row instead of as an error.

## Planned analysis

Fixed here, before the results exist, so that the test reported is not the one that
happened to look best.

- **Primary outcome:** hit@5 on the 160 in-scope queries, reranker on vs off, exact McNemar
  test, two-sided, at the 5% level.
- **Secondary:** difference in MRR@5 with a paired bootstrap interval; the Wilcoxon
  signed-rank test is reported as a check only, because most differences are exactly zero
  and the rest are heavily tied.
- **Intervals:** Wilson for proportions; percentile bootstrap for MRR, resampling queries
  within area (10,000 resamples, seed 20261110).
- **Descriptive only:** results per stratum and per area. With 12 to 20 queries per cell
  the intervals are wide, and many cells mean some will look different by chance.
- **Power** of the primary test is reported for the observed effect and for smaller ones.

## Answers: agreement between two LLM judges

`scripts/21_answers.py` asks the tutor (default settings) 96 in-scope test queries: 12 per
area, 7 known-item and 5 topic-first, drawn with seed 20261110. Every answer is judged for
groundedness (is every claim supported by the cited papers?) twice:

- by the **Groq judge** of `scripts/17_langsmith_eval.py`, which is the model that wrote the
  answers;
- by **blind Claude subagents** (Claude Sonnet, 8 answers per batch) with the same rubric
  (`eval/testset/answer_labeller_prompt.md`). They see the question, the sources and the
  answer under a random id, not the Groq verdict and not the relevance labels.

The report gives Cohen's kappa with a bootstrap interval and the table of agreements. This
is **agreement between two LLM judges, not a calibration**: when they agree they can still
both be wrong, and neither is a reference. Kappa corrects the raw agreement for what two
judges would reach by chance; if nearly all answers fall into one class it becomes unstable
(high raw agreement, low kappa), so the 2x2 table is always shown with it.

## Human labels

`scripts/20_label.py relevance` and `scripts/20_label.py answers` show a random sample of
items that have no human label yet (seeded, in the same blind form the subagents saw) and
append each answer with `labeller: human`. As soon as human labels exist, `make eval-report`
adds the human-vs-Claude kappa for relevance, and the human-vs-Groq-judge and human-vs-Claude
kappa for answers, each with its interval. The metrics themselves keep using the `claude-subagent` labels, so that all
queries are scored by one and the same labeller.

## What the labels cannot tell us

- No human has checked them yet; an LLM labeller may share blind spots with the systems it
  judges (for example, trusting an abstract that merely sounds on topic).
- One labeller per item: there is no second opinion and no measure of label noise until the
  human sample exists.
- Queries and labels come from the same model family, in separate contexts.
- Relevance is judged from abstracts, as the tutor itself only sees abstracts.
