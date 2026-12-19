# paper-tutor

![CI](https://github.com/AymenFeki/paper-tutor/actions/workflows/ci.yml/badge.svg)
![Docker image](https://github.com/AymenFeki/paper-tutor/actions/workflows/docker.yml/badge.svg)

paper-tutor is a study assistant that answers questions from a curated database of
research papers instead of from the open web. It downloads papers from
[OpenAlex](https://openalex.org), keeps only those that pass a set of credibility rules
(peer-reviewed venue list, a real abstract, not retracted, English), removes duplicates,
stores them in Postgres with vector embeddings, and answers questions with an LLM
that must cite the papers it used, or say that the database has nothing relevant. It is
built the way a company would build an internal AI system over its own documents: a data
pipeline, a database, an HTTP API, a chat UI, a tool for an AI assistant, a statistical
evaluation of retrieval quality on a held-out test set, and a cloud deployment on Azure.
The current corpus has 7,186 papers in statistics, econometrics, machine learning, deep
learning, LLMs and agents, economics, finance and cloud infrastructure: 7,163 from the
initial download, 20 added by the first weekly refresh and 3 by the first cloud refresh.

**Stack:** Python · PostgreSQL + pgvector · FastAPI · LangChain · LangGraph · MCP · Ollama · Groq · Streamlit · n8n · Docker · GitHub Actions · Azure Container Apps · Azure Database for PostgreSQL

## Screenshots

| Answering with cited papers | The cited papers |
|---|---|
| <img src="docs/screenshots/chat-answer.png" alt="Chat answer with citations" width="460"> | <img src="docs/screenshots/chat-sources.png" alt="The cited papers" width="460"> |

<details>
<summary><b>More screenshots</b>: refusal, MCP in Claude Desktop, API, Telegram quiz</summary>

<br>

**Refusing when the database has nothing relevant**

<img src="docs/screenshots/chat-refusal.png" alt="Chat refusing an off-topic question" width="600">

**Claude Desktop searching the database through MCP**

<img src="docs/screenshots/claude-desktop-mcp.png" alt="Claude Desktop using the MCP tool" width="600">

**API (FastAPI)**

<img src="docs/screenshots/api-docs.png" alt="FastAPI docs page" width="600">

**Daily quiz in Telegram**

<img src="docs/screenshots/telegram-quiz.png" alt="Telegram quiz poll" width="300">

</details>

## Documentation

This README is the overview. The details are in these files:

| File | What it contains |
|---|---|
| [docs/features.md](docs/features.md) | Every feature in detail: credibility rules, deduplication, the LLMs and agents area, weekly refresh, automations, retrieval, API endpoints, LLM provider, LangGraph tutor, MCP tool |
| [eval/report/report.md](eval/report/report.md) | The statistical evaluation report on the held-out test set: intervals, paired test, power, failure taxonomy |
| [docs/labelling-protocol.md](docs/labelling-protocol.md) | How the test set was built and labelled, and the analysis fixed in advance |
| [eval/README.md](eval/README.md) | Development-set evaluation: method, all result tables and caveats |
| [docs/data-checks.md](docs/data-checks.md) | Automated data-quality checks (reviews, title-abstract mismatches, area labels, corrupted arXiv records) and what to do about them |
| [sql/analytics/README.md](sql/analytics/README.md) | SQL analytics over the corpus: composition, impact (FWCI), missing data, trends, top authors and query performance |
| [docs/deployment.md](docs/deployment.md) | Azure cloud deployment, configuration and secrets, running the API in Docker, using it from Claude Desktop (MCP), and the n8n/Telegram automations |
| [docs/limitations.md](docs/limitations.md) | The full list of known limitations |

## Architecture

```mermaid
flowchart LR
    OA[OpenAlex API] --> FETCH["Fetch and filter<br/>scripts 02, 04<br/>topics + citations of seed papers,<br/>credibility rules, dedup, authors"]
    AX[arXiv API] -->|titles, to catch corrupted records| FETCH
    FETCH --> DB[("Postgres + pgvector<br/>papers, topics, embeddings<br/>full-text index")]
    EMB["Embed<br/>script 05<br/>bge-small-en-v1.5"] --> DB

    subgraph API["FastAPI service"]
        direction TB
        RET["Retriever<br/>vector search → reranking → relevance threshold<br/>(similarity; reranker for short queries)<br/>optional: full-text fusion"]
        SEARCH["/search"]
        ASK["/ask (RAG chain)"]
        CHAT["/chat (LangGraph tutor:<br/>clarify? → rewrite → retrieve → answer or refuse)"]
        QUIZ["/quiz (daily quiz question)"]
        REFRESH["/refresh (weekly):<br/>recent papers → rules → best 4 per area by syllabus similarity"]
        RET --> SEARCH
        RET --> ASK
        RET --> CHAT
        RET --> QUIZ
    end

    OA -->|papers from the last 14 days| REFRESH
    REFRESH -->|new papers, embedded| DB

    DB --> API
    API <--> LLM["LLM (config switch)<br/>Ollama qwen3:8b locally<br/>or Groq API qwen3.8-27b"]
    API --> UI["Streamlit chat UI"]
    API --> MCP["MCP server"]
    MCP --> CD["Claude Desktop"]
    SCHED["GitHub Actions schedules (cloud)<br/>or n8n (local)<br/>daily quiz, weekly refresh"] --> API
    SCHED --> TG["Telegram"]
```

- **Pipeline** (`scripts/`): numbered scripts that fetch, explore, load, embed, search,
  evaluate and ask. Shared logic lives in `src/paper_tutor/`.
- **Database** (`sql/schema.sql`): three tables, `topics`, `papers` and `embeddings`
  (one row per paper and embedding model, so models can be compared side by side).
- **Analytics** (`sql/analytics/`): SQL queries for corpus statistics, data-quality checks,
  trends and query performance.
- **API** (`src/paper_tutor/api.py`): loads the retriever (embedding model and reranker),
  the LLM chain and the tutor once at startup.
- **Clients**: the Streamlit app, the MCP server and the scheduled jobs (GitHub Actions in
  the cloud, n8n locally) all talk to the API over HTTP.
- **Deployment**: locally with Docker Compose, in the cloud on Azure (see
  [docs/deployment.md](docs/deployment.md)).

## Features

Every behaviour can be switched in `config/syllabus.yaml`; the defaults are the settings
that did best on the development set (the reranker's gain there did not hold up on the
held-out test set, see [Evaluation](#evaluation)). Full details: [docs/features.md](docs/features.md).

- **Credibility rules**: peer-reviewed venues (CWTS core list), trusted preprint servers
  only, no open-upload repositories such as Zenodo, real abstracts (30+ words), English, no retracted papers.
- **Deduplication**: preprint and published versions of the same paper are merged
  (75 duplicates).
- **LLMs and agents area**: built from the citation network of five seed papers (RAG,
  ReAct, Toolformer, Chain-of-Thought, GPT-3).
- **Retrieval**: vector search with pgvector, cross-encoder reranking and a relevance
  threshold, so the tutor refuses instead of answering from irrelevant papers.
- **LangGraph tutor**: asks a clarifying question for vague questions, rewrites
  follow-ups, and answers only from cited sources.
- **API** (FastAPI): `/search`, `/ask`, `/chat`, `/quiz`, `/refresh`, protected by an API
  key in the cloud.
- **MCP tool**: Claude Desktop can search the database and cite real papers.
- **Automations**: a daily quiz and a weekly refresh of new papers, sent to Telegram.

## Evaluation

How good is the retrieval, and how sure are we? A held-out test set of 190 queries (160 in
scope, 20 per research area, and 30 out of scope) was written and frozen before it was run,
and every paper in either system's top 5 was labelled for relevance, blind to the system
that found it (1,210 labels). Method: [docs/labelling-protocol.md](docs/labelling-protocol.md);
every number below, with more detail: [eval/report/report.md](eval/report/report.md).

**All relevance labels are LLM-generated (Claude subagents) and not yet validated by a
human.**

| What is measured (default settings, reranker on) | Result | 95% interval |
|---|---|---|
| Relevant paper in the top 5 (hit@5), in-scope queries | 129/160 = 0.81 | [0.74, 0.86] Wilson |
| Mean reciprocal rank of the first relevant paper (MRR@5) | 0.65 | [0.58, 0.71] bootstrap |
| In-scope queries answered instead of refused | 158/160 = 0.99 | [0.96, 1.00] Wilson |
| Everyday off-topic queries refused | 15/15 | [0.80, 1.00] Wilson |
| Academic queries outside the eight areas refused | 11/15 = 0.73 | [0.48, 0.89] Wilson |
| Answers fully grounded in their sources, Groq judge (the answer model) | 84/94 = 0.89 | [0.82, 0.94] Wilson |
| Answers fully grounded in their sources, blind Claude judge | 74/96 = 0.77 | [0.68, 0.84] Wilson |
| Agreement of the two LLM judges (Cohen's kappa) | 0.34 | [0.10, 0.56] bootstrap |

| Reranker on vs off, same 160 queries | Result |
|---|---|
| hit@5 without the reranker | 126/160 = 0.79, Wilson [0.72, 0.84] |
| Queries only the reranker gets right / only vector search gets right | 10 / 7 |
| Exact McNemar test (primary analysis, fixed in advance) | p = 0.63 |
| Difference in hit@5 | +0.019, bootstrap [−0.031, +0.069] |
| Difference in MRR@5 | −0.006, bootstrap [−0.062, +0.051] |

![The reranker's effect on the development set and on the held-out test set](eval/report/reranker_effect.png)

What the numbers say:

- **The retriever finds a relevant paper in the top 5 for about four in five questions**,
  and the true rate is plausibly anywhere between 74% and 86%.
- **The reranker's gain did not hold up.** On the 34 development questions it raised hit@5
  from 25/34 to 30/34, and it was switched on because of that. On held-out queries the
  difference is +1.9 points with an interval from −3 to +7. The test set had a 99% chance
  of detecting a gain as large as the one on the development set, so that gain was mostly a
  product of choosing the setting on a small sample. A small benefit (or harm) of a few
  points cannot be ruled out; an effect of the size first reported can.
- **Questions written without seeing a paper are harder**: hit@5 is 46/64 (0.72) for them
  against 83/96 (0.86) for questions written from a paper's abstract. The earlier test
  questions were all of the second kind.
- **The refusal threshold has a gap.** It refuses everyday questions, but answers 4 of 15 academic questions from outside the corpus (Roman history,
  legal systems, vaccines, diabetes) from papers that are not relevant.
- **How grounded the answers are depends on who judges.** On 96 answers, the answer model
  judging itself finds 89% fully grounded and a blind Claude judge 77%. They agree on 81%
  of answers, but kappa, which removes the agreement expected by chance, is only 0.34:
  most answers are grounded, so two judges agree often without agreeing on which ones are
  not. Where they disagree, the Groq judge is the more lenient in 15 of 18 answers (exact
  McNemar p = 0.008). This is agreement between two LLM judges, not a calibration: neither
  is a reference. Typical disputed claims are a closing sentence that generalises beyond
  the abstracts, or a citation attached to the wrong source.
- **Ungrounded answers are mostly not a retrieval problem**: of the 7 answers both judges
  call ungrounded, 6 had a relevant paper among their sources.
- **Where retrieval fails** (31 of 160 in-scope queries): 14 misses although a relevant
  paper is known to be in the corpus, 15 misses where none is known (a gap in the corpus
  or in retrieval; the labels cannot tell), and 2 questions wrongly refused.

Limits of this evaluation:

- No human has checked the labels or the answer verdicts yet. One check with a known answer passed: the blind
  labellers marked all 96 papers that questions were written for as relevant.
  `scripts/20_label.py` collects human labels for relevance and for answers, and the report
  then adds the human-vs-LLM agreement (Cohen's kappa).
- The queries were written by an LLM, not collected from students.
- The intervals cover only which queries happened to be drawn, not label errors.
- Per-area results (20 queries each) are too imprecise to rank the areas.

Reproduce every number and the figure from the files in `eval/` (no database, no LLM;
bootstrap seed 20261110, 10,000 resamples):

```bash
make eval-report
```

The development set (34 questions, on which the settings were chosen), the threshold
experiments and the earlier per-citation checks are in [eval/README.md](eval/README.md).

### LangSmith experiments and tracing

The same evaluation also runs as [LangSmith](https://smith.langchain.com) experiments, so runs
can be compared side by side and every question's retrieval can be inspected as a trace
(`LANGSMITH_*` variables in `.env`, see [docs/deployment.md](docs/deployment.md)):

```bash
uv run python scripts/17_langsmith_eval.py retrieval   # dataset paper-tutor-retrieval, rerank on and off
uv run python scripts/17_langsmith_eval.py answers     # full tutor on 10 questions, groundedness judge
```

The dataset is synced from `eval/questions.yaml` and the pooled judgments on every run
(idempotent). The retrieval experiments run only the retriever and score its top 5:

On the 34 development questions:

| Experiment | hit@5 (pooled) | MRR@5 |
|---|---|---|
| `rerank-on` (default) | 30/34 | 0.76 |
| `rerank-off` | 25/34 | 0.62 |

The hits match `scripts/08_pooled_evaluate.py`; its MRR (0.76 and 0.64) counts the top 10.
Per-question results of both runs: [public LangSmith comparison](https://smith.langchain.com/public/aa3364a7-4317-4d2f-8e36-da216e628ed5/d/compare?selectedSessions=c11bfd89-8bcb-4010-8605-708c0a4fc8f5,d8bf79e5-dfd8-4063-aef8-54e26d2595fd).
The answer experiment asks the Groq model whether every claim in an answer is supported by
the cited papers: 9/10 answers grounded in the latest run (December 2026). The judge is the
model that wrote the answers and judges whole answers, so it is more lenient than the
per-citation check in [eval/README.md](eval/README.md) and than the blind Claude judge above.

With tracing on, every request is one trace with separate runs for vector search, reranking
and the LLM call (tokens, and cost at Groq's list price), tagged with the model, git commit
and retrieval settings.

## Corpus analytics (SQL)

Highlights from the SQL queries in `sql/analytics/`. All findings:
[sql/analytics/README.md](sql/analytics/README.md).

- **FWCI is right-skewed in every area** (deep learning: mean 69.2, median 24.5), and it is
  unreliable for recent papers: without a year limit, little-known 2024–2025 papers rank
  above landmark papers like ImageNet and ResNet.
- **Missing data**: 48.8% of papers have no open-access link, 17 have no authors and 4 have
  no year.
- **Embeddings**: 3 papers have no `qwen3-0.6b` embedding, all loaded by the first cloud
  refresh, which only embeds with the active model.
- **Performance**: the GIN index on the stored `search_text` column makes full-text search
  more than 5,000× faster (493 ms → 0.09 ms).

## Quickstart

You need [uv](https://docs.astral.sh/uv/), [Docker](https://www.docker.com/) with Docker
Compose, an [OpenAlex API key](https://openalex.org), and an LLM: a free
[Groq](https://console.groq.com) API key or [Ollama](https://ollama.com) with
`qwen3:8b`. Put the keys in a `.env` file in the project root (`OPENALEX_API_KEY`,
`POSTGRES_PASSWORD`, `GROQ_API_KEY`).

```bash
uv sync               # install dependencies
make rebuild          # start Postgres, create tables, fetch, load and embed papers
make api              # start the API on http://127.0.0.1:8000 (keep it running)
make ui               # in a second terminal: start the chat UI
```

All `make` targets, running the API in Docker, MCP setup and the automations:
[docs/deployment.md](docs/deployment.md).

## Known limitations

The most important ones; the full list is in [docs/limitations.md](docs/limitations.md).

- **Relevance labels come from an LLM.** The 1,210 labels of the test set are not yet
  validated by a human; of the 444 development-set judgments, 75 are human.
- **The reranker is on by default without evidence that it helps**: on held-out queries
  its effect on hit@5 is +1.9 points, with an interval from −3 to +7. It stays on so that the
  deployed retriever is the one all reported numbers were measured on.
- **Citations from the 8B model are not always faithful**, even with the strict prompt,
  and the faithfulness check uses the same 8B model as judge
  ([#7](https://github.com/AymenFeki/paper-tutor/issues/7)).
- **Area labels are noisy**: 20% of papers are closer to another area, mostly at natural
  borders ([#21](https://github.com/AymenFeki/paper-tutor/issues/21)).
- **The weekly refresh has a fixed quota of 4 papers per area**: busy areas no longer
  take every slot, but slots an area does not fill stay empty
  ([#26](https://github.com/AymenFeki/paper-tutor/issues/26)).
- **Cold start**: after a period without traffic, the first request to the cloud API takes
  about a minute. That is the cost of scaling to zero.

## Roadmap

- Fix papers assigned to the wrong area ([#21](https://github.com/AymenFeki/paper-tutor/issues/21)).
- More data sources and better coverage for all areas ([#8](https://github.com/AymenFeki/paper-tutor/issues/8)).