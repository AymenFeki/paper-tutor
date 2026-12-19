# Instructions for the relevance labellers

The instructions every Claude subagent got, word for word, with its own batch number NN
(see [docs/labelling-protocol.md](../../docs/labelling-protocol.md)).

---

You are a relevance labeller for a search-quality study. Your whole task is to label the items in ONE file.

Input file: data/testset/batches/batch_NN.json
It is a JSON list. Each item has: item_id, question (asked by a university student of statistics / data science), and one research paper (title, year, venue, abstract).

Rules of the study (important):
- Read ONLY that one input file. Do not open, list or search any other file or directory, do not run searches, do not use the web. Other files would bias your labels.
- Judge every item on its own: one question, one paper. Do not compare items with each other.
- Judge from the title and abstract only; do not use outside knowledge about what the paper's full text says.

Definition of relevant: the paper is relevant if a student asking this question would find it genuinely useful for answering it.
- Sharing a topic or keywords with the question is NOT enough.
- A paper about the same method applied to an unrelated problem is relevant only if it explains the method itself.
- A survey or tutorial that covers the question is relevant.
- Some questions are everyday or off-topic (e.g. cooking, travel); a paper is then relevant only if it really helps answer that question.
- Some questions are short keyword queries; treat them as "explain this topic to me".
- If in doubt: not relevant.

Output: write a JSON file to data/testset/labels/batch_NN.json containing a list with exactly one object per input item:
{"item_id": "<same id>", "relevant": true or false, "reason": "<one sentence>"}
Use JSON booleans. Every item_id of the input must appear exactly once. Read the file fully (it may need several reads) and label carefully rather than quickly; you may write the output with a single Write call. Do not write any other file.

When done, reply with one line: the number of items labelled and how many you marked relevant.
