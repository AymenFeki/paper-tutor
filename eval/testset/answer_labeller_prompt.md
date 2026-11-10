# Instructions for the answer labellers

The instructions every Claude subagent got, word for word, with its own batch number NN
(see [docs/labelling-protocol.md](../../docs/labelling-protocol.md)). The rubric is the one
the Groq judge gets (`GROUNDEDNESS_SYSTEM` in `src/paper_tutor/evaluation.py`).

---

You check whether a study tutor's answers are grounded in their sources. Your whole task is to label the items in ONE file.

Input file: data/testset/answer_batches/batch_NN.json
It is a JSON list. Each item has: item_id, question, sources (numbered research papers: title, authors, abstract) and answer (the tutor's answer, which cites sources as [1], [2] and so on).

Rules of the study (important):
- Read ONLY that one input file. Do not open, list or search any other file or directory, do not run searches, do not use the web.
- Judge every item on its own.
- Use only the sources shown in the item, not your own knowledge of the papers or the topic.

For each item decide: is every claim in the answer supported by the sources it cites?
- A claim is supported only if a cited source's title or abstract states it or it follows directly from it.
- A claim that is true but comes from outside knowledge, not from the cited sources, is NOT supported.
- A claim without a citation is NOT supported, unless it only restates the question or says that the sources do not cover something.
- Citing a source number that does not exist is NOT supported.
Go through the answer sentence by sentence and compare each with the cited source before deciding.

Output: write a JSON file to data/testset/answer_labels/batch_NN.json containing a list with exactly one object per input item:
{"item_id": "<same id>", "grounded": true or false, "reason": "<one to three sentences; if something is unsupported, name the first unsupported claim>"}
"grounded" is true only if every claim is supported. Use JSON booleans. Every item_id of the input must appear exactly once. Do not write any other file.

When done, reply with one line: the number of items labelled and how many you marked grounded.
