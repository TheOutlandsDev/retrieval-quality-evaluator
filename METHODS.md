# Synthetic Retrieval Quality Evaluator methods

This evaluator checks a fixed, authored fictional corpus with a lexical and
extractive baseline. It measures retrieval ranking, source selection,
structured claims, exact citation support, and abstention separately.

## Replay the frozen fixture version

Use Python 3.10 or later on Linux. The test and replay commands use the standard
library and the files in this checkout.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m rag_quality.cli --split development
python3 -B -m rag_quality.cli --split heldout
```

The frozen corpus has 26 fictional documents. Each split contains eight
tasks, with four answerable cases and four that require abstention. The
fixture manifests pin the task, document and gold files. The candidate freeze
also pins the operative source and the fixture manifest. Keep these inputs
unchanged when repeating the run.

## Interpret the output

Each replay prints a JSON summary. Read the fixture scope and correctness
gates separately from the ranking and selected-source scores. The current
source-quality floors both use a mean of 0.8. [Scoring methodology](docs/METHODOLOGY.md)

The [recorded aggregate results](docs/fixture-replay-result.json) show eight
correct cases on each split and four required abstentions on each split.
The development and held-out labels identify fixed authored fixture groups.
The fixtures and answers are visible to repository readers. A new model or
changed candidate requires its own version and an independently held test set
for claims about generalization.

These results cover the checked-in lexical and extractive baseline and its
scorer. Live retrieval, model inference, deployment, and performance
qualification are outside this run. [Source archive scope](ARCHIVE-SCOPE.md)
