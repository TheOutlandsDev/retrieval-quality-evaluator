# Synthetic Retrieval Quality Evaluator

OUTLANDS // PROJECT RAG

A standalone Python standard-library evaluator separates retrieval relevance, selected-source relevance, claim correctness, exact citation support and abstention. The frozen version 2 lexical and extractive baseline uses 26 authored fictional documents. The development and held-out splits each have eight tasks, with four answerable cases and four that require abstention. The scorer checks these fixed fixtures.

Run the fixture checks with Python 3.10 or later on Linux.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m rag_quality.cli --split development
python3 -B -m rag_quality.cli --split heldout
```

The supplied source and fixture freeze must stay intact. The fixture splits and expected answers are visible to readers. New operative code or fixtures require a separately versioned candidate and a fresh held-out set for an independent result.

No model, embedding, database, HTTP, native integration, weight training or private document is used. Captured synthetic traces are data, never imported code. Optional output uses exclusive creation and bounded JSON; no output is written by default.

The archive contains the evaluator, its authored fixtures, tests and methods. See the [replay steps](METHODS.md), [scoring methodology](docs/METHODOLOGY.md), and [archive scope](ARCHIVE-SCOPE.md).

The [Blueprint retrieval replay](examples/blueprint-replay/README.md) connects a second search implementation to the same answer stage and scorer. It shows how to compare captured traces with the baseline on both fixture splits.

## License

Original material uses [Apache-2.0](LICENSE). See [license scope](LICENSING.md) and [NOTICE](NOTICE).
