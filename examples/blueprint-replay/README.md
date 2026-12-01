# Blueprint retrieval replay

Use this example to score the OUTLANDS Blueprint’s lexical search with the evaluator’s frozen fictional tasks. The adapter supplies ranked document IDs to the evaluator’s existing selection, answer, and citation step. The scorer then compares the resulting trace with the expected answers.

## Run both splits

Use Python 3.10 or later on Linux. From the root of this evaluator checkout, clone the public Blueprint into a sibling directory and check out the pinned revision.

```sh
git clone https://github.com/TheOutlandsDev/outlands-private-workspace-blueprint.git ../outlands-private-workspace-blueprint
git -C ../outlands-private-workspace-blueprint checkout --detach 6bbf565929bbab9a204a530c75ca563d1737a89f
```

Stage the shared fictional corpus and split-specific tasks in a temporary directory. The scoring commands run from the evaluator checkout, where the expected answers are available. The adapter verifies its source and input file hashes before capture.

```sh
set -eu
blueprint=../outlands-private-workspace-blueprint
work=$(mktemp -d)
capture_inputs="$work/inputs"
mkdir -p "$capture_inputs/fixtures" "$capture_inputs/rag_quality"
cp candidate-freeze.json "$capture_inputs/"
cp fixtures/manifest.json fixtures/corpus.json fixtures/tasks.development.json \
  fixtures/tasks.heldout.json "$capture_inputs/fixtures/"
cp rag_quality/__init__.py rag_quality/baseline.py rag_quality/data.py "$capture_inputs/rag_quality/"

for split in development heldout; do
  python3 -I -B examples/blueprint-replay/capture.py \
    --blueprint "$blueprint" --evaluator "$capture_inputs" --split "$split" \
    --output "$work/$split-traces.json"
  python3 -B -m rag_quality.cli --split "$split" --output "$work/$split-baseline.json"
  python3 -B -m rag_quality.cli --split "$split" \
    --traces "$work/$split-traces.json" --output "$work/$split-blueprint.json"
done
printf 'Replay files saved in %s\n' "$work"
```

The adapter filters by fictional tenant and project before building the index. The 25 in-scope documents are split into batches of 16 and 9 to fit the Blueprint index. The adapter marks each scoped document as admitted synthetic material and makes it visible to the simulated owner role. It merges batch hits using the Blueprint order of descending score, source ID, then chunk number. It takes the first five chunk hits and keeps the first occurrence of each document ID. The answer step uses the original documents for citation text and UTF-16 offsets.

## Observed results

| Metric | Development baseline | Development replay | Held-out baseline | Held-out replay |
| --- | ---: | ---: | ---: | ---: |
| Correct cases | 8/8 | 8/8 | 8/8 | 8/8 |
| Correct required abstentions | 4/4 | 4/4 | 4/4 | 4/4 |
| Mean nDCG@5 | 1.00000 | 1.00000 | 1.00000 | 0.99335 |
| Mean selected-document precision | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| Cross-scope document IDs in traces | 0 | 0 | 0 | 0 |

The held-out difference came from `heldout-distractors`. The baseline retrieved all three graded relevant documents in the first five, while Blueprint retrieved two. That case’s nDCG@5 fell from 1.00000 to 0.94677. The answer and citations still passed.

The tasks and expected answers are publicly visible. These scores describe regression behavior on the frozen fictional fixtures. See the [scoring methodology](../../docs/METHODOLOGY.md) for metric definitions.
