"""Capture Blueprint retrieval through the frozen evaluator answer stage."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

SPLITS = ("development", "heldout")
INDEX_DOCUMENT_LIMIT = 16
INDEX_HIT_LIMIT = 5
BLUEPRINT_PINS = {
    "retrieval.py": "a5e0d12d406ba1e4912517458ba05dfca726234135ab453e426eb18d31a0c6f3",
    "runtime_io.py": "8c297d1c5836db508de5855bddd8db48365763c89dcfb9ea28d7478e48ac3dc8",
}
FREEZE_SHA256 = "35920e0b4424e8f1ebc54cf37231401d002d11c543b437c30e518f49291f9117"
EVALUATOR_INIT_SHA256 = "66eb2e5140332a8b62054190183dfb2e83efc7603b60aedd98dbf272fb1ca509"


def read_pinned(path, expected):
    with path.open("rb") as handle:
        raw = handle.read(1048577)
    if len(raw) > 1048576 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Published input hash mismatch: {path.name}")
    return raw


def rank_documents(index_type, query, role, limit, eligible):
    documents = [
        {"id": doc["id"], "text": doc["text"], "admitted": True,
         "rights": "synthetic-original", "audience": ["owner"]}
        for doc in eligible.values()
    ]
    hits = []
    for start in range(0, len(documents), INDEX_DOCUMENT_LIMIT):
        batch = documents[start:start + INDEX_DOCUMENT_LIMIT]
        index = index_type({"schema_version": 1, "synthetic_fixture": True, "documents": batch})
        hits.extend(index.search(query, role, limit=limit)["results"])
    # An item below the local top k cannot reach the global top k under this same ordering.
    hits.sort(key=lambda hit: (-hit["score"], hit["source_id"], hit["chunk"]))
    return list(dict.fromkeys(hit["source_id"] for hit in hits[:limit]))


def capture(blueprint, evaluator, split):
    reference = blueprint.resolve() / "modules/reference-systems"
    evaluator = evaluator.resolve()
    for name, digest in BLUEPRINT_PINS.items():
        read_pinned(reference / name, digest)
    freeze = json.loads(read_pinned(evaluator / "candidate-freeze.json", FREEZE_SHA256))
    read_pinned(evaluator / "rag_quality/__init__.py", EVALUATOR_INIT_SHA256)
    for name in ("rag_quality/baseline.py", "rag_quality/data.py"):
        read_pinned(evaluator / name, freeze["sourcePins"][name])

    fixtures = evaluator / "fixtures"
    manifest = json.loads(read_pinned(fixtures / "manifest.json", freeze["suiteManifestSha256"]))
    corpus = json.loads(read_pinned(fixtures / "corpus.json", manifest["files"]["corpus.json"]))
    tasks_name = f"tasks.{split}.json"
    tasks = json.loads(read_pinned(fixtures / tasks_name, manifest["files"][tasks_name]))
    version = manifest["suiteVersion"]
    if corpus["synthetic"] is not True or corpus["version"] != version or (
        tasks["suiteVersion"], tasks["split"]
    ) != (version, split):
        raise ValueError("Expected the pinned synthetic fixtures for the selected split")

    # Run with Python isolated mode so these approved paths supply the upstream modules.
    sys.path[:0] = [str(reference), str(evaluator)]
    from rag_quality.baseline import select_and_answer
    from retrieval import Index

    traces = {}
    for task in tasks["tasks"]:
        limit = task["limit"]
        if not 1 <= limit <= INDEX_HIT_LIMIT:
            raise ValueError("Task limit exceeds the Blueprint search contract")
        eligible = {
            doc["id"]: doc for doc in corpus["documents"]
            if all(doc[key] == value for key, value in task["scope"].items())
        }
        ranked = rank_documents(Index, task["query"], "owner", limit, eligible)
        traces[task["id"]] = select_and_answer(task, ranked, eligible)
    return {"schema": "captured-synthetic-traces/1", "suiteVersion": version,
            "split": split, "traces": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True, help="Pinned Blueprint source tree.")
    parser.add_argument("--evaluator", type=Path, required=True, help="Pinned evaluator capture inputs.")
    parser.add_argument("--split", choices=SPLITS, default="development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace = capture(args.blueprint, args.evaluator, args.split)
    raw = json.dumps(trace, indent=2, allow_nan=False) + "\n"
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(raw)


if __name__ == "__main__":
    main()
