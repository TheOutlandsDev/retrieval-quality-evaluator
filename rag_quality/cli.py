"""Local fixture runner and pure captured-synthetic-trace scorer. No external ports."""
import argparse
import copy
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from . import baseline
from .data import Withheld, digest, exact, load_json, load_suite, require
from .evaluator import evaluate_trace, summarize

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = {'meanNdcgAtK': 0.8, 'meanSelectedPrecision': 0.8}


def run_suite(root, split, traces=None):
    suite = load_suite(root, split)
    freeze = load_json(ROOT / 'candidate-freeze.json')
    exact(freeze, ('schema', 'candidateVersion', 'sourcePins', 'suiteManifestSha256',
                   'thresholds', 'heldoutPolicy'))
    require(freeze['schema'] == 'synthetic-candidate-freeze/1' and
            freeze['candidateVersion'] == baseline.VERSION and freeze['thresholds'] == THRESHOLDS,
            'CANDIDATE_FREEZE_INVALID')
    require(suite['manifestSha256'] == freeze['suiteManifestSha256'], 'APPROVED_SUITE_PIN_CHANGED')
    exact(freeze['sourcePins'], ('rag_quality/baseline.py', 'rag_quality/data.py',
                                'rag_quality/evaluator.py', 'rag_quality/cli.py'))
    for name, expected in freeze['sourcePins'].items():
        digest(expected)
        require(name in ('rag_quality/baseline.py', 'rag_quality/data.py',
                         'rag_quality/evaluator.py', 'rag_quality/cli.py'), 'CANDIDATE_PIN_PATH')
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                'CANDIDATE_PIN_CHANGED')
    if traces is not None:
        exact(traces, ('schema', 'suiteVersion', 'split', 'traces'))
        require(traces['schema'] == 'captured-synthetic-traces/1' and
                traces['suiteVersion'] == suite['version'] and traces['split'] == split and
                type(traces['traces']) is dict and set(traces['traces']) == set(suite['tasks']),
                'TRACE_SET_BINDING_INVALID')
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    cases = []
    for task_id, task in suite['tasks'].items():
        start = time.perf_counter_ns()
        if traces is None:
            # Explicit data-flow seam: only tasks and corpus, never judgments, go to the candidate.
            request = copy.deepcopy(task)
            documents = {doc_id: copy.deepcopy(doc) for doc_id, doc in suite['documents'].items()
                         if all(doc[name] == value for name, value in task['scope'].items())}
            ranked = baseline.retrieve(request, list(documents.values()))
            retrieved_at = time.perf_counter_ns()
            trace = baseline.select_and_answer(request, ranked, documents)
            answered_at = time.perf_counter_ns()
            latency = {'retrievalNs': retrieved_at - start, 'selectionAndAnswerNs': answered_at - retrieved_at,
                       'origin': 'runner_observed_builtin_fixture'}
        else:
            trace = traces['traces'][task_id]
            answered_at = time.perf_counter_ns()
            latency = {'retrievalNs': None, 'selectionAndAnswerNs': None,
                       'origin': 'candidate_latency_not_observed'}
        result = evaluate_trace(task, suite['judgments'][task_id], suite['documents'], trace)
        latency['scoringNs'] = time.perf_counter_ns() - answered_at
        result['telemetry'] = latency
        cases.append(result)
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    report = {'schema': 'synthetic-rag-quality-report/1', 'origin': 'authored_synthetic_fixture',
              'suiteVersion': suite['version'], 'split': split, 'suiteManifestSha256': suite['manifestSha256'],
              'suiteFilePins': suite['filePins'], 'candidateVersion': baseline.VERSION if traces is None else
              'captured_synthetic_trace_unattested', 'candidateFreezeSha256':
              hashlib.sha256((ROOT / 'candidate-freeze.json').read_bytes()).hexdigest(),
              'summary': summarize(cases, THRESHOLDS), 'cases': cases,
              'resourceTelemetry': {'userCpuSecondsDelta': cpu_after.ru_utime - cpu_before.ru_utime,
                                    'systemCpuSecondsDelta': cpu_after.ru_stime - cpu_before.ru_stime,
                                    'peakRssKiBWholeProcess': cpu_after.ru_maxrss,
                                    'qualification': 'Linux self-process high-water RSS, includes scorer/candidate; not per-stage attribution or enforced resource isolation.'},
              'telemetryAffectsQualityGates': False, 'modelCalls': 0, 'weightsChanged': False,
              'isolationEvidenceScope': 'synthetic_scope_and_schema_data_flow_only',
              'osIsolationAttested': False, 'nativeReceiptAdmission': False,
              'fabricContractMapping': 'withheld_pending_parent_contract', 'productionReady': False}
    require(len(json.dumps(report, allow_nan=False).encode()) <= 1048576, 'REPORT_BOUND')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate pinned synthetic retrieval fixtures only.')
    parser.add_argument('--split', choices=('development', 'heldout'), default='development')
    parser.add_argument('--traces', type=Path, help='Bounded captured synthetic trace envelope; no code/plugins.')
    parser.add_argument('--output', type=Path, help='Exclusive new JSON result; an existing file is never overwritten.')
    args = parser.parse_args(argv)
    try:
        report = run_suite(ROOT / 'fixtures', args.split,
                           load_json(args.traces) if args.traces else None)
        raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
        if args.output:
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                view = memoryview(raw)
                while view:
                    count = os.write(fd, view); require(count > 0, 'OUTPUT_WRITE')
                    view = view[count:]
                os.fsync(fd)
            finally:
                os.close(fd)
        print(json.dumps({'schema': report['schema'], 'split': args.split,
                          'summary': report['summary'], 'productionReady': False}))
        return 0 if report['summary']['syntheticReviewEligible'] else 2
    except (Withheld, OSError) as error:
        code = str(error) if isinstance(error, Withheld) else 'LOCAL_IO_WITHHELD'
        print(json.dumps({'status': 'WITHHELD', 'code': code, 'productionReady': False}))
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
