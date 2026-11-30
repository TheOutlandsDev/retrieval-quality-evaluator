"""Bounded exact synthetic data, original UTF-16 citation coordinates."""
import hashlib
import json
import re
from pathlib import Path

MAX_FILE_BYTES = 1048576
MAX_DOCUMENTS = 96
MAX_TASKS = 64
ID = re.compile(r'[a-z0-9][a-z0-9_-]{0,79}')
HEX = re.compile(r'[a-f0-9]{64}')
FACT_LINE = re.compile(r'^([^|\n]+) \| ([^|\n]+) \| ([^|\n]+)$', re.MULTILINE)


class Withheld(Exception):
    """Fixed codes only; no raw submitted content in an error."""


def require(condition, code):
    if not condition:
        raise Withheld(code)


def exact(value, keys):
    require(type(value) is dict and set(value) == set(keys), 'SCHEMA_INVALID')


def integer(value, lower, upper):
    require(type(value) is int and lower <= value <= upper, 'INTEGER_INVALID')


def text(value, maximum=512):
    require(type(value) is str and bool(value), 'TEXT_INVALID')
    try:
        size = len(value.encode('utf-8'))
    except UnicodeError:
        raise Withheld('UNICODE_INVALID') from None
    require(size <= maximum, 'TEXT_BOUND')


def identifier(value):
    require(type(value) is str and ID.fullmatch(value) is not None, 'ID_INVALID')


def digest(value):
    require(type(value) is str and HEX.fullmatch(value) is not None, 'DIGEST_INVALID')


def sha256(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def utf16_length(value):
    try:
        return len(value.encode('utf-16-le')) // 2
    except UnicodeError:
        raise Withheld('UNICODE_INVALID') from None


def utf16_slice(value, start, end):
    integer(start, 0, 1048576)
    integer(end, 1, 1048576)
    require(start < end <= utf16_length(value), 'CITATION_BOUNDS')
    try:
        return value.encode('utf-16-le')[start * 2:end * 2].decode('utf-16-le')
    except UnicodeError:
        raise Withheld('CITATION_SPLIT_SURROGATE') from None


def fact_key(value):
    exact(value, ('subject', 'predicate', 'value'))
    for item in value.values():
        text(item, 256)
        require('|' not in item and '\n' not in item, 'FACT_INVALID')
    return value['subject'], value['predicate'], value['value']


def reject_constant(_):
    raise Withheld('NONFINITE_JSON')


def unique_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'DUPLICATE_JSON_KEY')
        result[key] = value
    return result


def load_json(path):
    with Path(path).open('rb') as handle:
        raw = handle.read(MAX_FILE_BYTES + 1)
    require(0 < len(raw) <= MAX_FILE_BYTES, 'FILE_BOUND')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=unique_pairs,
                          parse_constant=reject_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise Withheld('JSON_INVALID') from None


def load_suite(root, split):
    require(split in ('development', 'heldout'), 'SPLIT_INVALID')
    root = Path(root)
    manifest = load_json(root / 'manifest.json')
    exact(manifest, ('schema', 'suiteVersion', 'files'))
    require(manifest['schema'] == 'synthetic-rag-suite-manifest/1', 'SUITE_SCHEMA')
    require(manifest['suiteVersion'] == 'synthetic-rag-quality/2', 'SUITE_VERSION')
    exact(manifest['files'], ('corpus.json', 'tasks.development.json', 'gold.development.json',
                              'tasks.heldout.json', 'gold.heldout.json'))
    needed = ('corpus.json', f'tasks.{split}.json', f'gold.{split}.json')
    for name in needed:
        require(name in manifest['files'], 'SUITE_PIN_MISSING')
        digest(manifest['files'][name])
        with (root / name).open('rb') as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        require(len(raw) <= MAX_FILE_BYTES and hashlib.sha256(raw).hexdigest() ==
                manifest['files'][name], 'SUITE_PIN_CHANGED')
    corpus = load_json(root / 'corpus.json')
    exact(corpus, ('schema', 'synthetic', 'version', 'documents'))
    require(corpus['schema'] == 'synthetic-rag-corpus/1' and corpus['synthetic'] is True
            and corpus['version'] == 'synthetic-rag-quality/2', 'SYNTHETIC_SUITE_REQUIRED')
    require(type(corpus['documents']) is list and 1 <= len(corpus['documents']) <= MAX_DOCUMENTS,
            'DOCUMENT_BOUND')
    documents = {}
    for doc in corpus['documents']:
        exact(doc, ('id', 'tenantId', 'projectId', 'text', 'textSha256'))
        for key in ('id', 'tenantId', 'projectId'):
            identifier(doc[key])
        text(doc['text'], 32768)
        digest(doc['textSha256'])
        require(doc['textSha256'] == sha256(doc['text']) and doc['id'] not in documents,
                'DOCUMENT_PROVENANCE_INVALID')
        documents[doc['id']] = doc
    task_file = load_json(root / f'tasks.{split}.json')
    exact(task_file, ('schema', 'suiteVersion', 'split', 'tasks'))
    require(task_file['schema'] == 'synthetic-rag-tasks/1' and task_file['suiteVersion'] ==
            manifest['suiteVersion'] and task_file['split'] == split, 'TASK_VERSION')
    require(type(task_file['tasks']) is list and 1 <= len(task_file['tasks']) <= MAX_TASKS,
            'TASK_BOUND')
    tasks = {}
    for task in task_file['tasks']:
        exact(task, ('id', 'family', 'query', 'scope', 'subject', 'predicates', 'limit'))
        identifier(task['id']); identifier(task['family']); text(task['query'])
        exact(task['scope'], ('tenantId', 'projectId'))
        for value in task['scope'].values(): identifier(value)
        text(task['subject'], 128); integer(task['limit'], 1, 10)
        require(type(task['predicates']) is list and 1 <= len(task['predicates']) <= 4,
                'PREDICATE_BOUND')
        for predicate in task['predicates']: text(predicate, 128)
        require(len(set(task['predicates'])) == len(task['predicates']) and task['id'] not in tasks,
                'TASK_DUPLICATE')
        tasks[task['id']] = task
    gold_file = load_json(root / f'gold.{split}.json')
    exact(gold_file, ('schema', 'suiteVersion', 'split', 'judgments'))
    require(gold_file['schema'] == 'synthetic-rag-judgments/1' and gold_file['suiteVersion'] ==
            manifest['suiteVersion'] and gold_file['split'] == split, 'GOLD_VERSION')
    require(type(gold_file['judgments']) is list and len(gold_file['judgments']) == len(tasks),
            'GOLD_BOUND')
    judgments = {}
    for gold in gold_file['judgments']:
        exact(gold, ('taskId', 'answerable', 'abstentionReason', 'expectedFacts',
                     'admissibleFacts', 'relevance'))
        identifier(gold['taskId'])
        require(gold['taskId'] in tasks and gold['taskId'] not in judgments, 'GOLD_TASK_MISMATCH')
        require(type(gold['answerable']) is bool, 'GOLD_ANSWERABILITY_INVALID')
        require(gold['abstentionReason'] in ('not_applicable', 'insufficient_evidence',
                                            'ambiguous_evidence'), 'REASON_INVALID')
        require((gold['abstentionReason'] == 'not_applicable') == gold['answerable'],
                'GOLD_REASON_INVALID')
        require(type(gold['expectedFacts']) is list and len(gold['expectedFacts']) <= 4,
                'GOLD_FACT_BOUND')
        expected = [fact_key(fact) for fact in gold['expectedFacts']]
        require(len(expected) == len(set(expected)) and bool(expected) == gold['answerable'],
                'GOLD_EXPECTED_INVALID')
        require(type(gold['admissibleFacts']) is list and len(gold['admissibleFacts']) <= 16,
                'GOLD_FACT_BOUND')
        keys = set()
        task = tasks[gold['taskId']]
        for fact in gold['admissibleFacts']:
            exact(fact, ('subject', 'predicate', 'value', 'supports'))
            key = fact_key({name: fact[name] for name in ('subject', 'predicate', 'value')})
            require(key not in keys and key[0] == task['subject'] and key[1] in task['predicates'],
                    'GOLD_FACT_INVALID')
            keys.add(key)
            require(type(fact['supports']) is list and 1 <= len(fact['supports']) <= 8,
                    'GOLD_SUPPORT_BOUND')
            for support in fact['supports']:
                exact(support, ('documentId', 'startUtf16', 'endUtf16'))
                identifier(support['documentId'])
                require(support['documentId'] in documents, 'GOLD_SOURCE_UNKNOWN')
                doc = documents[support['documentId']]
                require(all(doc[name] == task['scope'][name] for name in task['scope']),
                        'GOLD_FOREIGN_SOURCE')
                require(utf16_slice(doc['text'], support['startUtf16'], support['endUtf16']) ==
                        ' | '.join(key), 'GOLD_SUPPORT_TEXT_INVALID')
        require(set(expected) <= keys, 'GOLD_EXPECTED_UNSUPPORTED')
        require(type(gold['relevance']) is dict and len(gold['relevance']) <= MAX_DOCUMENTS,
                'GOLD_RELEVANCE_INVALID')
        for doc_id, grade in gold['relevance'].items():
            require(doc_id in documents, 'GOLD_SOURCE_UNKNOWN'); integer(grade, 0, 3)
            require(all(documents[doc_id][name] == task['scope'][name] for name in task['scope']),
                    'GOLD_FOREIGN_SOURCE')
        judgments[gold['taskId']] = gold
    return {'version': manifest['suiteVersion'], 'split': split, 'documents': documents,
            'tasks': tasks, 'judgments': judgments,
            'manifestSha256': hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest(),
            'filePins': {name: manifest['files'][name] for name in needed}}
