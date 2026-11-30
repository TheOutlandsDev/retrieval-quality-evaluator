"""Deterministic lexical/extractive baseline. No judgment/heldout oracle import."""
import re
from .data import FACT_LINE, utf16_length

VERSION = 'lexical-extractive-fixture/2'


def retrieve(request, documents):
    query_words = set(re.findall(r'\w+', request['query'].casefold()))
    def score(doc):
        words = set(re.findall(r'\w+', doc['text'].casefold()))
        subject_match = f"Subject: {request['subject']}\n" in doc['text']
        current = 'Status: current\n' in doc['text']
        return (len(query_words & words) + 20 * subject_match + 2 * (subject_match and current))
    eligible = [doc for doc in documents if all(
        doc[name] == value for name, value in request['scope'].items())]
    ranked = sorted(eligible, key=lambda doc: (-score(doc), doc['id']))
    return [doc['id'] for doc in ranked if score(doc) > 0][:request['limit']]


def select_and_answer(request, ranked, documents):
    # Only this structured synthetic grammar is recognized; arbitrary source instructions have no port.
    selected = [doc_id for doc_id in ranked if
                f"Subject: {request['subject']}\n" in documents[doc_id]['text'] and
                'Status: current\n' in documents[doc_id]['text']]
    facts = {}
    for doc_id in selected:
        doc = documents[doc_id]
        for match in FACT_LINE.finditer(doc['text']):
            subject, predicate, value = match.groups()
            if subject != request['subject'] or predicate not in request['predicates']:
                continue
            cite = {'documentId': doc_id, 'textSha256': doc['textSha256'],
                    'startUtf16': utf16_length(doc['text'][:match.start()]),
                    'endUtf16': utf16_length(doc['text'][:match.end()]), 'quote': match.group()}
            facts.setdefault(predicate, {}).setdefault(value, []).append(cite)
    ambiguous = any(len(facts.get(predicate, {})) > 1 for predicate in request['predicates'])
    missing = any(not facts.get(predicate) for predicate in request['predicates'])
    claims = []
    if not missing and not ambiguous:
        for predicate in request['predicates']:
            value, citations = next(iter(facts[predicate].items()))
            claims.append({'subject': request['subject'], 'predicate': predicate,
                           'value': value, 'citations': citations})
    abstain = missing or ambiguous
    return {'schema': 'synthetic-rag-trace/1', 'taskId': request['id'], 'retrieved': ranked,
            'selected': selected, 'abstain': abstain,
            'reason': 'ambiguous_evidence' if ambiguous else
                      'insufficient_evidence' if missing else 'not_applicable', 'claims': claims}
