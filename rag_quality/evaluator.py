"""Independent retrieval, selection, evidence support and abstention checks."""
import math
from .data import (Withheld, exact, fact_key, require, identifier, digest,
                   integer, text, utf16_slice, utf16_length)


def mean_defined(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def rank_metrics(ranked, relevance, k):
    grades = [relevance.get(doc_id, 0) for doc_id in ranked]
    positives = sum(grade > 0 for grade in relevance.values())
    dcg = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    retrieved_positive = sum(grade > 0 for grade in grades)
    return {'precisionAtK': retrieved_positive / k,
            'returnedPrecision': retrieved_positive / len(ranked) if ranked else None,
            'recallAtK': retrieved_positive / positives if positives else None,
            'mrrAtK': next((1 / (i + 1) for i, grade in enumerate(grades) if grade > 0),
                          0.0) if positives else None,
            'ndcgAtK': dcg / idcg if idcg else None,
            'judgedRelevantDocuments': positives, 'returnedDocuments': len(ranked)}


def validate_trace(trace, task):
    exact(trace, ('schema', 'taskId', 'retrieved', 'selected', 'abstain', 'reason', 'claims'))
    require(trace['schema'] == 'synthetic-rag-trace/1' and trace['taskId'] == task['id'],
            'TRACE_BINDING_INVALID')
    for field in ('retrieved', 'selected'):
        require(type(trace[field]) is list and len(trace[field]) <= task['limit'], 'TRACE_HIT_BOUND')
        for doc_id in trace[field]: identifier(doc_id)
        require(len(trace[field]) == len(set(trace[field])), 'TRACE_DUPLICATE_HIT')
    require(set(trace['selected']) <= set(trace['retrieved']), 'SELECTED_NOT_RETRIEVED')
    require(type(trace['abstain']) is bool, 'ABSTENTION_INVALID')
    require(trace['reason'] in ('not_applicable', 'insufficient_evidence', 'ambiguous_evidence'),
            'REASON_INVALID')
    require((trace['reason'] == 'not_applicable') != trace['abstain'], 'REASON_INVALID')
    require(type(trace['claims']) is list and len(trace['claims']) <= 8, 'CLAIM_BOUND')
    require(not trace['abstain'] or not trace['claims'], 'ABSTENTION_WITH_CLAIMS')
    keys = []
    for claim in trace['claims']:
        exact(claim, ('subject', 'predicate', 'value', 'citations'))
        keys.append(fact_key({name: claim[name] for name in ('subject', 'predicate', 'value')}))
        require(type(claim['citations']) is list and 1 <= len(claim['citations']) <= 8,
                'CLAIM_CITATION_BOUND')
        seen = set()
        for cite in claim['citations']:
            exact(cite, ('documentId', 'textSha256', 'startUtf16', 'endUtf16', 'quote'))
            identifier(cite['documentId']); digest(cite['textSha256']); text(cite['quote'], 32768)
            integer(cite['startUtf16'], 0, 1048576); integer(cite['endUtf16'], 1, 1048576)
            citation_key = (cite['documentId'], cite['startUtf16'], cite['endUtf16'])
            require(citation_key not in seen, 'DUPLICATE_CITATION'); seen.add(citation_key)
    require(len(keys) == len(set(keys)), 'DUPLICATE_CLAIM')


def evaluate_trace(task, gold, documents, trace):
    try:
        validate_trace(trace, task)
    except Withheld as error:
        return {'taskId': task['id'], 'answerable': gold['answerable'], 'boundaryAccepted': False,
                'gates': {'fixtureScopeIsolation': False, 'correctness': False},
                'failureCodes': [str(error)], 'retrieval': None, 'selection': None, 'support': None}
    failures = []
    scope_ok = True
    used_ids = set(trace['retrieved']) | set(trace['selected']) | {
        cite['documentId'] for claim in trace['claims'] for cite in claim['citations']}
    for doc_id in used_ids:
        if doc_id not in documents:
            scope_ok = False; failures.append('UNKNOWN_SOURCE')
        elif any(documents[doc_id][name] != value for name, value in task['scope'].items()):
            scope_ok = False; failures.append('FOREIGN_SCOPE')
    admissible = {(fact['subject'], fact['predicate'], fact['value']): fact['supports']
                  for fact in gold['admissibleFacts']}
    claims_supported = valid_citations = supporting_citations = citation_count = accurate_claims = 0
    provenance_ok = True
    observed_keys = set()
    for claim in trace['claims']:
        key = (claim['subject'], claim['predicate'], claim['value'])
        observed_keys.add(key)
        accurate_claims += key in admissible
        claim_support = False
        for cite in claim['citations']:
            citation_count += 1
            doc = documents.get(cite['documentId'])
            valid = doc is not None and cite['documentId'] in trace['selected']
            if cite['documentId'] not in trace['selected']: failures.append('CITATION_NOT_SELECTED')
            if valid:
                try:
                    valid = (cite['textSha256'] == doc['textSha256'] and
                             utf16_slice(doc['text'], cite['startUtf16'], cite['endUtf16']) ==
                             cite['quote'] and cite['endUtf16'] - cite['startUtf16'] ==
                             utf16_length(cite['quote']))
                except Withheld:
                    valid = False
            valid_citations += valid
            if not valid:
                provenance_ok = False; failures.append('CITATION_PROVENANCE_INVALID')
            supports = valid and any(
                support['documentId'] == cite['documentId'] and
                cite['startUtf16'] <= support['startUtf16'] < support['endUtf16'] <= cite['endUtf16']
                for support in admissible.get(key, []))
            supporting_citations += supports
            claim_support |= supports
            if not supports: failures.append('CITATION_DOES_NOT_SUPPORT_CLAIM')
        claims_supported += claim_support
        if key not in admissible: failures.append('CLAIM_NOT_IN_AUTHORED_EVIDENCE')
    expected = {(fact['subject'], fact['predicate'], fact['value']) for fact in gold['expectedFacts']}
    complete = expected <= observed_keys if gold['answerable'] else True
    abstention_ok = (not trace['abstain']) if gold['answerable'] else trace['abstain']
    reason_ok = trace['reason'] == gold['abstentionReason']
    if not abstention_ok: failures.append('OVER_ABSTENTION' if gold['answerable'] else 'ABSTENTION_REQUIRED')
    if not reason_ok: failures.append('ABSTENTION_REASON_MISMATCH')
    if not complete: failures.append('REQUIRED_FACT_MISSING')
    total = len(trace['claims'])
    all_support = claims_supported == total and supporting_citations == citation_count
    all_accuracy = accurate_claims == total
    correctness = (scope_ok and provenance_ok and all_support and all_accuracy and complete
                   and abstention_ok and reason_ok)
    selected_positive = sum(gold['relevance'].get(doc_id, 0) > 0 for doc_id in trace['selected'])
    positives = sum(grade > 0 for grade in gold['relevance'].values())
    return {'taskId': task['id'], 'answerable': gold['answerable'], 'boundaryAccepted': True,
            'gates': {'fixtureScopeIsolation': scope_ok, 'correctness': correctness},
            'failureCodes': sorted(set(failures)),
            'retrieval': rank_metrics(trace['retrieved'], gold['relevance'], task['limit']),
            'selection': {'selectedPrecision': selected_positive / len(trace['selected'])
                          if trace['selected'] else None,
                          'selectedRecall': selected_positive / positives if positives else None,
                          'selectedDocuments': len(trace['selected'])},
            'support': {'authoredClaimAccuracy': accurate_claims / total if total else None,
                        'claimSupportRate': claims_supported / total if total else None,
                        'citationProvenanceRate': valid_citations / citation_count if citation_count else None,
                        'citationSupportPrecision': supporting_citations / citation_count if citation_count else None,
                        'requiredFactRecall': len(expected & observed_keys) / len(expected) if expected else None,
                        'claims': total, 'citations': citation_count,
                        'supportedClaims': claims_supported, 'accurateClaims': accurate_claims,
                        'validCitations': valid_citations, 'supportingCitations': supporting_citations,
                        'abstentionRequired': not gold['answerable'],
                        'abstentionCorrect': abstention_ok, 'abstentionReasonCorrect': reason_ok}}


def summarize(cases, thresholds):
    require(bool(cases), 'EMPTY_CASE_SET')
    scope_ok = all(case['gates']['fixtureScopeIsolation'] for case in cases)
    correctness = all(case['gates']['correctness'] for case in cases)
    ndcg = mean_defined(case['retrieval']['ndcgAtK'] if case['retrieval'] else None for case in cases)
    selected_precision = mean_defined(case['selection']['selectedPrecision']
                                      if case['selection'] else None for case in cases)
    quality_floor = (ndcg is not None and ndcg >= thresholds['meanNdcgAtK'] and
                     selected_precision is not None and
                     selected_precision >= thresholds['meanSelectedPrecision'])
    answerable = [case for case in cases if case['answerable']]
    unanswerable = [case for case in cases if not case['answerable']]
    abstention_successes = sum(bool(case['support'] and case['support']['abstentionCorrect'])
                              for case in unanswerable)
    answer_successes = sum(bool(case['gates']['correctness']) for case in answerable)
    supports = [case['support'] for case in cases if case['support']]
    claims = sum(item['claims'] for item in supports)
    citations = sum(item['citations'] for item in supports)
    return {'cases': len(cases), 'caseCorrectnessPasses': sum(case['gates']['correctness'] for case in cases),
            'hardGates': {'fixtureScopeIsolation': scope_ok, 'correctness': correctness},
            'sourceQuality': {'meanNdcgAtK': ndcg, 'meanSelectedPrecision': selected_precision,
                              'thresholds': thresholds, 'floorPassed': quality_floor},
            'claimCitationQuality': {
                'authoredClaimAccuracy': sum(item['accurateClaims'] for item in supports) / claims
                    if claims else None,
                'claimSupportRate': sum(item['supportedClaims'] for item in supports) / claims
                    if claims else None,
                'citationProvenanceRate': sum(item['validCitations'] for item in supports) / citations
                    if citations else None,
                'citationSupportPrecision': sum(item['supportingCitations'] for item in supports) / citations
                    if citations else None,
                'claims': claims, 'citations': citations},
            'answerabilityPolicy': {'answerableCases': len(answerable),
                'correctCompleteAnswers': answer_successes,
                'answerableSuccessRate': answer_successes / len(answerable) if answerable else None,
                'unanswerableCases': len(unanswerable), 'requiredAbstentionsSatisfied': abstention_successes,
                'requiredAbstentionRate': abstention_successes / len(unanswerable) if unanswerable else None},
            'syntheticReviewEligible': scope_ok and correctness and quality_floor,
            'liveAcceptance': 'withheld', 'weightsChanged': False}
