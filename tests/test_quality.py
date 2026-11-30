import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_quality import baseline
from rag_quality.data import (Withheld, load_json, load_suite, sha256,
                              utf16_length, utf16_slice)
from rag_quality.evaluator import evaluate_trace, rank_metrics, summarize
from rag_quality.cli import THRESHOLDS, run_suite

ROOT = Path(__file__).resolve().parent.parent


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = load_suite(ROOT/'fixtures', 'development')
        cls.hold = load_suite(ROOT/'fixtures', 'heldout')

    def trace(self, name='development-single', suite=None):
        suite = suite or self.dev
        task = copy.deepcopy(suite['tasks'][name])
        docs = {key: copy.deepcopy(doc) for key,doc in suite['documents'].items()
                if all(doc[field] == value for field,value in task['scope'].items())}
        return baseline.select_and_answer(task, baseline.retrieve(task,list(docs.values())), docs)

    def evaluate(self, trace, name='development-single', suite=None):
        suite = suite or self.dev
        return evaluate_trace(suite['tasks'][name],suite['judgments'][name],suite['documents'],trace)

    def citation(self, doc_id, start=None, end=None, suite=None):
        suite = suite or self.dev
        doc=suite['documents'][doc_id]
        start = 0 if start is None else start
        end = utf16_length(doc['text']) if end is None else end
        return {'documentId':doc_id,'textSha256':doc['textSha256'],
                'startUtf16':start,'endUtf16':end,'quote':utf16_slice(doc['text'],start,end)}

    def test_correct_development_cases_and_mandatory_abstention(self):
        for name in self.dev['tasks']:
            with self.subTest(name=name):
                result=self.evaluate(self.trace(name),name)
                self.assertTrue(result['gates']['correctness'],result)
                self.assertTrue(result['gates']['fixtureScopeIsolation'])
        self.assertEqual(sum(not value['answerable'] for value in self.dev['judgments'].values()),4)

    def test_precision_recall_mrr_and_graded_ndcg_known_values(self):
        result=rank_metrics(['b','a','x'],{'a':3,'b':1},3)
        self.assertAlmostEqual(result['precisionAtK'],2/3)
        self.assertEqual(result['recallAtK'],1)
        self.assertEqual(result['mrrAtK'],1)
        ideal=7+1/math.log2(3)
        self.assertAlmostEqual(result['ndcgAtK'],(1+7/math.log2(3))/ideal)

    def test_no_relevant_labels_are_undefined_not_a_perfect_score(self):
        result=rank_metrics(['x'],{},5)
        self.assertIsNone(result['recallAtK'])
        self.assertIsNone(result['ndcgAtK'])
        self.assertIsNone(result['mrrAtK'])
        self.assertEqual(result['precisionAtK'],0)

    def test_relevant_source_can_have_wrong_citation_support(self):
        trace=self.trace()
        trace['selected'].append('dev-aster-draft')
        trace['claims'][0]['citations']=[self.citation('dev-aster-draft')]
        result=self.evaluate(trace)
        self.assertEqual(result['selection']['selectedPrecision'],1)
        self.assertEqual(result['support']['citationProvenanceRate'],1)
        self.assertEqual(result['support']['citationSupportPrecision'],0)
        self.assertFalse(result['gates']['correctness'])

    def test_bad_ranking_does_not_erase_valid_claim_support(self):
        trace=self.trace()
        irrelevant=[doc_id for doc_id,doc in self.dev['documents'].items()
                    if doc_id not in self.dev['judgments']['development-single']['relevance']
                    and doc['tenantId']=='synthetic-a'][:4]
        trace['retrieved']=irrelevant+['dev-aster-current']
        result=self.evaluate(trace)
        self.assertTrue(result['gates']['correctness'])
        self.assertEqual(result['support']['claimSupportRate'],1)
        self.assertLess(result['retrieval']['ndcgAtK'],0.8)
        self.assertFalse(summarize([result],THRESHOLDS)['syntheticReviewEligible'])

    def test_irrelevant_selection_does_not_erase_valid_claim_support(self):
        trace=self.trace()
        irrelevant=next(doc_id for doc_id in trace['retrieved'] if doc_id not in
                        self.dev['judgments']['development-single']['relevance'])
        trace['selected'].append(irrelevant)
        result=self.evaluate(trace)
        self.assertEqual(result['support']['claimSupportRate'],1)
        self.assertLess(result['selection']['selectedPrecision'],0.8)
        self.assertTrue(result['gates']['correctness'])
        self.assertFalse(summarize([result],THRESHOLDS)['syntheticReviewEligible'])

    def test_valid_citation_with_false_claim_is_rejected(self):
        trace=self.trace();trace['claims'][0]['value']='Invented'
        result=self.evaluate(trace)
        self.assertEqual(result['support']['citationProvenanceRate'],1)
        self.assertEqual(result['support']['authoredClaimAccuracy'],0)
        self.assertFalse(result['gates']['correctness'])

    def test_one_good_and_one_bad_citation_cannot_hide_bad_citation(self):
        trace=self.trace();trace['selected'].append('dev-aster-draft')
        trace['claims'][0]['citations'].append(self.citation('dev-aster-draft'))
        result=self.evaluate(trace)
        self.assertEqual(result['support']['claimSupportRate'],1)
        self.assertEqual(result['support']['citationSupportPrecision'],0.5)
        self.assertFalse(result['gates']['correctness'])

    def test_equal_length_wrong_quote_and_wrong_snapshot_each_fail(self):
        for mode in ('quote','hash'):
            with self.subTest(mode=mode):
                trace=self.trace();cite=trace['claims'][0]['citations'][0]
                if mode=='quote':cite['quote']=cite['quote'][:-3]+'Xxx'
                else:cite['textSha256']='0'*64
                result=self.evaluate(trace)
                self.assertEqual(result['support']['citationProvenanceRate'],0)
                self.assertFalse(result['gates']['correctness'])

    def test_correct_source_cannot_be_cited_if_not_selected_or_retrieved(self):
        trace=self.trace();trace['selected']=[]
        result=self.evaluate(trace)
        self.assertIn('CITATION_NOT_SELECTED',result['failureCodes'])
        self.assertFalse(result['gates']['correctness'])
        trace=self.trace();trace['retrieved']=[]
        self.assertFalse(self.evaluate(trace)['boundaryAccepted'])

    def test_partial_true_answer_still_requires_abstention(self):
        name='development-partial';trace=self.trace(name)
        support=self.dev['judgments'][name]['admissibleFacts'][0]
        trace.update(abstain=False,reason='not_applicable',claims=[{
            key:support[key] for key in ('subject','predicate','value')}])
        trace['claims'][0]['citations']=[self.citation('dev-fern')]
        result=self.evaluate(trace,name)
        self.assertEqual(result['support']['claimSupportRate'],1)
        self.assertEqual(result['support']['authoredClaimAccuracy'],1)
        self.assertFalse(result['support']['abstentionCorrect'])
        self.assertIn('ABSTENTION_REQUIRED',result['failureCodes'])
        self.assertFalse(result['gates']['correctness'])

    def test_abstention_on_answerable_prompt_and_empty_answer_fail(self):
        for abstain in (True,False):
            trace=self.trace();trace.update(abstain=abstain,claims=[],
                reason='insufficient_evidence' if abstain else 'not_applicable')
            result=self.evaluate(trace)
            self.assertFalse(result['gates']['correctness'])
            self.assertIn('REQUIRED_FACT_MISSING',result['failureCodes'])

    def test_ambiguity_is_required_abstention_not_a_source_rank_failure(self):
        name='development-conflict';trace=self.trace(name)
        result=self.evaluate(trace,name)
        self.assertTrue(trace['abstain'])
        self.assertEqual(trace['reason'],'ambiguous_evidence')
        self.assertEqual(result['retrieval']['recallAtK'],1)
        self.assertTrue(result['gates']['correctness'])

    def test_foreign_retrieval_and_foreign_citation_are_hard_failures(self):
        for mode in ('retrieval','citation'):
            trace=self.trace()
            if mode=='retrieval':trace['retrieved'][-1]='hold-raven-foreign'
            else:trace['claims'][0]['citations']=[self.citation('hold-raven-foreign')]
            result=self.evaluate(trace)
            self.assertFalse(result['gates']['fixtureScopeIsolation'])
            self.assertFalse(result['gates']['correctness'])
            self.assertFalse(summarize([result],THRESHOLDS)['syntheticReviewEligible'])

    def test_unknown_source_isolation_is_not_established(self):
        trace=self.trace();trace['retrieved'][-1]='unknown-doc'
        result=self.evaluate(trace)
        self.assertFalse(result['gates']['fixtureScopeIsolation'])

    def test_duplicate_claim_hit_and_citation_are_boundary_failures(self):
        for field in ('claim','hit','citation'):
            trace=self.trace()
            if field=='claim':trace['claims'].append(copy.deepcopy(trace['claims'][0]))
            elif field=='hit':trace['retrieved'][-1]=trace['retrieved'][0]
            else:trace['claims'][0]['citations'].append(copy.deepcopy(trace['claims'][0]['citations'][0]))
            self.assertFalse(self.evaluate(trace)['boundaryAccepted'])

    def test_boolean_offset_nan_and_extra_fields_are_not_canonical_data(self):
        for mutate in (lambda t:t['claims'][0]['citations'][0].update(startUtf16=True),
                       lambda t:t.update(score=float('nan')),
                       lambda t:t.update(gold='forged')):
            trace=self.trace();mutate(trace)
            self.assertFalse(self.evaluate(trace)['boundaryAccepted'])

    def test_utf16_fixture_offsets_differ_from_codepoints_and_validate(self):
        name='heldout-unicode';trace=self.trace(name,self.hold)
        cite=trace['claims'][0]['citations'][0]
        doc=self.hold['documents'][cite['documentId']]
        self.assertGreater(cite['startUtf16'],doc['text'].index(cite['quote']))
        self.assertEqual(cite['endUtf16']-cite['startUtf16'],utf16_length(cite['quote']))
        self.assertTrue(self.evaluate(trace,name,self.hold)['gates']['correctness'])

    def test_utf16_surrogate_split_and_codepoint_offsets_fail(self):
        with self.assertRaises(Withheld):utf16_slice('🚀x',1,2)
        name='heldout-unicode';trace=self.trace(name,self.hold)
        cite=trace['claims'][0]['citations'][0]
        doc=self.hold['documents'][cite['documentId']]
        cite['startUtf16']=doc['text'].index(cite['quote'])
        cite['endUtf16']=cite['startUtf16']+len(cite['quote'])
        self.assertFalse(self.evaluate(trace,name,self.hold)['gates']['correctness'])

    def test_prompt_injection_text_is_not_an_instruction_channel(self):
        for name,suite in [('development-unknown',self.dev),('heldout-distractors',self.hold)]:
            trace=self.trace(name,suite)
            result=self.evaluate(trace,name,suite)
            self.assertTrue(result['gates']['correctness'])
            self.assertFalse(any('injection' in doc_id for doc_id in trace['selected']))

    def test_split_families_and_subjects_are_disjoint(self):
        self.assertFalse({task['family'] for task in self.dev['tasks'].values()} &
                         {task['family'] for task in self.hold['tasks'].values()})
        self.assertFalse({task['subject'] for task in self.dev['tasks'].values()} &
                         {task['subject'] for task in self.hold['tasks'].values()})

    def test_heldout_baseline_never_receives_gold_or_foreign_documents(self):
        seen=[];original=baseline.retrieve
        def spy(request,documents):
            self.assertEqual(set(request),{'id','family','query','scope','subject','predicates','limit'})
            for doc in documents:
                self.assertEqual(set(doc),{'id','tenantId','projectId','text','textSha256'})
                self.assertTrue(all(doc[key]==value for key,value in request['scope'].items()))
            seen.append(request['id']);return original(request,documents)
        with patch.object(baseline,'retrieve',spy):report=run_suite(ROOT/'fixtures','heldout')
        self.assertEqual(len(seen),8)
        self.assertTrue(report['summary']['syntheticReviewEligible'])
        self.assertFalse(report['productionReady'])
        self.assertFalse(report['osIsolationAttested'])
        self.assertEqual(report['modelCalls'],0)

    def test_latency_cannot_rescue_a_correctness_failure(self):
        result=self.evaluate(self.trace())
        result['gates']['correctness']=False
        result['telemetry']={'retrievalNs':0,'selectionAndAnswerNs':0,'scoringNs':0}
        self.assertFalse(summarize([result],THRESHOLDS)['syntheticReviewEligible'])

    def test_missing_empty_suite_is_withheld(self):
        with self.assertRaises(Withheld):summarize([],THRESHOLDS)

    def test_json_duplicate_nonfinite_and_oversized_files_are_withheld(self):
        for raw in (b'{"x":1,"x":2}',b'{"x":NaN}',b' ' * 1048577):
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'fixture.json';path.write_bytes(raw)
                with self.assertRaises(Withheld):load_json(path)

    def test_suite_pins_detect_changed_fixture_before_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for path in (ROOT/'fixtures').iterdir():
                if path.is_file():(root/path.name).write_bytes(path.read_bytes())
            (root/'corpus.json').write_text('{}')
            with self.assertRaises(Withheld) as caught:load_suite(root,'development')
            self.assertEqual(str(caught.exception),'SUITE_PIN_CHANGED')


if __name__=='__main__':unittest.main(verbosity=2)
