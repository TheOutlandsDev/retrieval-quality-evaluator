import contextlib
import copy
import io
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_quality import baseline
from rag_quality.cli import ROOT, main, run_suite
from rag_quality.data import Withheld, load_suite


class CliContractTests(unittest.TestCase):
    def envelope(self):
        suite=load_suite(ROOT/'fixtures','development')
        traces={}
        for task_id,task in suite['tasks'].items():
            docs={key:doc for key,doc in suite['documents'].items()
                  if all(doc[field]==value for field,value in task['scope'].items())}
            traces[task_id]=baseline.select_and_answer(
                task,baseline.retrieve(task,list(docs.values())),docs)
        return {'schema':'captured-synthetic-traces/1','suiteVersion':suite['version'],
                'split':'development','traces':traces}

    def command(self,args):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):code=main(args)
        return code,json.loads(out.getvalue())

    def test_good_captured_fixture_has_no_fabric_or_native_admission(self):
        report=run_suite(ROOT/'fixtures','development',self.envelope())
        self.assertTrue(report['summary']['syntheticReviewEligible'])
        self.assertFalse(report['nativeReceiptAdmission'])
        self.assertFalse(report['productionReady'])
        self.assertEqual(report['fabricContractMapping'],'withheld_pending_parent_contract')
        for case in report['cases']:
            self.assertIsNone(case['telemetry']['retrievalNs'])
            self.assertEqual(case['telemetry']['origin'],'candidate_latency_not_observed')

    def test_bad_claim_fixture_exits_two_with_correctness_gate_failed(self):
        traces=self.envelope()
        traces['traces']['development-single']['claims'][0]['value']='Invented'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trace.json';path.write_text(json.dumps(traces))
            code,result=self.command(['--traces',str(path)])
        self.assertEqual(code,2)
        self.assertFalse(result['summary']['hardGates']['correctness'])
        self.assertTrue(result['summary']['hardGates']['fixtureScopeIsolation'])

    def test_foreign_fixture_exits_two_with_isolation_gate_failed(self):
        traces=self.envelope()
        traces['traces']['development-single']['retrieved'][-1]='hold-raven-foreign'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trace.json';path.write_text(json.dumps(traces))
            code,result=self.command(['--traces',str(path)])
        self.assertEqual(code,2)
        self.assertFalse(result['summary']['hardGates']['fixtureScopeIsolation'])

    def test_wrong_split_or_missing_task_is_withheld_not_an_inflated_score(self):
        for mode in ('split','missing'):
            traces=self.envelope()
            if mode=='split':traces['split']='heldout'
            else:del traces['traces']['development-single']
            with self.subTest(mode=mode),self.assertRaises(Withheld):
                run_suite(ROOT/'fixtures','development',traces)

    def test_output_existing_file_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'result.json';path.write_bytes(b'preserve-this')
            code,result=self.command(['--output',str(path)])
            self.assertEqual(code,3)
            self.assertEqual(path.read_bytes(),b'preserve-this')
            self.assertEqual(result['code'],'LOCAL_IO_WITHHELD')

    def test_main_output_is_bounded_exclusive_and_has_separate_telemetry(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'result.json'
            code,_=self.command(['--output',str(path)])
            report=json.loads(path.read_bytes())
            self.assertEqual(code,0)
            self.assertLess(len(path.read_bytes()),1048576)
            self.assertFalse(report['telemetryAffectsQualityGates'])
            self.assertGreaterEqual(report['resourceTelemetry']['userCpuSecondsDelta'],0)
            self.assertEqual(report['summary']['answerabilityPolicy']['requiredAbstentionsSatisfied'],4)

    def test_returned_raw_values_and_foreign_content_are_not_in_score_report(self):
        traces=self.envelope();secret_like='SYNTHETIC_UNSUPPORTED_SENTINEL_123'
        traces['traces']['development-single']['claims'][0]['value']=secret_like
        report=run_suite(ROOT/'fixtures','development',traces)
        self.assertNotIn(secret_like,json.dumps(report))
        self.assertIn('CLAIM_NOT_IN_AUTHORED_EVIDENCE',report['cases'][0]['failureCodes'])

    def test_self_repinned_changed_suite_is_rejected_by_trusted_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for path in (ROOT/'fixtures').iterdir():
                if path.is_file():(root/path.name).write_bytes(path.read_bytes())
            corpus=json.loads((root/'corpus.json').read_bytes())
            corpus['documents'][0]['text']+='\nAltered synthetic fixture.\n'
            corpus['documents'][0]['textSha256']=hashlib.sha256(
                corpus['documents'][0]['text'].encode()).hexdigest()
            raw=json.dumps(corpus).encode();(root/'corpus.json').write_bytes(raw)
            manifest=json.loads((root/'manifest.json').read_bytes())
            manifest['files']['corpus.json']=hashlib.sha256(raw).hexdigest()
            (root/'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(load_suite(root,'development')['version'],'synthetic-rag-quality/2')
            with self.assertRaises(Withheld) as caught:run_suite(root,'development')
            self.assertEqual(str(caught.exception),'APPROVED_SUITE_PIN_CHANGED')

    def test_changed_candidate_source_is_rejected_before_candidate_call(self):
        original=Path.read_bytes
        def read(path):
            value=original(path)
            return value+b'\n# altered fixture bytes\n' if path==ROOT/'rag_quality/baseline.py' else value
        with patch.object(Path,'read_bytes',read),self.assertRaises(Withheld) as caught:
            run_suite(ROOT/'fixtures','development')
        self.assertEqual(str(caught.exception),'CANDIDATE_PIN_CHANGED')


if __name__=='__main__':unittest.main(verbosity=2)
