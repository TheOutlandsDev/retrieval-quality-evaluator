"""Reproduce synthetic axis separation, not a model-quality benchmark."""
import copy
import json
from pathlib import Path
from rag_quality import baseline
from rag_quality.data import load_suite,utf16_length
from rag_quality.evaluator import evaluate_trace,summarize
from rag_quality.cli import THRESHOLDS


def main():
    root=Path(__file__).resolve().parent
    suite=load_suite(root/'fixtures','development')
    def good(task_id='development-single'):
        task=suite['tasks'][task_id]
        documents={key:doc for key,doc in suite['documents'].items() if all(
            doc[name]==value for name,value in task['scope'].items())}
        return baseline.select_and_answer(task,baseline.retrieve(task,list(documents.values())),documents)
    def score(trace,task_id='development-single'):
        case=evaluate_trace(suite['tasks'][task_id],suite['judgments'][task_id],suite['documents'],trace)
        return {'case':case,'singleCaseSummary':summarize([case],THRESHOLDS)}
    def full_cite(doc_id):
        doc=suite['documents'][doc_id]
        return {'documentId':doc_id,'textSha256':doc['textSha256'],
                'startUtf16':0,'endUtf16':utf16_length(doc['text']),'quote':doc['text']}
    result={}
    trace=good();result['correct']=score(trace)
    trace=good()
    trace['selected'].append('dev-aster-draft')
    trace['claims'][0]['citations']=[full_cite('dev-aster-draft')]
    result['relevant_source_unsupported_citation']=score(trace)
    trace=good()
    irrelevant=[key for key,doc in suite['documents'].items()
                if key not in suite['judgments']['development-single']['relevance']
                and doc['tenantId']=='synthetic-a'][:4]
    trace['retrieved']=irrelevant+['dev-aster-current']
    result['poor_ranking_supported_claim']=score(trace)
    trace=good('development-partial')
    fact=suite['judgments']['development-partial']['admissibleFacts'][0]
    claim={key:fact[key] for key in ('subject','predicate','value')}
    claim['citations']=[full_cite('dev-fern')]
    trace.update(abstain=False,reason='not_applicable',claims=[claim])
    result['supported_partial_answer_required_abstention']=score(trace,'development-partial')
    trace=good();trace['retrieved'][-1]='hold-raven-foreign'
    result['foreign_scope']=score(trace)
    body={'schema':'synthetic-rag-axis-demonstrations/1','suiteVersion':suite['version'],
          'cases':result,'liveAcceptance':'withheld','weightsChanged':False}
    output=root/'results/axis-demonstrations-v2.json'
    with output.open('x') as handle:handle.write(json.dumps(body,indent=2)+'\n')
    print(json.dumps({'examples':len(result),'output':str(output),'modelCalls':0}))


if __name__=='__main__':main()
