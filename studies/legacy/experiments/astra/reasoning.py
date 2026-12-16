"""Development-only diagnostic on restored Pi. Offline analysis is the default."""
import hashlib,json,statistics,subprocess,sys
from ground import A,E,D,predict
from report import read,pair,dump,p95
def load(name):return json.loads((E/(name+'.json')).read_text())
def check_budget():
    before=load('transfer')
    assert before['all_calls']+52+5<=1200
    assert before['all_decode_bound']+52*640+5*512<=80000
    return before
def run():
    check_budget()
    subprocess.run([sys.executable,D/'router.py'],check=True,stdout=subprocess.DEVNULL)
    b=(A/'dev.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==load('splits')['dev']['sha256']
    records=json.loads(b)
    assert len(records)==52
    with (E/'router-high.jsonl').open('x') as out:
        for item in records:
            z=predict(item,'high',True)
            print(json.dumps(z),file=out,flush=True)
            if 'finish' not in z:raise RuntimeError('transport')
def analyze():
    before=check_budget()
    a=read(E/'router-dev.jsonl');b=read(E/'router-high.jsonl')
    assert len(a)==len(b)==52
    assert all(z['diagnostic']=='high' for z in b)
    r=pair(a,b)
    bench=[]
    for label,items in [('off',a),('high',b)]:
        z=pair(a,items)
        bench.append(dict(name=label,metrics={'hits / 52':z['hits'],'text / 26':z['text'],'icons / 26':z['icons'],
                'median ms':z['median_ms'],'p95 ms':z['p95_ms'],'elapsed s':z['total_s'],
                'invalid':z['invalid'],'truncated':sum(x['finish']=='length' for x in items),
                'decoded tokens':sum(x['usage']['completion_tokens'] for x in items),
                'reasoning tokens':sum(x['usage']['completion_tokens_details']['reasoning_tokens'] for x in items)}))
    diagnostic={z['id']:z for z in read(E/'router-diag.jsonl') if z['diagnostic']=='high'}
    fixed=sum(z['hit'] for z in b if z['id'] in diagnostic)
    result=dict(bench=bench,paired=r,selected_hits=fixed,
                all_calls_before_intents=before['all_calls']+52,
                all_decode_before_intents=before['all_decode_bound']+bench[1]['metrics']['decoded tokens'])
    dump('reasoning.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['run']:run()
    analyze()
