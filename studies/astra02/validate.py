from causal import *
def compare():
    trials=json.load(open('run/causal.json'))['trials']
    audit={}
    for t in ['pi','base']:
        by={x['tag'][len(t):]:x for x in trials if x['tag'].startswith(t)}
        controls=['mixid','head8id','head11id','39mixid','39sharedid','39ffnid']+['route'+str(l)+t for l in [3,19,35,39]]
        for h in controls:
            assert read(t+h,'40.logits')==read(t,'40.logits')
        assert all(data(x['tag'])['usage']['prompt_tokens_details']['cached_tokens']==0 for x in by.values())
        audit[t]={}
        for key in ['','mix39','mixall','mixlate','h39_8','h39_11','group8_11','group7_9','group8_15','head8wrong','39mixwrong','39mixremove','39mixrandom','39mixmatched','shared39','39sharedremove','39sharedmatched','39sharedwrong','ffn39','39ffnremove','39ffnmatched','reweight','commonexpert','zero0']:
            trial=by[key]
            audit[t][key]=[round(trial['margin'],4),trial['answer']]
    Path('run/effects.json').write_text(json.dumps(audit,indent=2))
    print('identity and cache checks passed')
def validate_margins():
    for name in ('pi','base','picf','basecf'):
        c=data(name)['choices'][0]
        probs=c['logprobs']['content'][0]['top_logprobs']
        x=load(name,'40.logits','<f4')
        errors=[float(abs((x[p['id']]-x[probs[0]['id']])-(p['logprob']-probs[0]['logprob']))) for p in probs]
        print(name,max(errors))
        assert max(errors)<1e-4
if __name__=='__main__':compare();validate_margins()
