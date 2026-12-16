"""Small frozen capability sentinels. No execution of model-generated code."""
from ground import *
def check(arm):
    tests=[
    ('coding','Which Python expression returns the last three entries of list a? A a[3:] B a[-3:] C a[:-3]','B'),
    ('coding','Which SQL test matches missing values? A x = NULL B x == None C x IS NULL','C'),
    ('language','Which is the Spanish translation of open the door? A Abre la puerta B Cierra la puerta C Abre la cuenta','A'),
    ('tool','To inspect a potentially stale result before overwriting a document, what comes first? A save B inspect C type','B'),
    ('reasoning','A six-digit code starts at 125934. Rotate its last two digits to the front twice. A 593412 B 341259 C 591234','A'),
    ('high','A sealed box has 4 green and 5 red marbles. Drawing 2 without replacement, what is the probability both have the same color? A 5/9 B 4/9 C 1/2','B')]
    with (E/(arm+'-text.jsonl')).open('x') as f:
        for kind,task,answer in tests:
            high=kind=='high'
            q=dict(model=model,messages=[dict(role='user',content=task+' Respond with the single capital letter.')],reasoning_effort='high' if high else 'off',temperature=0,max_tokens=640 if high else 16)
            if high:q['reasoning_budget_tokens']=512
            t=time.monotonic();r=send(q);c=r['choices'][0];value=c['message'].get('content') or ''
            print(json.dumps(dict(kind=kind,actual=value,expected=answer,passed=c['finish_reason']=='stop' and value.strip()==answer,usage=r['usage'],ms=round(1000*(time.monotonic()-t),2))),file=f,flush=True)
if __name__=='__main__':check(sys.argv[1])
