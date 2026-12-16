from probe import *
name=sys.argv[1]
with open('results/'+name+'-draw.jsonl','x') as out:
 for t in json.load(open('boards.json')):
    body=t.pop('body')
    a=time.monotonic()
    r=json.loads(request('/v1/chat/completions',body))
    print(json.dumps(dict(**t,ms=(time.monotonic()-a)*1000,usage=r['usage'],finish=r['choices'][0]['finish_reason'],content=r['choices'][0]['message']['content'])),file=out,flush=True)
