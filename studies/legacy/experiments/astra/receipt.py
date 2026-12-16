"""Compact operating receipt. No networking, model access or private task content."""
from pathlib import Path
import json
from report import E,dump
def data(name):return json.loads((E/(name+'.json')).read_text())
def main():
    high=data('reasoning')
    intents=(E/'intents.log').read_text()
    tools=[json.loads(x.split(' -> ',1)[1])['action'] for x in intents.splitlines() if ' -> {' in x]
    assert tools==['mute_self','mute_self','stop_listening','guard_media','resume_listening']
    assert 'test result: ok. 1 passed; 0 failed;' in intents
    ready=data('ready')
    assert ready['state']=='ready' and ready['active']==data('handback')['active']
    assert ready['pi']['status']['value']=='loaded'
    calls=high['all_calls_before_intents']+len(tools)
    token_bound=high['all_decode_before_intents']+512*len(tools)
    assert calls<=1200 and token_bound<=80000
    x=data('transfer')
    s=data('summary')['native']
    drawing=[dict(name='Native pen / '+str(s['pairs']),before=s['totals']['normalized'],after=s['totals']['pixels'],better='higher'),
             dict(name='Chrome / '+str(x['overall']['pairs']),before=x['overall']['normalized'],after=x['overall']['pixels'],better='higher')]
    dump('receipt.json',dict(calls=calls,decode_bound=token_bound,tool_choices=len(tools),state=ready['state'],model=ready['active'],drawing=drawing))
if __name__=='__main__':main()
