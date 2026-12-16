from ground import *
def run(name):
    labels=json.load((E/'scenes.json').open())
    tests=[
        ([0],'Between the red cube and blue sphere which is closer to this camera?',0),
        ([1],'Between the red cube and blue sphere which is closer to this camera?',1),
        ([0,1],'Which object hides part of the other in image one but is itself partly hidden in image two?',0),
        ([2,3],'One object moved. Which moved while the camera stayed fixed?',0),
        ([2,3],'Which object stayed fixed but was more hidden by another object in image two?',1)]
    # Verify controlled changes rather than infer labels from another model.
    a,b,c,d=[r['objects'] for r in labels]
    assert a[0]['depth']<a[2]['depth'] and b[0]['depth']>b[2]['depth']
    assert b[0]['visible']<a[0]['visible'] and b[2]['visible']>a[2]['visible']
    assert labels[2]['camera']==labels[3]['camera'] and c[0]['location']!=d[0]['location'] and c[2]['location']==d[2]['location'] and c[2]['visible']>d[2]['visible']
    with (E/(name+'-views.jsonl')).open('x') as f:
        for ix,q,label in tests:
            parts=[dict(type='text',text=q+' Answer red or blue, one word.')]
            for i in ix:
                raw=(A/f'scene{i}.png').read_bytes()
                assert hashlib.sha256(raw).hexdigest()==labels[i]['sha256']
                parts.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode())))
            body=dict(model=model,temperature=0,reasoning_effort='off',messages=[dict(role='user',content=parts)],max_tokens=16)
            t=time.monotonic();r=send(body)
            c=r['choices'][0]
            text=c['message']['content'].strip().lower().rstrip('.')
            expected=['red','blue'][label]
            print(json.dumps(dict(views=ix,actual=text,expected=expected,passed=c['finish_reason']=='stop' and text==expected,ms=round(1000*(time.monotonic()-t)),usage=r['usage'])),file=f,flush=True)
if __name__=='__main__':run(sys.argv[1])
