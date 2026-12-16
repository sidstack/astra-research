"""Syntax-only action interfaces. No access to app code, state, or goals."""
import json,re
def setup(data,mode):
    if mode=='schema':
        data['system']=('You operate a desktop using screenshots. Return exactly one JSON action each turn. '
            'Set action to "click" with x and y as integers from 0 to 1000 relative to the whole image, '
            'origin top left, x right, y down. Set action to "done" with x and y both 0 when the requested '
            'work has been saved. Check what changed before continuing.')
        schema=dict(type='object',properties=dict(action=dict(type='string',enum=['click','done']),x=dict(type='integer'),y=dict(type='integer')),
            required=['action','x','y'],additionalProperties=False)
        data['response_format']=dict(type='json_schema',json_schema=dict(name='action',schema=schema))
    elif mode=='example':
        data['system']+='\nExample valid outputs on separate turns:\nclick(123,456)\ndone'
    else:assert mode in ('strict','syntax')
def normalize(reply,mode):
    if mode=='strict' or mode=='example' or reply['finish']!='stop':return
    raw=reply['raw']=reply['answer']
    reply['answer']=''
    if mode=='schema':
        try:m=json.loads(raw)
        except ValueError:return
        if type(m)!=dict or set(m)!={'x','y','action'} or any(type(m[k])!=int for k in ('x','y')):return
        if m['action']=='done':reply['answer']='done'
        if m['action']=='click':reply['answer']=f"click({m['x']},{m['y']})"
    if mode=='syntax':
        if re.fullmatch(r'done\.?',raw,re.I):reply['answer']='done'
        m=re.fullmatch(r'click\s*([\[(])\s*(\d{1,4})\s*,\s*(\d{1,4})\s*([\])])',raw,re.I)
        if m and m[1]+m[4] in ['()','[]']:reply['answer']=f'click({m[2]},{m[3]})'
