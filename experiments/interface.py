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
    elif mode=='compact':
        data['system']=('Control this desktop. Return one JSON array per turn. Click with [x,y], integers normalized to '
            '0 through 1000 across the screenshot, origin top left. Return [] to finish once the screenshot confirms '
            'the requested state is saved. Check the chosen controls and status. Do not save again if already correct.')
        schema=dict(type='array',items=dict(type='integer'),maxItems=2)
        data['response_format']=dict(type='json_schema',json_schema=dict(name='action',schema=schema))
    elif mode=='format':
        data['system']+='\nOutput only a single line like click(123,456) or done.'
    elif mode=='review':
        data['system']+='\nCheck the selected controls and status on screen. When the correct state is saved, stop immediately with done. Never repeat a successful save. Output only a single line like click(123,456) or done.'
    elif mode=='example':
        data['system']+='\nExample valid outputs on separate turns:\nclick(123,456)\ndone'
    else:assert mode in ('strict','syntax')
def normalize(reply,mode):
    if mode in ('strict','example','review','format') or reply['finish']!='stop':return
    raw=reply['raw']=reply['answer']
    reply['answer']=''
    if mode=='schema':
        try:m=json.loads(raw)
        except ValueError:return
        if type(m)!=dict or set(m)!={'x','y','action'} or any(type(m[k])!=int for k in ('x','y')):return
        if m['action']=='done':reply['answer']='done'
        if m['action']=='click':reply['answer']=f"click({m['x']},{m['y']})"
    if mode=='compact':
        try:m=json.loads(raw)
        except ValueError:return
        if m==[]:reply['answer']='done'
        elif type(m)==list and len(m)==2 and all(type(i)==int for i in m):reply['answer']=f'click({m[0]},{m[1]})'
    if mode=='syntax':
        if re.fullmatch(r'done\.?',raw,re.I):reply['answer']='done'
        m=re.fullmatch(r'click\s*([\[(])\s*(\d{1,4})\s*,\s*(\d{1,4})\s*([\])])',raw,re.I)
        if m and m[1]+m[4] in ['()','[]']:reply['answer']=f'click({m[2]},{m[3]})'
