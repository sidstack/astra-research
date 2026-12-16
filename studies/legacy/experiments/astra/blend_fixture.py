"""Invoked only before or after the GUI actor, never during."""
import bpy as b, json,sys,math
from pathlib import Path
command,folder=sys.argv[-2:];folder=Path(folder)
def snapshot():
    return {o.name:dict(matrix=[list(v) for v in o.matrix_world],vertices=[list(v.co) for v in o.data.vertices] if o.type=='MESH' else [],hidden=o.hide_get(),selected=o.select_get()) for o in b.context.scene.objects}
if command=='reset':
    b.ops.object.select_all(action='DESELECT')
    for obj in b.context.scene.objects:
        if obj.type!='MESH' or obj.name=='Plane':obj.hide_set(True)
    b.context.view_layer.objects.active=b.data.objects['Cone']
    b.data.objects['Cone'].select_set(True)
    b.context.scene.render.engine='CYCLES'
    for a in b.context.screen.areas:
        if a.type=='VIEW_3D':
            v=a.spaces.active;v.shading.light='STUDIO';v.shading.color_type='MATERIAL'
            v.region_3d.view_location=(0,0,1);v.region_3d.view_distance=9;v.region_3d.view_perspective='ORTHO'
    b.context.view_layer.update()
    (folder/'before.json').write_text(json.dumps(snapshot()))
    b.ops.wm.save_as_mainfile(filepath=str(folder/'design.blend'))
elif command=='grade':
    old=json.loads((folder/'before.json').read_text()); new=snapshot()
    assert set(old)=={'Camera','Area','Plane','Cube','Sphere','Cone'}
    delta=0;ok=set(old)==set(new)
    for name,r in old.items():
        if name not in new:continue
        now=new[name]
        if name=='Sphere':
            delta=now['matrix'][2][3]-r['matrix'][2][3]
            r['matrix'][2][3]+=1
        ok &= r['vertices']==now['vertices'] and r['hidden']==now['hidden']
        ok &= all(abs(x-y)<1e-4 for aa,bb in zip(r['matrix'],now['matrix']) for x,y in zip(aa,bb))
    (folder/'check.json').write_text(json.dumps(dict(success=ok and b.context.mode=='OBJECT',dz=delta,mode=b.context.mode,selected=[o.name for o in b.context.selected_objects])))
