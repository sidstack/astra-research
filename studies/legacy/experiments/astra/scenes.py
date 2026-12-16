"""CPU Blender fixtures. Ground truth from object projections and rendered visibility.
Save only the rendered pixels for the actor. Camera and transforms stay evaluator-side.
"""
from pathlib import Path
import bpy as b,math,json,hashlib,sys
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from PIL import Image
A=Path('/srv/media0/migration/astra')
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
s.render.engine='CYCLES'
s.cycles.device='CPU';s.cycles.samples=3;s.cycles.use_denoising=False
s.render.resolution_x=640;s.render.resolution_y=480;s.render.resolution_percentage=100
s.render.threads_mode='FIXED';s.render.threads=4
s.view_settings.view_transform='Standard'
s.world=b.data.worlds.new('Light');s.world.color=(.65,.65,.65)
b.ops.object.camera_add();camera=s.camera=b.context.object
camera.data.type='ORTHO';camera.data.ortho_scale=9
b.ops.object.light_add(type='AREA', location=(1,-3,7));light=b.context.object;light.data.energy=450;light.data.shape='DISK';light.data.size=6
def paint(c):
    ob=b.context.object
    mat=b.data.materials.new(ob.name);mat.diffuse_color=(*c,1);ob.data.materials.append(mat)
    return ob
b.ops.mesh.primitive_plane_add(size=34);paint((.48,.48,.48))
b.ops.mesh.primitive_cube_add(size=1.55,location=(-.64,-1,.78));red=paint((.86,.01,.01))
b.ops.mesh.primitive_uv_sphere_add(radius=.91,location=(-.18,1,.91));blue=paint((.015,.07,.92))
b.ops.mesh.primitive_cone_add(radius1=.68,depth=1.9,location=(2.1,.5,.95));green=paint((.02,.68,.01))
def render(idx,location):
    camera.location=location
    camera.rotation_euler=(Vector((0,0,.9))-camera.location).to_track_quat('-Z','Y').to_euler()
    b.context.view_layer.update()
    file=A/f'scene{idx}.png';s.render.filepath=str(file)
    b.ops.render.render(write_still=True)
    image=Image.open(file).convert('RGB')
    meta=[]
    for c,obj in enumerate((red,green,blue)):
        xy=world_to_camera_view(s,camera,obj.location)
        pix=[(x,y) for y in range(image.height) for x in range(image.width) if (lambda p:p[c]>1.45*max(p[(c+1)%3],p[(c+2)%3]))(image.getpixel((x,y)))]
        assert len(pix)>500
        x,y=zip(*pix)
        meta.append(dict(location=list(obj.location),depth=xy.z,center=[xy.x,1-xy.y],visible=len(pix),bounds=[min(x),min(y),max(x),max(y)]))
    return dict(objects=meta,camera=list(location),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
rows=[render(0,(0,-10,4)),render(1,(2,10,5)),render(2,(8,-5,6))]
red.rotation_euler[2]=math.pi/2
b.context.view_layer.update()
red.location+=red.rotation_euler.to_matrix() @ Vector((2,0,0))
rows.append(render(3,(8,-5,6)))
assert rows[0]['objects'][0]['depth']<rows[0]['objects'][2]['depth']
assert rows[1]['objects'][0]['depth']>rows[1]['objects'][2]['depth']
assert rows[0]['objects'][2]['visible']<rows[1]['objects'][2]['visible']
assert rows[3]['objects'][0]['location'][1]>rows[2]['objects'][0]['location'][1]
b.ops.wm.save_as_mainfile(filepath=str(A/'scene.blend'))
(Path(__file__).parent/'evidence'/'scenes.json').write_text(json.dumps(rows,indent=2))
