"""Print an isolated pod from approved live templates, never a router deployment."""
import json, subprocess,sys
role,name=sys.argv[1:]
assert role in ('audit','serve') and name.startswith('astra-')
cpu=role=='audit'
d='llama-router' if cpu else 'qwen4radpi512'
s=json.loads(subprocess.check_output(['kubectl','get','deploy',d,'-o','json']))['spec']['template']['spec']
c,=s['containers']
s={k:s[k] for k in ['securityContext','nodeSelector','tolerations']}
s.update(automountServiceAccountToken=False,enableServiceLinks=False, restartPolicy='Never',activeDeadlineSeconds=600 if cpu else 2350,terminationGracePeriodSeconds=3)
v=[dict(name="assets",persistentVolumeClaim=dict(claimName="assets",readOnly=True)),dict(name="scratch",emptyDir={})]
m=[dict(name='assets',subPath='pi',mountPath='/models',readOnly=True),dict(name='scratch',mountPath='/tmp')]
if cpu:
    m.append(dict(name='assets',subPath='base',mountPath='/base',readOnly=True))
else:
    v.append(dict(name='shm',emptyDir=dict(medium='Memory',sizeLimit='1Gi')))
    m.append(dict(name='shm',mountPath='/dev/shm'))
r={'cpu':'2','memory':'2Gi'} if cpu else {'cpu':'8','memory':'65Gi','amd.com/gpu':'1'}
s.update(volumes=v,containers=[dict(name=role,image=c['image'],imagePullPolicy='IfNotPresent',securityContext=c['securityContext'],volumeMounts=m,resources=dict(requests=r,limits=r),command=['sh','-c','while :; do sleep 30; done'])])
if not cpu:
    source=json.loads(subprocess.check_output(["kubectl","get","deploy","llama-router","-o","json"]))["spec"]["template"]["spec"]["containers"][0]
    r2={"cpu":"2","memory":"2Gi"}
    s["containers"].append(dict(name="editor",image=source["image"],imagePullPolicy="IfNotPresent",securityContext=source["securityContext"],volumeMounts=m[:2]+[dict(name="assets",subPath="base",mountPath="/base",readOnly=True)],resources=dict(requests=r2,limits=r2),command=["sh","-c","while :; do sleep 30; done"]))
print(json.dumps(dict(apiVersion='v1',kind='Pod',metadata=dict(name=name),spec=s)))
