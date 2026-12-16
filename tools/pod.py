"""Render a bounded dev-gpu scratch Pod from the live workload templates. Never applies it."""
import json,re,subprocess,sys
def spec(name,seconds,router,engine=None):
    if not re.fullmatch(r'lab-[a-z0-9]{8,32}',name) or not 300<=seconds<=14400:raise ValueError('name or deadline')
    source=engine or router
    template=source['spec']['template']['spec']
    p={k:template[k] for k in ('securityContext','nodeSelector','tolerations') if k in template}
    p.update(automountServiceAccountToken=False,enableServiceLinks=False,restartPolicy='Never',
             activeDeadlineSeconds=seconds,terminationGracePeriodSeconds=10)
    p['volumes']=[dict(name='assets',persistentVolumeClaim=dict(claimName='assets',readOnly=True)),dict(name='scratch',emptyDir={})]
    mounts=[dict(name='assets',subPath=k,mountPath='/'+k,readOnly=True) for k in ('pi','base')]
    mounts.append(dict(name='scratch',mountPath='/tmp'))
    def container(deploy,role,res,mounts):
        c,=deploy['spec']['template']['spec']['containers']
        return dict(name=role,image=c['image'],imagePullPolicy='IfNotPresent',securityContext=c['securityContext'],
                    volumeMounts=mounts,resources=dict(requests=res,limits=res),
                    command=['sh','-c','while :; do sleep 60; done'])
    p['containers']=[container(router,'editor',{'cpu':'2','memory':'2Gi'},mounts)]
    if engine:
        p['volumes'].append(dict(name='shm',emptyDir=dict(medium='Memory',sizeLimit='1Gi')))
        res={'cpu':'8','memory':'65Gi','amd.com/gpu':'1'}
        p['containers'].append(container(engine,'serve',res,mounts+[dict(name='shm',mountPath='/dev/shm')]))
    return dict(apiVersion='v1',kind='Pod',metadata=dict(name=name,namespace='dev-gpu'),spec=p)
def deployment(name):
    return json.loads(subprocess.check_output(['bin/cluster','k','get','deployment',name,'-o','json']))
if __name__=='__main__':
    mode,name,seconds=sys.argv[1:]
    if mode not in ('audit','gpu'):raise ValueError('audit or gpu')
    print(json.dumps(spec(name,int(seconds),deployment('llama-router'),deployment('qwen4radpi512') if mode=='gpu' else None),indent=2))
