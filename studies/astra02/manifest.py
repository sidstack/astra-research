import json,subprocess
templates={x['metadata']['name']:x for x in json.load(open('tmp/deploy.json'))['items']}
subprocess.check_output=lambda args:json.dumps(templates[args[3]])
s=open('experiments/astra/pod.py').read().replace('emptyDir={}',"emptyDir={'sizeLimit':'60Gi'}")
exec(s)
