# Storage and access

NAB6 path: /run/user/1000/astra-lab
Atlas path: /home/siddu/Projects/astra-lab

The user unit astra-lab-link mounts just this directory via SSHFS. Its binary, host pins and mountpoint are in user runtime memory on NAB6. The actual project, Git metadata, results and dependencies are on Atlas. This mount survives closing a session but the runtime path can disappear on reboot or user-manager shutdown. Check `findmnt -T /run/user/1000/astra-lab` before use. Do not write to an unmounted directory.

If the unit has stopped, recover from a normal NAB6 shell using trusted Tailscale host keys. This obtains only the stored mount script. Review the script before executing if the account or machine has changed.

    export ATLAS_HOST_KEYS="$(tailscale status --json | python3 -B -c 'import json,sys;print("\n".join("100.79.89.100 "+k for p in json.load(sys.stdin)["Peer"].values() if p["HostName"]=="atlas" and "100.79.89.100" in p["TailscaleIPs"] for k in p["sshHostKeys"]))')"
    set -o pipefail
    ssh -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o 'KnownHostsCommand=/usr/bin/printenv ATLAS_HOST_KEYS' siddu@100.79.89.100 'cat Projects/astra-lab/bin/remount' | bash

Stop the link only after leaving the project and closing open files with `systemctl --user stop astra-lab-link`. No deletion of Atlas files is involved. Rebuild scientific dependencies on Atlas if necessary with `bin/atlas uv pip install --python /home/siddu/.local/share/astra-lab/env/bin/python -r requirements.lock`. Keep secrets, kubectl and Pocket ID on the control host.
