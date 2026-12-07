from pathlib import Path
import hashlib, json, os, shutil, subprocess, time
from urllib.request import urlopen

root=Path('/content/v40-m1-work')
key=root/'github_reader'
known=root/'github_known_hosts'
with urlopen('https://api.github.com/meta',timeout=12) as response:
    meta=json.load(response)
known.write_text(''.join('github.com '+key+'\n' for key in meta['ssh_keys'] if key.startswith('ssh-ed25519 ')))
assert known.stat().st_size>0
env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1',
         GIT_SSH_COMMAND=f'ssh -F /dev/null -i {key} -o IdentitiesOnly=yes -o UserKnownHostsFile={known} -o StrictHostKeyChecking=yes')
remote='git@github.com:Userwei0418/virtual-try-on-training.git'
branch='runs/v40-m1-20261206T154933Z'
runtime_checkout=root/'archive-read'
for attempt in range(65):
    result=subprocess.run(['git','ls-remote','--exit-code',remote,'refs/heads/'+branch],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env)
    if result.returncode==0: break
    time.sleep(15)
else: raise TimeoutError('The private Milestone 1 branch did not become available')
if not runtime_checkout.exists():
    subprocess.run(['git','clone','--quiet','--depth','1','--single-branch','--branch',branch,remote,str(runtime_checkout)],
                   env=env,check=True)
if shutil.which('git-lfs') is None:
    subprocess.run(['apt-get','-qq','update'],check=True)
    subprocess.run(['apt-get','-qq','install','-y','git-lfs'],check=True)
folder=Path('artifacts_archive/v40/training_logs/milestone1/input')
subprocess.run(['git','lfs','pull','--include',str(folder)+'/**','--exclude',''],cwd=runtime_checkout,env=env,check=True)
source=runtime_checkout/folder
target=Path('/content/v40-m1-input')
target.mkdir(parents=True,exist_ok=True)
def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
manifest=json.loads((source/'inputs.json').read_text())
for name,item in manifest['files'].items():
    original=source/name
    if original.stat().st_size!=item['bytes'] or digest(original)!=item['sha256']:
        raise ValueError(f'LFS artifact mismatch {name}')
    temporary=target/(name+'.lfs-part')
    temporary.hardlink_to(original)
    temporary.replace(target/name)
temporary=target/'inputs.json.lfs-part'
temporary.hardlink_to(source/'inputs.json')
temporary.replace(target/'inputs.json')
print(f"Verified repo-scoped LFS transfer of {len(manifest['files'])} shards",flush=True)
(root/'source-lfs-status.json').write_text(json.dumps({'shards':len(manifest['files']),'input_sha256':digest(source/'inputs.json')}))
