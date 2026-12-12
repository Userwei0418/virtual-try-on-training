"""Restore offline training tar and/or full audit tree. Python >=3.9; no network."""
from pathlib import Path
import argparse,json,hashlib,os,sys
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_bytes())
def check(ok,msg):
 if not ok:raise SystemExit(str(msg))
def digest(data):return hashlib.sha256(data).hexdigest()
def blocks(group):
 for n,sha,size in read(group+'.json'):
  check(Path(n).name==n,n)
  f=root/'parts'/n
  if not f.exists() or f.stat().st_size!=size:raise SystemExit(f'Missing LFS payload {f}. Run git lfs pull --include="parts/{group}-*"')
  b=f.read_bytes()
  check(digest(b)==sha,'Bad LFS SHA-256: '+n)
  yield b
def path(base,n):
 f=base/n
 check(not Path(n).is_absolute() and '..' not in Path(n).parts and f.resolve()==f,'Unsafe path '+n)
 return f
def restore(group,out):
 directory=out/group if out else None
 if directory:directory.mkdir(exist_ok=False,parents=True)
 if group=='studio':
  info=read('receipts/studio-offline-500.json')
  h=hashlib.sha256()
  if directory:tmp=directory/'training.tar.partial';w=tmp.open('xb')
  for b in blocks(group):
   h.update(b)
   if directory:w.write(b)
  if directory:w.close()
  check(h.hexdigest()==info['sha256'],'Combined SHA mismatch')
  if directory:tmp.rename(directory/Path(info['file']).name)
  print(group,h.hexdigest(),'OK')
 else:
  index=read('file-index.json');refs={};order={}
  for name,sha in index['files'].items():refs.setdefault(sha,[]).append(name)
  check(set(refs)==set(index['locations']),'Bad record index')
  for sha,(i,start,length) in index['locations'].items():order.setdefault(i,[]).append((start,length,sha))
  for i,b in enumerate(blocks(group)):
   cursor=0
   for off,size,sha in sorted(order.pop(i)):
    data=memoryview(b)[off:off+size]
    check(cursor==off and size==len(data) and digest(data)==sha,'Bad record: '+sha)
    cursor+=size
    for name in refs[sha]:
     if directory:
      f=path(directory,name);f.parent.mkdir(exist_ok=True,parents=True)
      with f.open('xb') as w:w.write(data)
   check(cursor==len(b),'Trailing bytes')
  check(not order,'Missing blocks')
  print(group,len(index['files']),'files OK')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('group',choices=['studio','records','all']);p.add_argument('--output',type=Path,help='Omit to verify only')
 a=p.parse_args()
 for g in (['studio','records'] if a.group=='all' else [a.group]):restore(g,a.output.resolve() if a.output else None)
