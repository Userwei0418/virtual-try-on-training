"""Begin or resume the verified V3.1 Student run in an already allocated Colab session."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import sys
from zipfile import ZipFile

root = Path('/content/v40-m1-student')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--resume-snapshot', type=Path)
parser.add_argument('--resume-sha256')
args=parser.parse_args()
if bool(args.resume_snapshot) != bool(args.resume_sha256):
    parser.error('Resume requires the previous snapshot and the exact manifest SHA-256')
with (root/'training-program.zip').open('rb') as stream:
    if file_digest(stream,'sha256').hexdigest() != '3ab4be9035c80ecc530c3e28e44e59da16dd435ff5eb262e90fe00b5bb405931':
        raise ValueError('Unexpected Student training program')
code = root/'code'
with ZipFile(root/'training-program.zip') as bundle:
    bundle.extractall(code)
os.chdir(code)
sys.path.insert(0,str(code))
from training.colab_worker import open_job

command=['-u','-m','training.milestone1_worker','student',
         '--inputs',str(root/'input'),'--workspace',str(root/'project'),
         '--output',str(root/'results'),'--input-sha256','d0f2f68f8a0bcf45ac019351a4420787d7284fbfc5182ffae3f038bef133f90c',
         '--updates','1500','--epochs','45']
if args.resume_snapshot is not None:
    command += ['--resume-snapshot',str(args.resume_snapshot.resolve()),'--resume-sha256',args.resume_sha256]
directory = open_job(root/'worker',command)
print(directory,flush=True)
