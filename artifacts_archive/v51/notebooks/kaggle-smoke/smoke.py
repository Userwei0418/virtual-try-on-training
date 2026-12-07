IDS = ['oi-38dde2b71edf6611', 'oi-03feb3e6845bc3aa', 'v12_vid_07_dramatic_sidelight_folds_f005']
import base64,io,os,subprocess,sys,tarfile,zipfile
from pathlib import Path
os.environ["HF_HUB_DISABLE_XET"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
os.environ["OMP_NUM_THREADS"]="1"
work=Path("/tmp/pfwarp-v51-smoke")
work.mkdir(parents=True,exist_ok=True)
from shutil import copytree
mount=Path("/kaggle/input")
project=next(p.parent.parent for p in mount.rglob("teacher_v51.py") if p.parent.name=="training")
source=next(p.parent.parent for p in mount.rglob("source_manifest.jsonl") if p.parent.name=="datasets")
copytree(project,work,dirs_exist_ok=True)
archive=Path("/kaggle/working/assessment")
copytree(source,archive,dirs_exist_ok=True)
subprocess.run([sys.executable,"-m","pip","install","-q","einops","safetensors","huggingface_hub","mediapipe","onnxruntime","scikit-image","zstandard"],check=True)
os.chdir(work)
sys.path.insert(0,str(work))
from training.kaggle_teacher_v31 import setup_assets
setup_assets(work)
subprocess.run([sys.executable,"-u","-m","training.teacher_v51","--archive",str(archive),
                "--weights","weights","--source","source/src/fashn_vton","--batch","2","--smoke-ids",*IDS],check=True)
