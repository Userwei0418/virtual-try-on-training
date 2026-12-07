"""Run one isolated native Step-1000 Chrome replay with a stated MPS linear schedule."""
import argparse
import os
from pathlib import Path
from subprocess import DEVNULL, STDOUT, Popen
from sys import executable
from time import sleep
from urllib.request import urlopen


def bench(tokens, pause_seconds, label):
    cache = Path('.cache/v40-milestone1')
    weight = Path('artifacts_archive/v40/training_logs/milestone1/lora/snapshot-0022/checkpoints/fashn_v15_fast_lora.safetensors')
    body = Path('.cache/v40-coreml-production-entry-replay.py').read_text()
    body = body.replace('127.0.0.1:8768/', '127.0.0.1:8774/').replace('"40",', '"75",')
    body = body.replace('"coreml", "--fast-canvas", "--port"', '"mps", "--port"')
    body = body.replace('v40-coreml-production-worker-preflight.log', f'v40-milestone1/{label}-worker.log')
    body = body.replace('v40-coreml-production-engine-preflight.log', f'v40-milestone1/{label}-engine.log')
    body = body.replace('coreml-production-entry-preflight.json', f'm1-native-{label}.json')
    body = body.replace('ready(worker, 8788, 145)', 'ready(worker, 8788, 150)')
    body = body.replace('ready(service, 8772, 55)', 'ready(service, 8772, 100)')
    body = body.replace('str(root/"v40-coreml-identity-adapter-preflight.safetensors")', 'str(weight)')
    body = body.replace(
        'return subprocess.Popen([sys.executable, "-u", "-m", module, *args], env=environ,',
        '''path = ".cache/v40-milestone1/fixed_seed_diagnostic_engine.py" if module == "engine.realtime_v30" else ".cache/v40-milestone1/mps_cadence_kernel_worker.py"
        return subprocess.Popen([sys.executable, "-u", path, *args], env=environ,''')
    body = body.replace('finally:\n    close(service)',
        '''    import json
    from training.archive import sha256, write_json
    with urlopen("http://127.0.0.1:8772/health", timeout=3) as response:
        health = json.load(response)
    if health.get("lora_sha256") != sha256(weight):
        raise ValueError("The worker did not report the expected Fast-LoRA SHA-256")
    write_json(Path('.cache/v40-milestone1/status') / f'{label}-parameters.json',
               {'worker_sha256': health['lora_sha256'], 'projection_tokens': tokens, 'pause_seconds':pause_seconds,
                'query_tokens': int(os.getenv('PFWARP_MPS_QUERY_TOKENS', '1728')),
                'projection_work_floor': int(os.getenv('PFWARP_MPS_LINEAR_WORK_FLOOR', '10000000000'))})
finally:
    close(service)''')
    os.environ.update(PFWARP_MPS_LINEAR_TOKENS=str(tokens), PFWARP_MPS_LINEAR_PAUSE_SECONDS=str(pause_seconds))
    with (cache/f'{label}-frontend.log').open('w') as log:
        frontend = Popen([executable, '-m', 'http.server', '8774', '--bind', '127.0.0.1', '--directory', 'dist'],
                        stdin=DEVNULL, stdout=log, stderr=STDOUT)
        try:
            for _ in range(15):
                try:
                    with urlopen('http://127.0.0.1:8774/v40-preview.html', timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    sleep(.5)
            else:
                raise RuntimeError('Isolated frontend unavailable')
            exec(compile(body, label, 'exec'), dict(weight=weight, label=label, tokens=tokens, pause_seconds=pause_seconds))
        finally:
            frontend.terminate()
            frontend.wait(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokens', type=int)
    parser.add_argument('pause_seconds', type=float)
    parser.add_argument('label')
    bench(**vars(parser.parse_args()))
