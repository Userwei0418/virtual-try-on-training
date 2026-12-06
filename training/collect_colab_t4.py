"""Verify and save completed Colab Teacher shards without crossing a Kaggle reservation."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep

from training.archive import inventory, read_lines, sha256, verify, write_json
from training.colab_t4_teacher import BACKEND
from training.launch_kaggle_teacher import ARCHIVE, CACHE, MANIFEST, finish_manifest, qualified, verify_shard

COLAB = str(Path.home() / ".local/bin/colab")
REMOTE = "content/pfwarp-colab-t4"
V40 = ARCHIVE.with_name("v40")


def copy_verified(source, destination):
    expected = sha256(source)
    if destination.is_file():
        if sha256(destination) != expected:
            raise ValueError(f"Refusing to overwrite verified artifact {destination}")
        return expected
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    if sha256(temporary) != expected:
        raise OSError(f"Copy hash mismatch: {destination}")
    temporary.replace(destination)
    return expected


def download(session, remote, local):
    temporary = local.with_suffix(local.suffix + ".tmp")
    try:
        result = subprocess.run([COLAB, "download", "-s", session, remote, str(temporary)],
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=65, check=False)
    except subprocess.TimeoutExpired:
        return False
    if result.returncode:
        return False
    temporary.replace(local)
    return True


def promote_ready(staged, job):
    with (CACHE / "run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        journal = CACHE / "ingest.json"
        if journal.is_file():
            finish_manifest(journal)
        baseline = MANIFEST.read_bytes()
        lines = baseline.splitlines(keepends=True)
        reserve = job["reserved_kaggle"]
        prefix = b"".join(lines[:reserve["start"] - 1])
        if hashlib.sha256(prefix).hexdigest() != job["base_sha256"]:
            raise ValueError("The original labeling prefix changed")
        if len(lines) < reserve["end"]:
            return
        receipt = ARCHIVE / "training_logs/kaggle_t4" / f"{reserve['start']:05d}-{reserve['end']:05d}.json"
        if not receipt.is_file() or json.loads(receipt.read_text())["platform"]["job_sha256"] != reserve["job_sha256"]:
            return

        files, rows = {}, []
        logs = ARCHIVE / "training_logs/colab_t4"
        logs.mkdir(exist_ok=True)
        first = len(lines) + 1
        for path in sorted(staged.glob("v31_real_labels_*.json")):
            record = json.loads(path.read_text())
            if record["end"] < first:
                if [json.loads(line) for line in lines[record["start"] - 1:record["end"]]] != record["rows"]:
                    raise ValueError("Canonical rows conflict with a completed Colab batch")
                continue
            if record["start"] != first + len(rows):
                break
            lower, upper = record["start"] - job["start"], record["end"] - job["start"] + 1
            bundle = verify_shard(staged, record, job["rows"][lower:upper], record["start"], label_backend=BACKEND)
            for source, directory in ((bundle, ARCHIVE / "datasets"), (path, logs)):
                destination = directory / source.name
                files[destination.relative_to(ARCHIVE).as_posix()] = copy_verified(source, destination)
            rows.extend(record["rows"])
        if not rows:
            return
        temporary = MANIFEST.with_suffix(".tmp")
        temporary.write_bytes(baseline + b"".join((json.dumps(row, allow_nan=False) + "\n").encode() for row in rows))
        write_json(journal, {"previous": sha256(MANIFEST), "next": sha256(temporary), "files": files})
        temporary.replace(MANIFEST)
        finish_manifest(journal)
        print(f"Canonical archive advanced to {first + len(rows) - 1} · {qualified(read_lines(MANIFEST))} qualified pairs", flush=True)


def collect(cache):
    session = (cache / "session").read_text().strip()
    job = json.loads((cache / "job.json").read_text())
    worker = json.loads((cache / "worker.json").read_text())
    status_path = f"{worker['directory'].lstrip('/')}/result.json"
    first, last = job["start"], job["start"] + len(job["rows"]) - 1
    staged = V40 / "training_logs/colab_t4" / f"{first:05d}-{last:05d}"
    staged.mkdir(parents=True, exist_ok=True)
    archived = staged / "MANIFEST.json"
    if archived.is_file():
        verify(staged, archived)
    copy_verified(cache / "job.json", staged / "job.json")
    status = None
    deadline = monotonic() + 7200
    try:
        for start in range(first, last + 1, 4):
            end = min(start + 3, last)
            name = f"v31_real_labels_{end:05d}"
            record_path = cache / f"{name}.json"
            bundle_path = cache / f"{name}.tar.zst"
            while monotonic() < deadline:
                if (download(session, f"{REMOTE}/results/{record_path.name}", record_path)
                        and download(session, f"{REMOTE}/results/{bundle_path.name}", bundle_path)):
                    break
                if download(session, status_path, cache / "worker-result.json"):
                    status = json.loads((cache / "worker-result.json").read_text())
                    if status["returncode"]:
                        raise RuntimeError(f"Colab Teacher stopped before batch {start} with code {status['returncode']}")
                sleep(20)
            else:
                raise TimeoutError(f"Colab did not return batch {start} before the run deadline")
            record = json.loads(record_path.read_text())
            expected = job["rows"][start - first:end - first + 1]
            verify_shard(cache, record, expected, start, label_backend=BACKEND)
            for path in (bundle_path, record_path):
                copy_verified(path, staged / path.name)
            write_json(archived, inventory(staged))
            print(f"Verified and saved Colab batch {start}–{end} · {sum(row['accepted'] for row in record['rows'])} QC passes", flush=True)
            promote_ready(staged, job)
    finally:
        for name in ("environment.json", "complete.json"):
            download(session, f"{REMOTE}/results/{name}", staged / name)
        download(session, f"{worker['directory'].lstrip('/')}/console.log", staged / "console.log")
        stopped = subprocess.run([COLAB, "stop", "-s", session], stdin=subprocess.DEVNULL,
                                 capture_output=True, check=False, timeout=90)
        write_json(staged / "release.json", {"session": session, "request_succeeded": stopped.returncode == 0})
        write_json(archived, inventory(staged))
        verify(staged, archived)
        write_json(V40 / "MANIFEST.json", inventory(V40))
        if stopped.returncode:
            raise RuntimeError(f"Verify Colab runtime {session} was released")
    promote_ready(staged, job)


def reconcile(cache, kaggle_pid):
    job = json.loads((cache / "job.json").read_text())
    first, last = job["start"], job["start"] + len(job["rows"]) - 1
    staged = V40 / "training_logs/colab_t4" / f"{first:05d}-{last:05d}"
    while len(read_lines(MANIFEST)) < last:
        released = (staged / "release.json").is_file()
        if released:
            promote_ready(staged, job)
            if (staged / "complete.json").is_file() is False and len(read_lines(MANIFEST)) >= first - 1:
                return
        monitor = subprocess.run(["ps", "-p", str(kaggle_pid), "-o", "args="],
                                 capture_output=True, text=True, check=False)
        kaggle_alive = "training.launch_kaggle_teacher" in monitor.stdout
        if not kaggle_alive and len(read_lines(MANIFEST)) < first - 1:
            print("Kaggle stopped before its reserved range was fully archived. Preserving pending Colab batches.")
            return
        if released and not kaggle_alive:
            if len(read_lines(MANIFEST)) < last:
                raise RuntimeError("A completed Colab run remains unmerged. Check the archived reservation and receipts.")
            return
        sleep(35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--wait-for-kaggle-pid", type=int)
    args = parser.parse_args()
    if args.wait_for_kaggle_pid is None:
        collect(args.cache.resolve())
    else:
        reconcile(args.cache.resolve(), args.wait_for_kaggle_pid)
