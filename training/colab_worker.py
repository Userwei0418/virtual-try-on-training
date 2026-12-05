"""Keep an authorized training process running if its SSH log stream disconnects."""
from contextlib import suppress
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import sleep

from training.archive import write_json


def record(path):
    return json.loads(path.read_text()) if path.is_file() else None


def alive(job):
    status = subprocess.run(["ps", "-ww", "-p", str(job["pid"]), "-o", "args="],
                            capture_output=True, text=True, check=False)
    return status.returncode == 0 and "training.colab_worker" in status.stdout and job["directory"] in status.stdout


def open_job(folder, command):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = folder / "current.json"
        current = record(index)
        if current is not None:
            existing = Path(current["directory"])
            result = record(existing / "result.json")
            if alive(current) or (result is not None and result["returncode"] == 0):
                if record(existing / "arguments.json") != command:
                    raise ValueError("The running Colab job has different arguments")
                return existing

        directory = Path(mkdtemp(prefix="run-", dir=folder)).resolve()
        write_json(directory / "arguments.json", command)
        with (directory / "console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", "training.colab_worker", str(directory)],
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        write_json(index, {"pid": child.pid, "directory": str(directory)})
        return directory


def follow(folder, command):
    directory = open_job(folder, command)
    with (directory / "console.log").open(encoding="utf-8") as log:
        while True:
            line = log.readline()
            if line:
                print(line, end="", flush=True)
                continue
            result = record(directory / "result.json")
            if result is not None:
                for remaining in log:
                    print(remaining, end="", flush=True)
                return result["returncode"]
            current = record(folder / "current.json")
            if current is None or current["directory"] != str(directory) or not alive(current):
                raise RuntimeError("The Colab worker exited before saving its result")
            sleep(1)


def execute(directory):
    args = record(directory / "arguments.json")
    if not args:
        raise ValueError("Missing Colab worker arguments")
    code = 1
    try:
        code = subprocess.run([sys.executable, *args], check=False).returncode
    finally:
        with suppress(OSError):
            write_json(directory / "result.json", {"returncode": code})
    return code


if __name__ == "__main__":
    raise SystemExit(execute(Path(sys.argv[1])))
