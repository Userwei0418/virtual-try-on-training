"""Replay an unchanged 720p Y4M clip through Chrome and measure actual canvas paints."""
import argparse
from base64 import b64decode
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

import numpy as np
from websockets.asyncio.client import connect

from training.archive import sha256, write_json

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
SCRIPT = """
const samples = window.pfwarpBench = {display: [], neural: [], current: null, last: -1, time: -1, connections: [], packet: null};
samples.capture = {};
samples.sentFrames = [];
samples.receivedFrames = [];
const NativeWorker = window.Worker;
window.Worker = class extends NativeWorker {
  constructor(url, options) {
    super(url, options);
    if (!String(url).includes("neural-capture-worker")) return;
    this.addEventListener("message", ({data}) => {
      const key = data.packet ? "sent" : data.acquiringParse ? "parse_wait" :
        data.acquiringPose ? "pose_wait" : data.ready ? "ready" : data.error ? "worker_error" : "other";
      samples.capture[key] = (samples.capture[key] || 0) + 1;
      if (data.capturePath) samples.capture[data.capturePath] = (samples.capture[data.capturePath] || 0) + 1;
      if (data.error) samples.capture.error = data.error;
    });
    this.addEventListener("error", ({message}) => { samples.capture.error = message; });
  }
};
const NativeWebSocket = window.WebSocket;
window.WebSocket = class extends NativeWebSocket {
  constructor(target, protocols) {
    super(target, protocols);
    if (new URL(target).pathname !== "/ws") return;
    samples.engineSocket = String(target);
    for (const status of ["open", "error", "close"]) {
      this.addEventListener(status, event => samples.connections.push({status, code:event.code, protocol:this.protocol}));
    }
    this.addEventListener("message", event => {
      if (!(event.data instanceof ArrayBuffer) || event.data.byteLength < 20) return;
      const meta = new DataView(event.data);
      if (meta.getUint32(0) === 0x56544f4e) {
        if (meta.byteLength >= 32) samples.receivedFrames.push([performance.now(), meta.getUint32(12, true),
          meta.getUint8(5), meta.getFloat32(24, true), meta.getFloat32(28, true)]);
        return;
      }
      samples.current = {id:meta.getUint32(0, true), sent:meta.getFloat64(4, true),
                         model:meta.getFloat32(12, true), server:meta.getFloat32(16, true)};
    });
  }
  send(buffer) {
    if (buffer instanceof ArrayBuffer && buffer.byteLength > 540) {
      const meta = new DataView(buffer);
      const v3 = meta.getUint32(0) === 0x56544f4e;
      if (v3) samples.sentFrames.push([performance.now(), meta.getUint32(12, true), meta.getFloat64(16, true)]);
      const data = new Float32Array(buffer, v3 ? 24 : 12,132);
      samples.packet = {bytes:buffer.byteLength, nonfinite:data.filter(n=>!Number.isFinite(n)).length,
                        max:Math.max(...data.map(n=>Math.abs(n)))};
    }
    return super.send(buffer);
  }
};
const drawImage = CanvasRenderingContext2D.prototype.drawImage;
CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
  const result = drawImage.call(this, source, ...args);
  if (this.canvas.id !== "stage") return result;
  const now = performance.now();
  const raw = document.querySelector('#render-mode').value === 'raw';
  if ((raw || !document.body.dataset.neuralVersion) && source instanceof HTMLVideoElement && source.currentTime !== samples.time) {
    samples.time = source.currentTime;
    samples.display.push(now);
  }
  if (source instanceof HTMLCanvasElement && source.width === 384 && source.height === 576
      && samples.current && samples.current.id !== samples.last) {
    const current = samples.current;
    samples.last = current.id;
    samples.neural.push({painted:now, e2e:now-current.sent, model:current.model, server:current.server});
  }
  return result;
};
document.querySelector("#stage").addEventListener("vton-camera-paint", event => {
  if (samples.lastCameraFrame === event.detail.frame) return;
  samples.lastCameraFrame = event.detail.frame;
  samples.display.push(performance.now());
});
document.querySelector("#stage").addEventListener("vton-neural-paint", ({detail}) => {
  if (detail.id <= samples.last) return;
  const now = performance.now();
  samples.last = detail.id;
  samples.neural.push({painted:now, id:detail.id, e2e:now-detail.sent, model:detail.model, server:detail.server, method:detail.method});
});
true
"""


def frame_cadence(times, started, observed_ms):
    stamps = np.asarray(times) - started
    window_ms = 5000
    last_start = observed_ms - window_ms
    # A window can lose frames when its left edge passes a recorded paint.
    worst_fps = worst_start = None
    if last_start >= 0:
        starts = np.concatenate(([0.], stamps[stamps <= last_start]))
        left = np.searchsorted(stamps, starts, side="right")
        right = np.searchsorted(stamps, starts + window_ms, side="right")
        counts = right - left
        worst = int(counts.argmin())
        worst_fps = float(counts[worst] / 5)
        worst_start = float(starts[worst] / 1000)
    edges = np.concatenate(([0.], stamps, [observed_ms]))
    gaps = np.diff(edges)
    longest = int(gaps.argmax())
    return {"window_seconds": 5, "min_window_fps": worst_fps, "min_window_start_seconds": worst_start,
            "p95_gap_ms": float(np.percentile(gaps, 95)), "longest_gap_ms": float(gaps[longest]),
            "longest_gap_start_seconds": float(edges[longest] / 1000)}


async def run_probe(debugger, frontend, seconds, mode="neural", require_keyframes=False, startup_timeout=None,
                    trace_output=None, preview_output=None):
    async with connect(debugger, max_size=8 << 20) as socket:
        next_id = 0

        async def command(method, **params):
            nonlocal next_id
            next_id += 1
            await socket.send(json.dumps({"id": next_id, "method": method, "params": params}))
            while True:
                message = json.loads(await socket.recv())
                if message.get("id") == next_id:
                    if "error" in message:
                        raise RuntimeError(message["error"]["message"])
                    return message["result"]

        async def evaluate(script):
            result = await command("Runtime.evaluate", expression=script, returnByValue=True)
            if "exceptionDetails" in result:
                raise RuntimeError(result["exceptionDetails"]["text"])
            return result["result"].get("value")

        await command("Page.navigate", url=frontend)
        for _ in range(50):
            if await evaluate("document.querySelector('#camera')?.disabled === false"):
                break
            await asyncio.sleep(.5)
        else:
            raise RuntimeError("Camera button never became ready")
        await evaluate(SCRIPT)
        default_mode = await evaluate("document.querySelector('#render-mode').value")
        if default_mode != mode:
            if mode not in ("neural", "raw") or default_mode != "fashn_livemirror":
                raise RuntimeError(f"The page did not default to {mode}")
            selected = await evaluate("""(mode => {
                const selector = document.querySelector('#render-mode');
                selector.value = mode;
                selector.dispatchEvent(new Event('change', {bubbles: true}));
                return selector.value === mode;
            })(""" + json.dumps(mode) + ")")
            if not selected:
                raise RuntimeError(f"The page has no selectable {mode} mode")
        await evaluate("pfwarpBench.cameraClicked = performance.now(); document.querySelector('#camera').click()")
        startup_seconds = startup_timeout if startup_timeout is not None else (90 if require_keyframes else 35)
        if startup_seconds <= 0:
            raise ValueError("Startup timeout must be positive")
        deadline = asyncio.get_running_loop().time() + startup_seconds
        while asyncio.get_running_loop().time() < deadline:
            if mode == "raw":
                predicate = "pfwarpBench.display.length >= 12"
            else:
                predicate = ("pfwarpBench.neural.filter(frame => frame.method === 1).length >= 12"
                             if require_keyframes else "pfwarpBench.neural.length >= 12")
            if await evaluate(predicate):
                break
            await asyncio.sleep(.5)
        else:
            state = await evaluate("""({
              ui: document.querySelector('#status').textContent,
              connections: pfwarpBench.connections,
              outbound: pfwarpBench.packet,
              display: pfwarpBench.display.length,
              neural: pfwarpBench.neural.length,
              generated: pfwarpBench.neural.filter(frame => frame.method === 1).length,
              warm_start: pfwarpBench.neural.filter(frame => frame.method === 2).length,
              capture: pfwarpBench.capture
            })""")
            endpoint = await evaluate("pfwarpBench.engineSocket")
            if require_keyframes and endpoint:
                with suppress(OSError, KeyError, ValueError):
                    state["server_keyframes"] = await keyframe_metrics(endpoint)
            raise RuntimeError(f"Chrome did not receive enough fresh {mode} paints. {state}")
        metric_socket = await evaluate("pfwarpBench.engineSocket") if require_keyframes else None
        keyframes_before = await keyframe_metrics(metric_socket) if metric_socket else None
        first_keyframe_ms = await evaluate("""(() => {
          const frame = pfwarpBench.neural.find(row => row.method === 1);
          return frame ? frame.painted - pfwarpBench.cameraClicked : null;
        })()""")
        await evaluate("pfwarpBench.neural.length = pfwarpBench.display.length = 0; "
                       "pfwarpBench.sentFrames.length = pfwarpBench.receivedFrames.length = 0; "
                       "pfwarpBench.capture = {}; pfwarpBench.started = performance.now()")
        await asyncio.sleep(seconds)
        result = await evaluate("({...pfwarpBench, observedMs: performance.now() - pfwarpBench.started})")
        display, neural = result["display"], result["neural"]
        if len(display) < 2 or (mode != "raw" and len(neural) < 2):
            raise RuntimeError("Chrome did not record an active comparison window")
        size = await evaluate("(() => {const v=document.querySelector('video');return [v.videoWidth,v.videoHeight]})()")
        status = await evaluate("document.querySelector('#status').textContent")
        version = await command("Browser.getVersion")
        if preview_output is not None:
            screenshot = await command("Page.captureScreenshot", format="jpeg", quality=86)
            preview_output.parent.mkdir(parents=True, exist_ok=True)
            preview_output.write_bytes(b64decode(screenshot["data"]))

        observed_seconds = result["observedMs"] / 1000

        def fps(times):
            return len(times) / observed_seconds

        started = result["started"]
        if trace_output is not None:
            trace_output.parent.mkdir(parents=True, exist_ok=True)
            write_json(trace_output, {"observed_ms": result["observedMs"],
                       "display_ms": [t - started for t in display],
                       "sent": [[t - started, frame, captured - started] for t, frame, captured in result["sentFrames"]],
                       "received": [[row[0] - started, *row[1:]] for row in result["receivedFrames"]],
                       "painted": [{**row, "painted": row["painted"] - started} for row in neural]})

        def cadence(times):
            return frame_cadence(times, started, result["observedMs"])

        output = {
            "input": "virtual_camera_replay", "renderer": mode, "browser": version["product"], "resolution": size,
            "startup_timeout_seconds": startup_seconds,
            "seconds": seconds, "observed_seconds": observed_seconds,
            "display_frames": len(display), "browser_display_fps": fps(display), "display_cadence": cadence(display),
        }
        if mode == "raw":
            return output
        output.update({
            "neural_painted_frames": len(neural), "browser_e2e_fps": fps([row["painted"] for row in neural]),
            "e2e_p50_ms": float(np.percentile([row["e2e"] for row in neural], 50)),
            "e2e_p95_ms": float(np.percentile([row["e2e"] for row in neural], 95)),
            "browser_model_p95_ms": float(np.percentile([row["model"] for row in neural], 95)),
            "server_p50_ms": float(np.percentile([row["server"] for row in neural], 50)),
            "server_p95_ms": float(np.percentile([row["server"] for row in neural], 95)),
            "active_ui": status, "socket": result["connections"], "last_outbound_packet": result["packet"], "capture": result["capture"],
            "engine_socket": result.get("engineSocket"),
            "update_cadence": cadence([row["painted"] for row in neural]),
        })
        if mode == "fashn_livemirror":
            tracked = [row["painted"] for row in neural if row.get("method") == 1]
            output.update(fashn_optical_flow_frames=len(tracked),
                          fashn_optical_flow_fps=fps(tracked),
                          fashn_optical_flow_cadence=cadence(tracked),
                          first_neural_keyframe_ms=first_keyframe_ms,
                          warm_start_frames=sum(row.get("method") == 2 for row in neural))
        if keyframes_before is not None:
            keyframes = await keyframe_metrics(metric_socket)
            output["fashn_keyframes_during_sample"] = keyframes["count"] - keyframes_before["count"]
            output["latest_keyframe_ms"] = keyframes.get("latest_ms")
            prior = keyframes_before.get("ready_timestamps_s", [])
            ready = [stamp for stamp in keyframes.get("ready_timestamps_s", []) if not prior or stamp > prior[-1]]
            intervals = np.diff(ready)
            if len(intervals):
                output["keyframe_interval_seconds"] = {"values": intervals.tolist(),
                                                        "median": float(np.median(intervals))}
        return output


def engine_json(socket_url, path="/health"):
    if not socket_url:
        raise ValueError("The browser did not connect to an inference endpoint")
    url = urlsplit(socket_url)
    if url.scheme != "ws" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
        raise ValueError("Benchmark the loaded model through the local inference endpoint")
    endpoint = urlunsplit(("http", url.netloc, path, "", ""))
    with urlopen(endpoint, timeout=5) as response:
        return json.load(response)


async def keyframe_metrics(socket_url):
    result = await asyncio.to_thread(engine_json, socket_url, "/metrics")
    return result["fashn_keyframes"]


async def run(args):
    with tempfile.TemporaryDirectory(prefix="pfwarp-benchmark-") as folder:
        profile = Path(folder)
        scheduling = ["--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                      "--disable-backgrounding-occluded-windows"] if args.active_tab else []
        process = subprocess.Popen([
            str(args.chrome), "--headless=new", "--no-first-run", "--disable-background-networking",
            *scheduling,
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={args.clip.resolve()}", f"--user-data-dir={profile}",
            "--remote-debugging-port=0", "about:blank",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                active = profile / "DevToolsActivePort"
                if active.exists():
                    port = active.read_text().splitlines()[0]
                    break
                await asyncio.sleep(.2)
            else:
                raise RuntimeError("Chrome did not start the local benchmark debugging endpoint")
            def current_page():
                with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=3) as response:
                    return next((tab for tab in json.load(response) if tab["type"] == "page"), None)

            for _ in range(20):
                try:
                    page = await asyncio.to_thread(current_page)
                except (OSError, URLError, ValueError):
                    page = None
                if page is not None:
                    break
                if process.poll() is not None:
                    raise RuntimeError("Chrome exited before the benchmark page was ready")
                await asyncio.sleep(.3)
            else:
                raise RuntimeError("Chrome started but its local benchmark page never became ready")
            result = await run_probe(page["webSocketDebuggerUrl"], args.frontend, args.seconds, args.mode,
                                     args.require_keyframes, args.startup_timeout, getattr(args, "trace_output", None),
                                     getattr(args, "preview_output", None))
            result["clip_sha256"] = sha256(args.clip)
            result["checkpoint_state"] = args.checkpoint_state
            result["background_throttling_disabled"] = args.active_tab
            if args.checkpoint_state in ("trained", "intermediate") and args.mode != "raw":
                health = await asyncio.to_thread(engine_json, result.pop("engine_socket"))
                standalone = getattr(args, "standalone", False)
                if standalone:
                    expected = getattr(args, "standalone_version", "v41")
                    if (args.mode != "fashn_livemirror" or health.get("model_version") != expected
                            or health.get("student_sha256") is not None):
                        raise ValueError(f"Chrome did not use standalone {expected} LiveMirror")
                elif health.get("model_version") != "v31" or health.get("student_sha256") != sha256(args.student):
                    raise ValueError("Chrome did not use the expected V3.1 model")
                if args.mode == "fashn_livemirror" and health.get("lora_sha256") != sha256(args.lora):
                    raise ValueError("Chrome did not use the expected FASHN Fast-LoRA")
                for key in ("student_sha256", "lora_sha256", "pretrained_feature_scales", "model_version", "keyframe_backend"):
                    result[key] = health.get(key)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            process.terminate()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)
            if process.poll() is None:
                process.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frontend", default="http://127.0.0.1:8768/")
    parser.add_argument("--chrome", type=Path, default=CHROME)
    parser.add_argument("--seconds", type=int, default=18)
    parser.add_argument("--startup-timeout", type=int, help="Maximum wait for real neural paints before the timed sample")
    parser.add_argument("--trace-output", type=Path, help="Save capture, transport, and paint timestamps for cadence diagnosis")
    parser.add_argument("--preview-output", type=Path, help="Save a local screenshot of the replay")
    parser.add_argument("--active-tab", action="store_true", help="Use foreground scheduling for the isolated replay tab")
    parser.add_argument("--mode", choices=("raw", "neural", "fashn_livemirror"), default="neural")
    parser.add_argument("--require-keyframes", action="store_true")
    parser.add_argument("--standalone", action="store_true", help="Require the standalone LiveMirror service")
    parser.add_argument("--standalone-version", default="v41", help="Expected standalone LiveMirror release")
    parser.add_argument("--checkpoint-state", choices=("untrained_preflight", "intermediate", "trained"), required=True)
    parser.add_argument("--student", type=Path, default=Path("artifacts_archive/v30/checkpoints/student_v31_fused_fp16.safetensors"))
    parser.add_argument("--lora", type=Path, default=Path("artifacts_archive/v30/checkpoints/fashn_v15_fast_lora.safetensors"))
    asyncio.run(run(parser.parse_args()))
