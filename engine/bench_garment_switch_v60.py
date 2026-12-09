"""Trace the real Chrome picker and replay its identical RGB/pose packet locally."""

import argparse
import asyncio
import base64
from collections import Counter
from hashlib import sha256
import json
from mimetypes import guess_type
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen
from uuid import uuid4

from playwright.async_api import TimeoutError as BrowserTimeout, async_playwright
from websockets.asyncio.client import connect

from engine.bench_chrome import CHROME, frame_cadence
from engine.realtime_v30 import LIVEMIRROR_HD_PROTO, LIVEMIRROR_PROTO, PIXELS, REQUEST, RESPONSE, decode_request
from training.archive import sha256 as sha256_file, write_json


CAPTURE_SCRIPT = """() => {
  const capture = {traces: {}, paints: [], cameraPaints: [], videoFrames: [], captureNextGarment: false};
  window.pickerBench = capture;
  const Socket = window.WebSocket;
  window.WebSocket = class extends Socket {
    constructor(url, protocols) {
      super(url, protocols);
      const query = new URL(url).searchParams;
      this.keyframeTrace = query.get('trace_id');
      if (!this.keyframeTrace) return;
      const row = capture.traces[this.keyframeTrace] ||= {events: [], frames: [], replies: 0, patches: 0};
      if (capture.captureNextGarment && query.has('garment_id')) {
        row.recordFrames = true;
        capture.captureNextGarment = false;
      }
      this.addEventListener('close', event => { row.closed = {at: performance.now(), code: event.code}; });
      this.addEventListener('message', event => {
        if (!(event.data instanceof ArrayBuffer) || event.data.byteLength < 32) return;
        row.replies++;
        const packet = new DataView(event.data);
        if (packet.getUint8(5) === 4) row.superseded = (row.superseded ?? 0) + 1;
        if (packet.getUint8(5) === 1 && event.data.byteLength > 40) {
          row.patches++;
          row.firstPatch ??= {id: packet.getUint32(12, true), at: performance.now()};
        }
      });
    }
    send(value) {
      if (this.keyframeTrace && value instanceof ArrayBuffer && value.byteLength > 552) {
        const row = capture.traces[this.keyframeTrace];
        row.firstSend ??= performance.now();
        if (row.recordFrames && row.frames.length < 120) row.frames.push(value.slice(0));
      }
      return super.send(value);
    }
  };
  addEventListener('DOMContentLoaded', () => {
    const stage = document.querySelector('#stage');
    document.addEventListener('change', event => {
      if (event.target.id === 'garment-upload') capture.uploadSelectedAt = performance.now();
    }, {capture: true});
    stage.addEventListener('vton-camera-paint', () => {
      if (capture.cameraPaints.length < 18000) capture.cameraPaints.push(performance.now());
    });
    const video = document.querySelector('#video');
    const present = (now, meta) => {
      if (capture.videoFrames.length < 18000) capture.videoFrames.push([now, meta.presentedFrames, meta.mediaTime]);
      video.requestVideoFrameCallback(present);
    };
    video.requestVideoFrameCallback?.(present);
    stage.addEventListener('vton-switch-trace', ({detail}) => {
      const row = capture.traces[detail.traceId] ||= {events: [], frames: [], replies: 0, patches: 0};
      if (row.events.length < 240) row.events.push(detail);
    });
    stage.addEventListener('vton-neural-paint', ({detail}) => {
      if (detail.method === 1 && capture.paints.length < 12000) capture.paints.push({...detail, at: performance.now()});
    });
  });
}"""


def metrics(base):
    with urlopen(f"{base}/metrics", timeout=5) as request:
        return json.load(request)


def report_frame(packet):
    _, _, flags, width, height, sequence, _ = REQUEST.unpack_from(packet)
    rgb = (decode_request(packet, LIVEMIRROR_HD_PROTO)[4].tobytes()
           if flags in (2, 4, 6) else packet[PIXELS:PIXELS+width*height*3])
    return {"frame_id": sequence, "size": [width, height],
            "rgb_sha256": sha256(rgb).hexdigest(), "packet_bytes": len(packet),
            "conditioning_sha256": sha256(packet[REQUEST.size:]).hexdigest()}


def cadence(times, start, end):
    times = [stamp for stamp in times if start <= stamp < end]
    seconds = (end-start)/1000
    return {"seconds": seconds, "count": len(times), "fps": len(times)/seconds,
            **frame_cadence(times, start, end-start)}


async def direct_replay(args, packet, garment, origin):
    trace_id = uuid4().hex
    uri = args.engine.replace("http://", "ws://", 1) + f"/ws?garment_id={garment}&trace_id={trace_id}"
    magic, version, flags, width, height, _, _ = REQUEST.unpack_from(packet)
    if flags == 4:
        raise ValueError("Direct keyframe replay requires an HD capture packet")
    payload = packet[REQUEST.size:]
    counts = Counter()
    start = perf_counter()
    protocol = LIVEMIRROR_HD_PROTO if flags in (2, 6) else LIVEMIRROR_PROTO
    async with connect(uri, origin=origin, subprotocols=[protocol], open_timeout=6) as socket:
        for seq in range(1, 1500):
            if perf_counter()-start > args.timeout:
                break
            await socket.send(REQUEST.pack(magic, version, flags, width, height, seq, perf_counter()) + payload)
            reply = await asyncio.wait_for(socket.recv(), timeout=6)
            _, _, method, _, _, _, _, _, _ = RESPONSE.unpack_from(reply)
            counts[method] += 1
            if method == 1 and len(reply) > RESPONSE.size+8:
                break
            await asyncio.sleep(.060)
    captured = perf_counter()-start if counts[1] else None
    traces = await asyncio.to_thread(metrics, args.engine)
    server = next((row for row in traces["switch_trace"] if row["trace_id"] == trace_id), None)
    return {"first_patch_seconds": captured, "reply_methods": dict(counts), "server": server, "input": report_frame(packet)}


async def brief(page, garment, selected_at, since, server, want_packet):
    data = await page.evaluate("""([garment, at, mark]) => {
      const candidates = Object.entries(pickerBench.traces).filter(([, row]) => row.events.some(
        e => e.step === 'connect' && e.garmentId === garment && e.at >= mark));
      const paints = pickerBench.paints.filter(f => f.at >= at);
      const matching = paints.find(f => f.garmentId === garment);
      const stale = paints.filter(f => f.garmentId !== garment);
      return {candidates: candidates.map(([id, row]) => ({id, first_send: row.firstSend,
                 first_patch: row.firstPatch, replies: row.replies, patches: row.patches,
                 closed:row.closed, captured_packets:row.frames.length, events:row.events.slice(0,12)})),
              first_paint: matching || null, stale_count: stale.length,
              status: document.querySelector('#status')?.textContent};
    }""", [garment, selected_at, since])
    data["server"] = [row for row in server["switch_trace"] if row["trace_id"] in {x["id"] for x in data["candidates"]}]
    data["server_progress"] = [row for row in server.get("switch_trace_progress", [])
                               if row["trace_id"] in {x["id"] for x in data["candidates"]}]
    packet = None
    if want_packet and data["candidates"]:
        chosen = data["candidates"][-1]
        capture_id = data["server"][0]["capture_id"] if data["server"] else None
        encoded = await page.evaluate("""([trace, id]) => {
          const frames = pickerBench.traces[trace].frames;
          const chosen = frames.find(frame => new DataView(frame).getUint32(12, true) === id) || frames[0];
          let raw = '';
          if (!chosen) return null;
          const bytes = new Uint8Array(chosen);
          for (let i=0; i<bytes.length; i+=8192) raw += String.fromCharCode(...bytes.slice(i, i+8192));
          return btoa(raw);
        }""", [chosen["id"], capture_id])
        if encoded:
            packet = base64.b64decode(encoded, validate=True)
            data["input"] = report_frame(packet)
            data["matched_server_capture_id"] = report_frame(packet)["frame_id"] == capture_id
            data["matched_server_rgb_sha256"] = bool(data["server"] and data["server"][0]["input_rgb_sha256"] == data["input"]["rgb_sha256"])
    if data["first_paint"]:
        data["selection_to_paint_ms"] = data["first_paint"]["at"] - selected_at
        paint = data["first_paint"]
        candidate = next((item for item in data["candidates"] if any(event.get("frameId") == paint["id"]
                          for event in item["events"])), data["candidates"][-1] if data["candidates"] else None)
        if candidate is not None:
            events = {event["step"]: event["at"] for event in candidate["events"] if
                      event.get("frameId") in (None, paint["id"])}
            intervals = {"selection_to_connect": (selected_at, events.get("connect")),
                         "connect_to_first_encoded_packet": (events.get("connect"), candidate.get("first_send")),
                         "network_and_server_to_first_response": (candidate.get("first_send"), candidate.get("first_patch", {}).get("at")),
                         "decode": (events.get("decodeStart"), events.get("decoded")),
                         "decoded_to_paint": (events.get("decoded"), paint["at"])}
            data["browser_segment_ms"] = {name: end-start for name, (start, end) in intervals.items()
                                          if start is not None and end is not None}
    return data, packet


def v613_release_gates(report):
    baseline_ms = (5670, 6710, 5720, 8540, 7090)
    switches = [row.get("selection_to_paint_ms") for row in report["chrome"]]
    steady = report.get("steady", {})
    display = steady.get("display", {})
    neural = steady.get("neural", {})
    camera = steady.get("video_status", {})
    complete = len(switches) == len(baseline_ms) and all(ms is not None for ms in switches)
    return {
        "foreground_720p": camera.get("focused") is True and camera.get("input") == [1280, 720],
        "five_switches_no_stale": report["consecutive_passed"] == 5
                                  and all(row["stale_count"] == 0 for row in report["chrome"]),
        "face_alpha_zero": report.get("face_alpha_max") == 0,
        "superseded_zero": report.get("superseded") == 0,
        "display_average_at_least_29": (display.get("fps") or 0) >= 29,
        "display_min_5s_at_least_27_5": (display.get("min_window_fps") or 0) >= 27.5,
        "effective_min_5s_at_least_24": (neural.get("min_window_fps") or 0) >= 24,
        "all_switches_at_most_5500_ms": complete and all(ms <= 5500 for ms in switches),
        "all_switches_faster_than_fp16": complete and all(ms < cap for ms, cap in zip(switches, baseline_ms, strict=True)),
    }


async def run(args):
    from urllib.parse import urlsplit

    spot = urlsplit(args.frontend)
    origin = f"{spot.scheme}://{spot.netloc}"
    destination = args.frontend + ("&" if spot.query else "?") + "garments=preview&switchTrace=1"
    raw_upload = args.upload.read_bytes()
    upload_mime = guess_type(args.upload.name)[0]
    if upload_mime not in {"image/png", "image/jpeg"}:
        raise ValueError("The garment fixture must be PNG or JPEG")
    output = {"fixture": args.clip.name, "uploaded_asset_sha256": sha256(raw_upload).hexdigest(), "chrome": []}
    original_packet = None
    upload_garment = None
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=str(args.chrome), headless=not args.headful,
            args=["--window-size=1280,900", "--disable-background-networking",
                  "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                  "--disable-backgrounding-occluded-windows", "--use-fake-device-for-media-stream",
                  "--use-fake-ui-for-media-stream", f"--use-file-for-fake-video-capture={args.clip.resolve()}"])
        try:
            page = await browser.new_page(viewport={"width": 1280, "height": 900})
            if args.headful:
                await page.bring_to_front()
            page.on("pageerror", lambda error: print(f"Chrome error: {error}", flush=True))
            await page.add_init_script(f"({CAPTURE_SCRIPT})()")
            await page.goto(destination, wait_until="domcontentloaded")
            await page.locator(".garment-swatch").first.wait_for(timeout=35000)
            await page.wait_for_function("!document.querySelector('#camera').disabled", polling=100, timeout=35000)
            camera_at = await page.evaluate("performance.now()")
            await page.locator("#camera").evaluate("el => el.click()")
            await page.wait_for_function("document.querySelector('#video').videoWidth === 1280", polling=100, timeout=20000)
            if not args.baseline_only:
                try:
                    await page.wait_for_function("at => pickerBench.paints.some(p => p.garmentId === null && p.at >= at)",
                                                 arg=camera_at, polling=100, timeout=args.timeout*1000)
                except BrowserTimeout:
                    pass
                initial = await page.evaluate("at => pickerBench.paints.find(p => p.garmentId === null && p.at >= at)",
                                              camera_at)
                output["initial_keyframe_ms"] = initial["at"]-camera_at if initial else None
            for index in range(1 if args.baseline_only else args.switches):
                count = index+1
                selected_at = await page.evaluate("performance.now()")
                if index == 0:
                    await page.evaluate("pickerBench.captureNextGarment = true")
                    async with page.expect_response(lambda r: r.url.endswith('/garments') and r.request.method == 'POST', timeout=30000) as event:
                        await page.locator("#garment-upload").set_input_files(
                            {"name": args.upload.name, "mimeType": upload_mime, "buffer": raw_upload}, timeout=15000)
                    reply = await event.value
                    upload = {"status": reply.status, "response": await reply.json()}
                    selected_at = await page.evaluate("pickerBench.uploadSelectedAt")
                    upload["browser_ms"] = await page.evaluate("performance.now()")-selected_at
                    output["upload"] = upload
                    upload_garment = upload["response"]["garment_id"]
                    garment = upload_garment
                else:
                    category = "tshirt" if args.catalog_only_switches or index % 2 else "upload"
                    await page.locator("#garment-picker select").select_option(category)
                    choices = page.locator(".garment-swatch")
                    choice = choices.nth((index-1)%2) if args.catalog_only_switches else choices.first
                    if category == "upload":
                        choice = page.locator(f'.garment-swatch:has(img[src$="{upload_garment}"])')
                    info = await choice.locator("img").get_attribute("src")
                    garment = info.rsplit("/", 1)[-1]
                    selected_at = await choice.evaluate("el => {const at=performance.now(); el.click(); return at;}")
                try:
                    await page.wait_for_function("([id, at]) => pickerBench.paints.some(p => p.garmentId === id && p.at >= at)",
                                                 arg=[garment, selected_at], polling=100, timeout=args.timeout*1000)
                    await asyncio.sleep(.35)
                except BrowserTimeout:
                    pass
                state, packet = await brief(page, garment, selected_at, selected_at, await asyncio.to_thread(metrics, args.engine), index == 0)
                output["chrome"].append({"index": count, "garment_id": garment, "selected_at": selected_at, **state})
                if index == 0:
                    original_packet = packet
                write_json(args.output, output)
                if not state["first_paint"] or state["stale_count"]:
                    break
            if args.steady_seconds and output["chrome"][-1]["first_paint"]:
                monitor_started = await page.evaluate("performance.now()")
                ready_t0 = await asyncio.to_thread(metrics, args.engine)
                await asyncio.sleep(args.steady_seconds)
                ready_t1 = await asyncio.to_thread(metrics, args.engine)
                marker = await page.evaluate("""() => {
                  const video=document.querySelector('#video'), overlay=document.querySelector('#neural-overlay');
                  return {end:performance.now(), camera:pickerBench.cameraPaints, video:pickerBench.videoFrames,
                          quality:video.getVideoPlaybackQuality?.(), visibility:document.visibilityState,
                          focused:document.hasFocus(), input:[video.videoWidth, video.videoHeight],
                          overlay:[overlay.width,overlay.height],
                          neural:pickerBench.paints.map(p=>p.at)};
                }""")
                warm_keys = ready_t1["fashn_keyframes"]["ready_timestamps_s"]
                initial = ready_t0["fashn_keyframes"]["ready_timestamps_s"]
                if initial:
                    warm_keys = [t for t in warm_keys if t >= initial[-1]]
                intervals = [b-a for a,b in zip(warm_keys, warm_keys[1:])]
                output["steady"] = {"display": cadence(marker["camera"], monitor_started, marker["end"]),
                                    "neural": cadence(marker["neural"], monitor_started, marker["end"]),
                                    "video_presentations": cadence([row[0] for row in marker["video"]],
                                                                   monitor_started, marker["end"]),
                                    "video_status": {"visibility": marker["visibility"], "quality": marker["quality"],
                                                     "focused": marker["focused"], "input": marker["input"], "overlay": marker["overlay"],
                                                     "recent_presentations": marker["video"][-5:]},
                                    "ready_intervals_seconds": intervals,
                                    "keyframe_interval_median_seconds": median(intervals) if intervals else None}
                output["keyframe_memory"] = ready_t1.get("keyframe_memory")
                output["face_alpha_max"] = ready_t1["fashn_keyframes"].get("face_alpha_max")
                output["superseded"] = await page.evaluate(
                    """() => Object.values(pickerBench.traces).reduce((total, row) => total + (row.superseded || 0), 0)""")
            if args.preview:
                await page.screenshot(path=args.preview, type="jpeg")
        finally:
            await browser.close()
    if original_packet is not None and upload_garment and not args.skip_direct_replay:
        output["same_packet_direct_engine"] = await direct_replay(args, original_packet, upload_garment, origin)
    output["consecutive_passed"] = sum(row["first_paint"] is not None and row["stale_count"] == 0 for row in output["chrome"])
    output["fixture_sha256"] = sha256_file(args.clip)
    steady = output.get("steady", {})
    interval = steady.get("keyframe_interval_median_seconds")
    upload_case = output["chrome"][0]
    direct = output.get("same_packet_direct_engine") or {}
    direct_server = direct.get("server") or {}
    exact_input = bool(upload_case.get("matched_server_capture_id") and upload_case.get("matched_server_rgb_sha256")
                       and direct.get("input", {}).get("conditioning_sha256") == upload_case["input"]["conditioning_sha256"]
                       and direct_server.get("input_rgb_sha256") == upload_case["input"]["rgb_sha256"])
    output["gates"] = {
        "matched_direct_input": exact_input,
        "five_switches_without_stale_garment": output["consecutive_passed"] == 5,
        "every_switch_within_one_keyframe_interval": (all(row.get("selection_to_paint_ms", float("inf")) <= interval*1000
                                                               for row in output["chrome"]) and len(output["chrome"]) == 5)
                                                       if interval is not None else None,
        "display_at_least_28_fps": steady["display"]["fps"] >= 28 if steady else None,
        "display_at_least_24_fps": steady["display"]["fps"] >= 24 if steady else None,
        "cached_switches_at_most_9s": len(output["chrome"]) == 5 and
                                     all(row.get("selection_to_paint_ms", float("inf")) <= 9000 for row in output["chrome"][1:]),
        "neural_min_5s_at_least_24_fps": steady["neural"]["min_window_fps"] >= 24 if steady and
                                       steady["neural"]["min_window_fps"] is not None else None,
    }
    if args.v613_release:
        output["v613_release_gates"] = v613_release_gates(output)
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chrome", type=Path, default=CHROME)
    cli.add_argument("--frontend", default="http://127.0.0.1:8768/")
    cli.add_argument("--engine", default="http://127.0.0.1:8769")
    cli.add_argument("--clip", type=Path, required=True)
    cli.add_argument("--upload", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--preview", type=Path)
    cli.add_argument("--timeout", type=int, default=70)
    cli.add_argument("--steady-seconds", type=int, default=0)
    cli.add_argument("--headful", action="store_true")
    cli.add_argument("--catalog-only-switches", action="store_true")
    cli.add_argument("--baseline-only", action="store_true")
    cli.add_argument("--switches", type=int, choices=range(1,6), default=5)
    cli.add_argument("--skip-direct-replay", action="store_true", help="Measure only the browser session")
    cli.add_argument("--v613-release", action="store_true", help="Record the V6.1.3 Chrome release gates")
    asyncio.run(run(cli.parse_args()))
