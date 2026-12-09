const MAGIC = 0x56544f4e;
const HEADER = 32;
const BOUNDS = 8;
const MAX_IN_FLIGHT = 2;
const LIVEMIRROR_IN_FLIGHT = 5;
const LIVEMIRROR_CAPTURE_SLOTS = 2;
const KEYFRAME_BOOT_CAPTURE_INTERVAL = 1000 / 8;
const MAX_BUFFERED_BYTES = 1500000;
const MAX_PREPARED_AGE_MS = 180;
const MAX_QUEUED_PAINTS = 4;
const MAX_PATCH_AGE_MS = 320;
const MAX_QUEUED_PAINT_AGE_MS = MAX_PATCH_AGE_MS;
const HD_CAPTURE_INTERVAL_MS = 320;

export function createNeuralStreamV30(stage, onStatus, onFrame, overlay) {
  const semantic = ["v31", "v41", "v43", "v50", "v51", "v60"].includes(document.body.dataset.neuralVersion);
  const version = semantic ? 4 : 3;

  const view = (overlay || stage).getContext("2d");
  const workerUrl = new URL("./neural-capture-worker-v30.js?v=70a1", import.meta.url);
  const workerInit = {init: true, semantic, nativeSemantic: document.body.dataset.semanticEngine !== "browser"};
  const traceEnabled = new URLSearchParams(location.search).get("switchTrace") === "1";
  let stream, capture, latest, ready, mirror, status, id = 0;
  let warmedCapture;
  let prepared, reconnectTimer;
  let preparing = 0, newestPreparedId = 0;
  let activeGarment = null;
  let cameraSession = null;
  let awaitingKeyframe = false, lastSubmit = -Infinity;
  let lastHD = -Infinity;
  let inFlightLimit = MAX_IN_FLIGHT, captureSlots = 1;
  let painted = 0;
  let overlayActive = false;
  let overlayBounds;
  const queuedPaints = [];
  const pending = new Map();

  function stop({keepCapture = false} = {}) {
    clearTimeout(reconnectTimer);
    const oldSocket = stream;
    stream = undefined;
    oldSocket?.close();
    if (keepCapture && capture) {
      const warming = {worker: capture, ready};
      warmedCapture = warming;
      warming.worker.onmessage = ({data}) => { if (data.ready) warming.ready = true; };
      warming.worker.onerror = () => {
        warming.worker.terminate();
        if (warmedCapture === warming) warmedCapture = undefined;
      };
    } else if (!keepCapture) {
      cameraSession = null;
      capture?.terminate();
      warmedCapture?.worker.terminate();
      warmedCapture = undefined;
    }
    capture = undefined;
    ready = false;
    latest?.bitmap?.close();
    latest = undefined;
    queuedPaints.length = 0;
    if (overlayActive) view.clearRect(0, 0, view.canvas.width, view.canvas.height);
    overlayActive = false;
    overlayBounds = undefined;
    prepared?.bitmap.close();
    preparing = 0;
    prepared = undefined;
    pending.clear();
  }

  function prewarm() {
    if (capture || warmedCapture) return;
    const warmed = {worker: new Worker(workerUrl), ready: false};
    warmedCapture = warmed;
    warmed.worker.onmessage = ({data}) => { if (data.ready) warmed.ready = true; };
    warmed.worker.onerror = () => {
      warmed.worker.terminate();
      if (warmedCapture === warmed) warmedCapture = undefined;
    };
    warmed.worker.postMessage(workerInit);
  }

  function sendPrepared() {
    if (!prepared || pending.size >= inFlightLimit || !capture || stream?.readyState !== WebSocket.OPEN
        || stream.bufferedAmount > MAX_BUFFERED_BYTES) return;
    const job = prepared;
    prepared = undefined;
    if (job.mirror !== mirror || performance.now() - job.sent > MAX_PREPARED_AGE_MS) {
      job.bitmap.close();
      return;
    }
    const {id: frameId, bitmap, ...meta} = job;
    pending.set(frameId, meta);
    capture.postMessage(job, [bitmap]);
  }

  function connect(mode = "neural", garmentId = null) {
    const photoreal = mode === "fashn_livemirror";
    const hd = photoreal && document.body.dataset.hdRoi === "enabled";
    const protocol = hd ? ["fashn-livemirror-v7", "fashn-livemirror-v4"] :
      (photoreal ? "fashn-livemirror-v4" : (semantic ? "pfwarp-v31" : "pfwarp-v30"));
    stop({keepCapture: true});
    const warmed = warmedCapture;
    warmedCapture = undefined;
    inFlightLimit = photoreal ? LIVEMIRROR_IN_FLIGHT : MAX_IN_FLIGHT;
    captureSlots = photoreal ? LIVEMIRROR_CAPTURE_SLOTS : 1;
    onStatus("正在连接全画幅实时试衣");
    const socketPort = document.body.dataset.neuralPort || "8771";
    const target = new URL(`ws://127.0.0.1:${socketPort}/ws`);
    if (photoreal) {
      if (!cameraSession) cameraSession = crypto.randomUUID().replaceAll("-", "");
      target.searchParams.set("camera_session", cameraSession);
      if (garmentId) target.searchParams.set("garment_id", garmentId);
    }
    const traceId = traceEnabled ? crypto.randomUUID().replaceAll("-", "") : null;
    if (traceId) target.searchParams.set("trace_id", traceId);
    const trace = (step, frameId) => {
      if (traceId) stage.dispatchEvent(new CustomEvent("vton-switch-trace", {detail: {
        step, frameId, traceId, garmentId, at: performance.now(),
      }}));
    };
    trace("connect");
    activeGarment = garmentId;
    awaitingKeyframe = photoreal;
    lastSubmit = lastHD = -Infinity;
    const socket = new WebSocket(target, protocol);
    stream = socket;
    socket.binaryType = "arraybuffer";
    const worker = warmed?.worker ?? new Worker(workerUrl);
    capture = worker;
    ready = warmed?.ready ?? false;
    if (ready) trace("workerReady");
    worker.onmessage = ({data}) => {
      if (capture !== worker || stream !== socket) return;
      if (data.ready) {
        ready = true;
        trace("workerReady");
        return;
      }
      if (data.error && data.id === undefined) {
        stop();
        onStatus("姿态追踪未能加载。");
        return;
      }
      if (!pending.has(data.id)) return;
      if (data.error) {
        pending.delete(data.id);
        sendPrepared();
        onStatus("全画幅试衣读取失败，可查看原画面或旧版 2D 网格。");
        return;
      }
      if (data.packet && socket.readyState === WebSocket.OPEN) socket.send(data.packet);
      else {
        pending.delete(data.id);
        sendPrepared();
        const pendingHint = data.acquiringParse ? "正在等待衣物分割" :
          (data.acquiringPose ? "正在寻找双肩" : "");
        if (pendingHint && status !== pendingHint) onStatus(pendingHint);
        status = pendingHint;
      }
    };
    worker.onerror = () => {
      if (capture !== worker) return;
      stop();
      onStatus("姿态追踪未能加载。");
    };
    if (!warmed) worker.postMessage(workerInit);
    socket.onopen = () => {
      if (stream === socket) {
        trace("socketOpen");
        onStatus("全画幅试衣已连接 · 保持双肩在画面内");
      }
    };
    socket.onclose = () => {
      if (stream !== socket) return;
      stop({keepCapture: true});
      onStatus("正在重连本机试衣服务");
      reconnectTimer = setTimeout(() => connect(mode, garmentId), 900);
    };
    socket.onmessage = async ({data}) => {
      if (stream !== socket || !(data instanceof ArrayBuffer) || data.byteLength <= HEADER) return;
      const meta = new DataView(data);
      const frameId = meta.getUint32(12, true);
      const job = pending.get(frameId);
      if (!job) return;
      const width = meta.getUint16(6, true);
      const height = meta.getUint16(8, true);
      if (meta.getUint32(0) !== MAGIC || meta.getUint8(4) !== version || width !== job.width || height !== job.height) {
        pending.delete(frameId);
        sendPrepared();
        return;
      }
      pending.delete(frameId);
      sendPrepared();
      const method = meta.getUint8(5);
      if (method === 4) return;  // The server acknowledged a superseded frame.
      if (method === 3) {
        const hint = hd && socket.protocol === "fashn-livemirror-v7"
          ? "试衣准备中 · 请保持双肩与胸口在画面内"
          : garmentId ? "试衣准备中 · 请让双肩和一侧手肘入镜"
          : photoreal ? "原画面 · 正在生成试衣关键帧" : "正在寻找上半身";
        if (status !== hint) onStatus(hint);
        status = hint;
        return;
      }
      let left = 0, top = 0, patchWidth = width, patchHeight = height, offset = HEADER;
      if (photoreal && data.byteLength !== HEADER + width * height * 4) {
        if (data.byteLength < HEADER + BOUNDS) return;
        left = meta.getUint16(HEADER, true);
        top = meta.getUint16(HEADER + 2, true);
        patchWidth = meta.getUint16(HEADER + 4, true);
        patchHeight = meta.getUint16(HEADER + 6, true);
        offset += BOUNDS;
      }
      if (!patchWidth || !patchHeight || left + patchWidth > width || top + patchHeight > height
          || data.byteLength !== offset + patchWidth * patchHeight * 4) return;
      try {
        trace("decodeStart", frameId);
        const pixels = new ImageData(new Uint8ClampedArray(data, offset), patchWidth, patchHeight);
        const direct = overlay && width === view.canvas.width && height === view.canvas.height;
        const bitmap = direct ? null : await createImageBitmap(pixels);
        if (stream !== socket || frameId <= (latest?.id || painted) || job.mirror !== mirror) {
          bitmap?.close();
          return;
        }
        latest?.bitmap?.close();
        const received = performance.now();
        const sent = meta.getFloat64(16, true);
        // Short server stalls can send several distinct patches back together.
        // Keep the latest pending paints in order while they are still useful.
        if (direct && latest?.pixels && latest.id > painted && latest.mirror === job.mirror
            && sent - latest.sent <= 2 * MAX_QUEUED_PAINT_AGE_MS) {
          queuedPaints.push(latest);
          if (queuedPaints.length > MAX_QUEUED_PAINTS) queuedPaints.shift();
        }
        latest = {id: frameId, bitmap, pixels: direct ? pixels : null, left, top,
          mirror: job.mirror, sent,
          modelMs: meta.getFloat32(24, true), serverMs: meta.getFloat32(28, true),
          method, received, bounds: [left / width, top / height, patchWidth / width, patchHeight / height]};
        if (method === 1) awaitingKeyframe = false;
        trace("decoded", frameId);
        const hints = {
          0: "全画幅神经试衣运行中", 1: socket.protocol === "fashn-livemirror-v7" ? "高清试衣 · 姿态随动" : "高画质 · 光流追帧",
          2: "极速预览 · 等待高画质关键帧",
        };
        const hint = hints[latest.method];
        if (status !== hint) onStatus(hint);
        status = hint;
      } catch (error) {
        console.warn("Could not decode the V3 garment patch", error);
      }
    };
  }

  function draw(video, frame, mirrored, now) {
    mirror = mirrored;
    const width = view.canvas.width, height = view.canvas.height;
    while (queuedPaints.length && (queuedPaints[0].id <= painted || queuedPaints[0].mirror !== mirrored
        || now - queuedPaints[0].received >= MAX_QUEUED_PAINT_AGE_MS)) queuedPaints.shift();
    const visible = queuedPaints.shift() || latest;
    const fresh = visible && visible.mirror === mirrored && now - visible.received < MAX_PATCH_AGE_MS;
    if (overlay) {
      // Native video updates underneath the overlay without repainting its pixels.
      if (overlayActive && fresh && visible.id === painted) return;
      if (overlayActive) view.clearRect(...(overlayBounds ?? [0, 0, width, height]));
      overlayActive = false;
    } else {
      view.save();
      if (mirrored) view.setTransform(-1, 0, 0, 1, width, 0);
      view.drawImage(video, 0, 0, width, height);
      view.restore();
    }
    if (fresh) {
      if (visible.pixels) {
        view.putImageData(visible.pixels, visible.left, visible.top);
        overlayBounds = [visible.left, visible.top, visible.pixels.width, visible.pixels.height];
      }
      else {
        const [left, top, patchWidth, patchHeight] = visible.bounds;
        overlayBounds = [left * width, top * height, patchWidth * width, patchHeight * height];
        view.drawImage(visible.bitmap, ...overlayBounds);
      }
      overlayActive = Boolean(overlay);
      if (visible.id !== painted && visible.method !== 3) {
        painted = visible.id;
        onFrame(now - visible.sent, visible.modelMs, visible.serverMs, visible.method);
        stage.dispatchEvent(new CustomEvent("vton-neural-paint", {detail: {
          id: painted, garmentId: activeGarment, sent: visible.sent, model: visible.modelMs,
          server: visible.serverMs, method: visible.method,
        }}));
      }
    }
  }

  function submit(video, now, mirrored) {
    if (!ready || !capture || preparing >= captureSlots || stream?.readyState !== WebSocket.OPEN
        || stream.bufferedAmount > MAX_BUFFERED_BYTES || !video.videoWidth || !video.videoHeight) return false;
    if (awaitingKeyframe && lastSubmit !== -Infinity && now - lastSubmit < KEYFRAME_BOOT_CAPTURE_INTERVAL) return false;
    lastSubmit = now;
    mirror = mirrored;
    const landscape = video.videoWidth >= video.videoHeight;
    const offeredHD = stream.protocol === "fashn-livemirror-v7";
    const [videoWidth, videoHeight] = [video.videoWidth, video.videoHeight];
    const actualHD = Math.min(videoWidth, videoHeight) >= 320 && Math.max(videoWidth, videoHeight) <= 1280
      && videoWidth * videoHeight <= 1280 * 720;
    const [width, height] = offeredHD ? (actualHD ? [videoWidth, videoHeight] : (landscape ? [1280, 720] : [720, 1280]))
      : (landscape ? [576, 320] : [384, 576]);
    if (overlay && document.body.dataset.hdRoi === "enabled" &&
        (view.canvas.width !== (offeredHD ? width : videoWidth) || view.canvas.height !== (offeredHD ? height : videoHeight))) {
      view.canvas.width = offeredHD ? width : videoWidth;
      view.canvas.height = offeredHD ? height : videoHeight;
      overlayActive = false;
      overlayBounds = undefined;
    }
    const worker = capture;
    const socket = stream;
    const trackOnly = offeredHD && now - lastHD < HD_CAPTURE_INTERVAL_MS;
    if (offeredHD && !trackOnly) lastHD = now;
    const job = {id: ++id, width, height, mirror: mirrored, sent: now, hd: offeredHD && !trackOnly, trackOnly};
    preparing++;
    const [sampleWidth, sampleHeight] = trackOnly ? (landscape ? [320, 180] : [180, 320]) : [width, height];
    const bitmap = job.hd && actualHD ? createImageBitmap(video) :
      createImageBitmap(video, {resizeWidth: sampleWidth, resizeHeight: sampleHeight, resizeQuality: job.hd ? "high" : "low"});
    bitmap.then(bitmap => {
      if (worker !== capture || socket !== stream) {
        bitmap.close();
        return;
      }
      preparing--;
      // A slower resize can finish after the newer frame has already been sent.
      if (job.id <= newestPreparedId) {
        bitmap.close();
        return;
      }
      newestPreparedId = job.id;
      prepared?.bitmap.close();
      prepared = {...job, bitmap};
      sendPrepared();
    }, () => {
      if (worker === capture && socket === stream) preparing--;
    });
    return true;
  }

  return {start: connect, stop, draw, submit, prewarm,
    hasPatch: () => Boolean(latest && latest.method !== 3),
    needsPaint: now => queuedPaints.length > 0 || Boolean(
      latest && latest.method !== 3 && latest.id !== painted && now - latest.received < MAX_PATCH_AGE_MS
    )};
}
