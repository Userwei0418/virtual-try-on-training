const MAGIC = 0x56544f4e;
const HEADER = 32;
const BOUNDS = 8;
const MAX_IN_FLIGHT = 2;

export function createNeuralStreamV30(stage, onStatus, onFrame, overlay) {
  const semantic = document.body.dataset.neuralVersion === "v31";
  const version = semantic ? 4 : 3;

  const view = (overlay || stage).getContext("2d");
  const workerUrl = new URL("./neural-capture-worker-v30.js", import.meta.url);
  let stream, capture, latest, ready, mirror, status, id = 0;
  let painted = 0;
  let overlayActive = false;
  const pending = new Map();

  function stop() {
    const oldSocket = stream;
    stream = undefined;
    oldSocket?.close();
    capture?.terminate();
    capture = undefined;
    ready = false;
    latest?.bitmap.close();
    latest = undefined;
    if (overlayActive) view.clearRect(0, 0, view.canvas.width, view.canvas.height);
    overlayActive = false;
    for (const job of pending.values()) job.bitmap?.close();
    pending.clear();
  }

  function connect(mode = "neural") {
    const photoreal = mode === "fashn_livemirror";
    const protocol = photoreal ? "fashn-livemirror-v4" : (semantic ? "pfwarp-v31" : "pfwarp-v30");
    stop();
    onStatus("正在连接本机 M5 全画幅神经试衣");
    const socketPort = document.body.dataset.neuralPort || "8771";
    const socket = new WebSocket(`ws://127.0.0.1:${socketPort}/ws`, protocol);
    stream = socket;
    socket.binaryType = "arraybuffer";
    const worker = new Worker(workerUrl);
    capture = worker;
    worker.postMessage({init: true, semantic,
      nativeSemantic: document.body.dataset.semanticEngine !== "browser"});
    worker.onmessage = ({data}) => {
      if (capture !== worker) return;
      if (data.ready) {
        ready = true;
        return;
      }
      if (data.error) {
        pending.delete(data.id);
        onStatus("全画幅试衣读取失败，可查看原画面或旧版 2D 网格。");
        return;
      }
      if (!pending.has(data.id)) return;
      if (data.packet && socket.readyState === WebSocket.OPEN) socket.send(data.packet);
      else {
        pending.delete(data.id);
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
    socket.onopen = () => {
      if (stream === socket) onStatus("全画幅试衣已连接 · 保持双肩在画面内");
    };
    socket.onclose = () => {
      if (stream !== socket) return;
      stop();
      onStatus("本机 V3 神经试衣服务未连接。");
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
        return;
      }
      pending.delete(frameId);
      const method = meta.getUint8(5);
      if (method === 3) {
        if (status !== "正在寻找上半身") onStatus("正在寻找上半身");
        status = "正在寻找上半身";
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
        const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(data, offset), patchWidth, patchHeight));
        if (stream !== socket || frameId <= (latest?.id || painted) || job.mirror !== mirror) {
          bitmap.close();
          return;
        }
        latest?.bitmap.close();
        latest = {id: frameId, bitmap, mirror: job.mirror, sent: meta.getFloat64(16, true),
          modelMs: meta.getFloat32(24, true), serverMs: meta.getFloat32(28, true),
          method, received: performance.now(), bounds: [left / width, top / height, patchWidth / width, patchHeight / height]};
        const hints = {
          0: "全画幅神经试衣运行中", 1: "高画质 · 光流追帧",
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
    const fresh = latest && latest.mirror === mirrored && now - latest.received < 180;
    if (overlay) {
      // Native video updates underneath the overlay without repainting its pixels.
      if (overlayActive && fresh && latest.id === painted) return;
      if (overlayActive) view.clearRect(0, 0, width, height);
      overlayActive = false;
    } else {
      view.save();
      if (mirrored) view.setTransform(-1, 0, 0, 1, width, 0);
      view.drawImage(video, 0, 0, width, height);
      view.restore();
    }
    if (fresh) {
      const [left, top, patchWidth, patchHeight] = latest.bounds;
      view.drawImage(latest.bitmap, left * width, top * height, patchWidth * width, patchHeight * height);
      overlayActive = Boolean(overlay);
      if (latest.id !== painted && latest.method !== 3) {
        painted = latest.id;
        onFrame(now - latest.sent, latest.modelMs, latest.serverMs, latest.method);
        stage.dispatchEvent(new CustomEvent("vton-neural-paint", {detail: {
          id: painted, sent: latest.sent, model: latest.modelMs, server: latest.serverMs, method: latest.method,
        }}));
      }
    }
  }

  function flushBitmapQueue(worker) {
    for (const [frameId, job] of pending) {
      if (job.dispatched) continue;
      if (!job.bitmap) return;
      const {bitmap, sent, width, height, mirror} = job;
      worker.postMessage({id: frameId, bitmap, sent, width, height, mirror}, [bitmap]);
      job.dispatched = true;
      delete job.bitmap;
    }
  }

  function submit(video, now) {
    if (!ready || !capture || stream?.readyState !== WebSocket.OPEN || pending.size >= MAX_IN_FLIGHT
        || stream.bufferedAmount > 600000) return false;
    const landscape = video.videoWidth >= video.videoHeight;
    const [width, height] = landscape ? [576, 320] : [384, 576];
    const frameId = ++id;
    const worker = capture;
    const job = {width, height, mirror, sent: now};
    pending.set(frameId, job);
    createImageBitmap(video, {resizeWidth: width, resizeHeight: height, resizeQuality: "low"}).then(bitmap => {
      if (worker !== capture || !pending.has(frameId)) {
        bitmap.close();
        return;
      }
      job.bitmap = bitmap;
      flushBitmapQueue(worker);
    }, () => {
      pending.delete(frameId);
      if (worker === capture) flushBitmapQueue(worker);
    });
    return true;
  }

  return {start: connect, stop, draw, submit,
    hasPatch: () => Boolean(latest && latest.method !== 3),
    needsPaint: now => Boolean(latest && latest.method !== 3 && latest.id !== painted && now - latest.received < 180)};
}
