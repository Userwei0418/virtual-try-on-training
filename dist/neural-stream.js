const WIDTH = 384;
const HEIGHT = 576;
const POINTS = 33 * 4;
const REQUEST_HEADER = 12;
const PIXEL_OFFSET = REQUEST_HEADER + POINTS * Float32Array.BYTES_PER_ELEMENT;
const REPLY_HEADER = 20;
const FRAME_BYTES = WIDTH * HEIGHT * 4;
const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

function videoCrop(landmarks, width, height, previous) {
  if (!landmarks || landmarks.length !== 33 || !width || !height ||
      Math.min(landmarks[11].visibility ?? 0, landmarks[12].visibility ?? 0) < .52) return null;
  const [ls, rs, lh, rh] = [11, 12, 23, 24].map(i => landmarks[i]);
  const cx = (ls.x + rs.x) * width / 2;
  const cy = (ls.y + rs.y) * height / 2;
  const span = Math.hypot((ls.x - rs.x) * width, (ls.y - rs.y) * height);
  if (span < width * .045) return null;
  const torso = Math.min(lh.visibility, rh.visibility) < .42 ? 1.10 * span
    : clip((lh.y + rh.y) * height / 2 - cy, .63 * span, 1.85 * span);
  const h = Math.min(Math.round(Math.max(3.15 * span, 2.6 * torso) / 3) * 3,
    Math.floor(height / 3) * 3, Math.floor(width / 2) * 3);
  const w = h * 2 / 3;
  const x = clip(cx - w / 2, 0, width - w);
  const y = clip(cy - h * .37, 0, height - h);
  if (!previous) return { x, y, w, h };
  const mixedH = Math.round((previous.h * .73 + h * .27) / 3) * 3;
  const mixedW = mixedH * 2 / 3;
  return {
    x: clip(previous.x * .73 + x * .27, 0, width - mixedW),
    y: clip(previous.y * .73 + y * .27, 0, height - mixedH),
    w: mixedW, h: mixedH,
  };
}

export function createNeuralStream(stage, onStatus, onFrame) {
  const output = document.createElement("canvas");
  output.width = WIDTH;
  output.height = HEIGHT;
  const patch = output.getContext("2d");
  const view = stage.getContext("2d");
  const workerUrl = new URL("./neural-capture-worker.js", import.meta.url);
  let capture;
  let socket;
  let latest;
  let box;
  let id = 0;
  const jobs = new Map();

  function stop() {
    const previous = socket;
    socket = undefined;
    previous?.close();
    capture?.terminate();
    capture = undefined;
    latest = box = undefined;
    for (const job of jobs.values()) job.bitmap?.close();
    jobs.clear();
  }

  function start() {
    stop();
    onStatus("正在连接本机 M5 神经试衣服务");
    const worker = new Worker(workerUrl);
    capture = worker;
    const stream = new WebSocket("ws://127.0.0.1:8769/ws", "pfwarp-v20");
    socket = stream;
    stream.binaryType = "arraybuffer";
    worker.onmessage = ({data}) => {
      if (capture !== worker || !jobs.has(data.id)) return;
      if (!data.packet || socket?.readyState !== WebSocket.OPEN) {
        jobs.delete(data.id);
        if (data.error) onStatus("摄像头帧读取失败。可切换原画面或旧版 2D 网格。");
        return;
      }
      stream.send(data.packet);
    };
    worker.onerror = () => {
      if (capture === worker) {
        stop();
        onStatus("摄像头帧读取失败。可切换原画面或旧版 2D 网格。");
      }
    };
    stream.onopen = () => {
      if (socket === stream) onStatus("神经试衣已连接，请让头部和双肩入镜");
    };
    stream.onclose = () => {
      if (socket !== stream) return;
      stop();
      onStatus("本机神经试衣服务未连接。可切换原画面或旧版 2D 网格。");
    };
    stream.onmessage = ({data}) => {
      if (socket !== stream || data.byteLength !== REPLY_HEADER + FRAME_BYTES) return;
      const meta = new DataView(data);
      const frameId = meta.getUint32(0, true);
      const job = jobs.get(frameId);
      if (!job) return;
      jobs.delete(frameId);
      if (latest && frameId <= latest.id) return;
      const now = performance.now();
      const image = new ImageData(new Uint8ClampedArray(data, REPLY_HEADER), WIDTH, HEIGHT);
      patch.putImageData(image, 0, 0);
      latest = {id: frameId, received: now};
      onFrame(now - meta.getFloat64(4, true), meta.getFloat32(12, true), meta.getFloat32(16, true));
    };
  }

  function track(video, landmarks) {
    const next = videoCrop(landmarks, video.videoWidth, video.videoHeight, box);
    if (!next) latest = undefined;
    box = next;
  }

  function draw(video, frame, mirror, now) {
    view.save();
    if (mirror) {
      view.translate(stage.width, 0);
      view.scale(-1, 1);
    }
    view.drawImage(video, frame.x, frame.y, frame.w, frame.h);
    if (box && latest && now - latest.received < 180) {
      const xScale = frame.w / video.videoWidth;
      const yScale = frame.h / video.videoHeight;
      view.drawImage(output, frame.x + box.x * xScale, frame.y + box.y * yScale, box.w * xScale, box.h * yScale);
    }
    view.restore();
  }

  function submit(video, landmarks, started) {
    if (!box || !capture || jobs.size >= 2 || socket?.readyState !== WebSocket.OPEN ||
        socket.bufferedAmount > FRAME_BYTES) return false;
    const width = video.videoWidth;
    const height = video.videoHeight;
    const roi = {
      x: Math.round(box.x), y: Math.round(box.y),
      w: Math.round(box.w), h: Math.round(box.h),
    };
    const packet = new ArrayBuffer(PIXEL_OFFSET + FRAME_BYTES);
    const header = new DataView(packet);
    const frameId = ++id;
    header.setUint32(0, frameId, true);
    header.setFloat64(4, started, true);
    const points = new Float32Array(packet, REQUEST_HEADER, POINTS);
    if (!Number.isFinite(roi.w) || !Number.isFinite(roi.h) || roi.w < 3 || roi.h < 3) return false;
    landmarks.forEach((point, i) => {
      const x = (point.x * width - roi.x) / roi.w;
      const y = (point.y * height - roi.y) / roi.h;
      const z = point.z * width / roi.w;
      const valid = Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z);
      points.set(valid ? [clip(x, -9, 9), clip(y, -9, 9), clip(z, -9, 9),
                          clip(point.visibility || 0, 0, 1)] : [0, 0, 0, 0], i * 4);
    });
    jobs.set(frameId, {roi});
    const worker = capture;
    // Starting the bitmap in capture order and feeding one worker preserves WebSocket frame IDs.
    // A locked browser path can resolve bitmap promises out of order, so queue before sending.
    const job = jobs.get(frameId);
    job.bitmapPending = true;
    createImageBitmap(video, roi.x, roi.y, roi.w, roi.h, {resizeWidth: WIDTH, resizeHeight: HEIGHT})
      .then(bitmap => {
        if (capture !== worker || !jobs.has(frameId)) {
          bitmap.close();
          return;
        }
        job.bitmap = bitmap;
        job.packet = packet;
        flushBitmapQueue(worker);
      }, () => {
        jobs.delete(frameId);
        if (capture === worker) flushBitmapQueue(worker);
      });
    return true;
  }

  function flushBitmapQueue(worker) {
    for (const [frameId, job] of jobs) {
      if (!job.bitmapPending) continue;
      if (!job.bitmap) return;
      worker.postMessage({id: frameId, bitmap: job.bitmap, packet: job.packet, pixelsOffset: PIXEL_OFFSET},
        [job.bitmap, job.packet]);
      delete job.bitmap;
      delete job.packet;
      job.bitmapPending = false;
    }
  }

  return {start, stop, track, draw, submit};
}
