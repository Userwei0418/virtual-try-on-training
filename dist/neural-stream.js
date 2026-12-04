const WIDTH = 384;
const HEIGHT = 576;
const POINTS = 33 * 4;
const REQUEST_HEADER = 12;
const REPLY_HEADER = 20;
const FRAME_BYTES = WIDTH * HEIGHT * 4;
const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

function videoCrop(landmarks, width, height, previous) {
  if (!landmarks || Math.min(landmarks[11].visibility, landmarks[12].visibility) < .52) return null;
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
  const crop = document.createElement("canvas");
  crop.width = WIDTH;
  crop.height = HEIGHT;
  const input = crop.getContext("2d", { willReadFrequently: true });
  const pool = Array.from({ length: 2 }, () => {
    const snapshot = document.createElement("canvas");
    snapshot.width = stage.width;
    snapshot.height = stage.height;
    return snapshot;
  });
  const output = document.createElement("canvas");
  output.width = WIDTH;
  output.height = HEIGHT;
  const patch = output.getContext("2d");
  const view = stage.getContext("2d");
  let socket;
  const jobs = new Map();
  let box;
  let id = 0;

  function stop() {
    socket?.close();
    socket = undefined;
    box = undefined;
    for (const { snapshot } of jobs.values()) pool.push(snapshot);
    jobs.clear();
  }

  function start() {
    stop();
    onStatus("正在连接本机 M5 神经试衣服务");
    const stream = new WebSocket("ws://127.0.0.1:8769/ws");
    socket = stream;
    stream.binaryType = "arraybuffer";
    stream.onopen = () => {
      if (socket === stream) onStatus("神经试衣已连接，请让双肩和腰部入镜");
    };
    stream.onclose = () => {
      if (socket !== stream) return;
      stop();
      onStatus("本机神经试衣服务等待已训练的权重。可切换原画面或 2D 网格。");
    };
    stream.onmessage = ({ data }) => {
      if (socket !== stream || data.byteLength !== REPLY_HEADER + FRAME_BYTES) return;
      const meta = new DataView(data);
      const id = meta.getUint32(0, true);
      const job = jobs.get(id);
      if (!job) return;
      const image = new ImageData(new Uint8ClampedArray(data, REPLY_HEADER), WIDTH, HEIGHT);
      patch.putImageData(image, 0, 0);
      const { frame, roi, mirror, snapshot } = job;
      view.save();
      if (mirror) {
        view.translate(stage.width, 0);
        view.scale(-1, 1);
      }
      view.drawImage(snapshot, 0, 0);
      view.drawImage(output, frame.x + roi.x * frame.w / job.width, frame.y + roi.y * frame.h / job.height,
        roi.w * frame.w / job.width, roi.h * frame.h / job.height);
      view.restore();
      onFrame(performance.now() - meta.getFloat64(4, true), meta.getFloat32(12, true), meta.getFloat32(16, true));
      jobs.delete(id);
      pool.push(snapshot);
    };
  }

  function submit(video, frame, landmarks, mirror, started) {
    if (!pool.length || socket?.readyState !== WebSocket.OPEN || socket.bufferedAmount > FRAME_BYTES) return false;
    const width = video.videoWidth;
    const height = video.videoHeight;
    box = videoCrop(landmarks, width, height, box);
    if (!box) return false;
    input.drawImage(video, box.x, box.y, box.w, box.h, 0, 0, WIDTH, HEIGHT);
    const snapshot = pool.pop();
    snapshot.getContext("2d").drawImage(video, frame.x, frame.y, frame.w, frame.h);
    const pixels = input.getImageData(0, 0, WIDTH, HEIGHT).data;
    const buffer = new ArrayBuffer(REQUEST_HEADER + POINTS * 4 + FRAME_BYTES);
    const header = new DataView(buffer);
    header.setUint32(0, ++id, true);
    header.setFloat64(4, started, true);
    const points = new Float32Array(buffer, REQUEST_HEADER, POINTS);
    landmarks.forEach((point, i) => points.set([
      (point.x * width - box.x) / box.w,
      (point.y * height - box.y) / box.h,
      point.z * width / box.w,
      point.visibility ?? 0,
    ], i * 4));
    new Uint8Array(buffer, REQUEST_HEADER + POINTS * 4).set(pixels);
    jobs.set(id, { frame, roi: box, mirror, snapshot, width, height });
    socket.send(buffer);
    return true;
  }

  return { start, stop, submit };
}
