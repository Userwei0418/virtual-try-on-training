globalThis.exports = {};
globalThis.module = {exports: globalThis.exports};
importScripts("./assets/vision/vision_worker_bundle.js");

const {FilesetResolver, PoseLandmarker} = globalThis.module.exports;
const path = name => new URL("./assets/" + name, self.location.href).href;
const interval = 1000 / 15;
const clip = (x, low, high) => Math.min(high, Math.max(low, x));
const source = new OffscreenCanvas(576, 320);
const sourceContext = source.getContext("2d", {alpha: false});
const poseImage = new OffscreenCanvas(256, 144);
const poseContext = poseImage.getContext("2d", {alpha: false});
let landmarker;
let lastPoseAt = -Infinity;
let previous, latest;
let mirrorMode;
let poseFailed = false;

async function init() {
  const files = await FilesetResolver.forVisionTasks(path("vision/wasm"));
  landmarker = await PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: path("pose_landmarker_lite.task"), delegate: "CPU"},
    runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: .35,
    minPosePresenceConfidence: .38, minTrackingConfidence: .45,
  });
  self.postMessage({ready: true});
}

function updatePose(now, mirror) {
  if (mirrorMode !== mirror) {
    mirrorMode = mirror;
    previous = latest = undefined;
  }
  if (!landmarker || now - lastPoseAt < interval) return;
  lastPoseAt = now;
  const width = source.width > source.height ? 256 : 96;
  if (poseImage.width !== width) poseImage.width = width;
  // After a lost track, retry with enough virtual margin for a cropped chin.
  const pad = poseFailed ? 20 : 0;
  const scaled = poseImage.height - pad;
  if (pad) poseContext.drawImage(source, 0, 0, source.width, 1, 0, 0, width, pad);
  poseContext.drawImage(source, 0, pad, width, scaled);
  const found = landmarker.detectForVideo(poseImage, now).landmarks[0];
  poseFailed = !found || Math.min(found[11].visibility, found[12].visibility) < .35;
  if (poseFailed) return;
  const coordinates = found.map(p => {
    const y = (p.y * poseImage.height - pad) / scaled;
    const visibility = p.x >= 0 && p.x <= 1 && y >= 0 && y <= 1 ? p.visibility : .01;
    return [p.x, y, p.z, visibility];
  });
  previous = latest;
  latest = {now, coordinates};
}

function framePoints(now) {
  if (!latest || now - latest.now > 190) return null;
  if (!previous) return latest.coordinates;
  const ratio = clip((now - latest.now) / (latest.now - previous.now), 0, .52);
  return latest.coordinates.map((point, i) => {
    const before = previous.coordinates[i];
    if (point[3] < .25 || before[3] < .25) return point;
    const projected = point.slice(0, 3).map((value, j) => value + clip(value - before[j], -.11, .11) * ratio);
    const visibility = projected[0] >= 0 && projected[0] <= 1 && projected[1] >= 0 && projected[1] <= 1 ? point[3] : .01;
    return [...projected, visibility];
  });
}

function capture(data) {
  const {id, bitmap, sent, width, height, mirror} = data;
  try {
    if (source.width !== width || source.height !== height) {
      source.width = width;
      source.height = height;
      previous = latest = undefined;
    }
    sourceContext.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? width : 0, 0);
    sourceContext.drawImage(bitmap, 0, 0, width, height);
    updatePose(sent, mirror);
    const points = framePoints(sent);
    if (!points || points[11][3] < .35 || points[12][3] < .35) {
      self.postMessage({id, acquiringPose: true});
      return;
    }
    const rgba = sourceContext.getImageData(0, 0, width, height).data;
    const pixelOffset = 24 + 33 * 16;
    const packet = new ArrayBuffer(pixelOffset + width * height * 3);
    const meta = new DataView(packet);
    meta.setUint32(0, 0x56544f4e);
    meta.setUint8(4, 3);
    meta.setUint16(6, width, true);
    meta.setUint16(8, height, true);
    meta.setUint32(12, id, true);
    meta.setFloat64(16, sent, true);
    const pose = new Float32Array(packet, 24, 132);
    points.forEach((point, i) => {
      for (let j = 0; j < 4; j++) pose[i * 4 + j] = Number.isFinite(point[j]) ? clip(point[j], -9, 9) : 0;
    });
    const rgb = new Uint8Array(packet, pixelOffset);
    for (let from = 0, to = 0; from < rgba.length; from += 4, to += 3) {
      rgb[to] = rgba[from];
      rgb[to + 1] = rgba[from + 1];
      rgb[to + 2] = rgba[from + 2];
    }
    self.postMessage({id, packet}, [packet]);
  } catch (error) {
    self.postMessage({id, error: error.message});
  } finally {
    bitmap.close();
  }
}

self.onmessage = ({data}) => {
  if (data.init) init().catch(error => self.postMessage({error: error.message}));
  else capture(data);
};
