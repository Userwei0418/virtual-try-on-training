globalThis.exports = {};
globalThis.module = {exports: globalThis.exports};
importScripts("./assets/vision/vision_worker_bundle.js");

const {FilesetResolver, ImageSegmenter, PoseLandmarker} = globalThis.module.exports;
const path = name => new URL("./assets/" + name, self.location.href).href;
const interval = 1000 / 15;
const clip = (x, low, high) => Math.min(high, Math.max(low, x));
const source = new OffscreenCanvas(576, 320);
const sourceContext = source.getContext("2d", {alpha: false});
const poseImage = new OffscreenCanvas(256, 144);
const poseContext = poseImage.getContext("2d", {alpha: false});
const segmentationImage = new OffscreenCanvas(256, 144);
const segmentationContext = segmentationImage.getContext("2d", {alpha: false});
let landmarker, segmenter, newestParse;
let lastParseAt = -Infinity;
let modelVersion = 3;
let lastPoseAt = -Infinity;
let previous, latest;
let mirrorMode;
let poseFailed = false;
let byteCopy = typeof VideoFrame === "function";
let captures = Promise.resolve();
const spareReadbacks = [];

async function init(semanticEnabled, nativeSemantic) {
  modelVersion = semanticEnabled ? 4 : 3;
  const files = await FilesetResolver.forVisionTasks(path("vision/wasm"));
  landmarker = await PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: path("pose_landmarker_lite.task"), delegate: "CPU"},
    runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: .35,
    minPosePresenceConfidence: .38, minTrackingConfidence: .45,
  });
  if (semanticEnabled && !nativeSemantic) {
    segmenter = await ImageSegmenter.createFromOptions(files, {
      baseOptions: {modelAssetPath: path("selfie_multiclass_256x256.tflite"), delegate: "CPU"},
      runningMode: "VIDEO", outputCategoryMask: false, outputConfidenceMasks: true,
    });
  }
  self.postMessage({ready: true});
}

function updatePose(now, mirror) {
  if (mirrorMode !== mirror) {
    mirrorMode = mirror;
    previous = latest = newestParse = undefined;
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

function updateParse(now) {
  if (!segmenter || now - lastParseAt < interval) return;
  lastParseAt = now;
  const landscape = source.width > source.height;
  const [width, height] = landscape ? [96, 54] : [64, 96];
  const inputWidth = landscape ? 256 : 96;
  if (segmentationImage.width !== inputWidth) segmentationImage.width = inputWidth;
  segmentationContext.drawImage(source, 0, 0, segmentationImage.width, segmentationImage.height);
  segmenter.segmentForVideo(segmentationImage, now, result => {
    if (result.confidenceMasks?.length !== 6) return;
    const probability = new Uint8Array(width * height * 6);
    result.confidenceMasks.forEach((mask, channel) => {
      const field = mask.getAsFloat32Array();
      let offset = channel * width * height;
      for (let y = 0; y < height; y++) {
        const start = Math.min(mask.height - 1, Math.floor((y + .5) * mask.height / height)) * mask.width;
        for (let x = 0; x < width; x++) {
          const imageX = Math.min(mask.width - 1, Math.floor((x + .5) * mask.width / width));
          probability[offset++] = Math.round(255 * clip(field[start + imageX], 0, 1));
        }
      }
    });
    newestParse = probability;
  });
}

async function frameBytes(bitmap, width, height, sent) {
  if (!byteCopy) return null;
  const length = width * height * 4;
  const spare = spareReadbacks.findIndex(bytes => bytes.length === length);
  const bytes = spare < 0 ? new Uint8Array(length) : spareReadbacks.splice(spare, 1)[0];
  let frame;
  try {
    frame = new VideoFrame(bitmap, {timestamp: Math.round(sent * 1000)});
    await frame.copyTo(bytes, {format: "RGBA", layout: [{offset: 0, stride: width * 4}]});
    return bytes;
  } catch {
    byteCopy = false;
    return null;
  } finally {
    frame?.close();
  }
}

async function capture(data, readback) {
  const {id, bitmap, sent, width, height, mirror} = data;
  let copied;
  try {
    if (source.width !== width || source.height !== height) {
      source.width = width;
      source.height = height;
      previous = latest = newestParse = undefined;
    }
    const drawSource = () => {
      sourceContext.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? width : 0, 0);
      sourceContext.drawImage(bitmap, 0, 0, width, height);
    };
    const sourceNeeded = !byteCopy || mirrorMode !== mirror || sent - lastPoseAt >= interval
      || (segmenter && sent - lastParseAt >= interval);
    if (sourceNeeded) drawSource();
    updatePose(sent, mirror);
    updateParse(sent);
    const points = framePoints(sent);
    const canUsePose = points && points[11][3] >= .35 && points[12][3] >= .35;
    copied = await readback;
    if (!canUsePose && modelVersion === 3) {
      self.postMessage({id, acquiringPose: true});
      return;
    }
    if (segmenter && !newestParse) {
      self.postMessage({id, acquiringParse: true});
      return;
    }
    if (!copied && !sourceNeeded) drawSource();
    const rgba = copied ?? sourceContext.getImageData(0, 0, width, height).data;
    const pixelOffset = 24 + 33 * 16;
    const rgbLength = width * height * 3;
    const parseLength = newestParse?.byteLength ?? 0;
    const packet = new ArrayBuffer(pixelOffset + rgbLength + parseLength);
    const meta = new DataView(packet);
    meta.setUint32(0, 0x56544f4e);
    meta.setUint8(4, modelVersion);
    meta.setUint8(5, segmenter ? 1 : 0);
    meta.setUint16(6, width, true);
    meta.setUint16(8, height, true);
    meta.setUint32(12, id, true);
    meta.setFloat64(16, sent, true);
    const pose = new Float32Array(packet, 24, 132);
    (canUsePose ? points : []).forEach((point, i) => {
      for (let j = 0; j < 4; j++) pose[i * 4 + j] = Number.isFinite(point[j]) ? clip(point[j], -9, 9) : 0;
    });
    const rgb = new Uint8Array(packet, pixelOffset, rgbLength);
    const flip = Boolean(copied) && mirror;
    let to = 0;
    for (let row = 0; row < height; row++) {
      let from = (row * width + (flip ? width - 1 : 0)) * 4;
      for (let column = 0; column < width; column++) {
        rgb[to++] = rgba[from];
        rgb[to++] = rgba[from + 1];
        rgb[to++] = rgba[from + 2];
        from += flip ? -4 : 4;
      }
    }
    if (parseLength) new Uint8Array(packet, pixelOffset + rgbLength).set(newestParse);
    self.postMessage({id, packet, capturePath: copied ? "webcodecs" : "canvas"}, [packet]);
  } catch (error) {
    self.postMessage({id, error: error.message});
  } finally {
    if (copied && spareReadbacks.length < 2) spareReadbacks.push(copied);
    bitmap.close();
  }
}

self.onmessage = ({data}) => {
  if (data.init) init(data.semantic, data.nativeSemantic).catch(error => self.postMessage({error: error.message}));
  else {
    const readback = frameBytes(data.bitmap, data.width, data.height, data.sent);
    // Prepare pixels while the previous frame finishes, but feed PoseLandmarker in timestamp order.
    captures = captures.then(() => capture(data, readback));
  }
};
