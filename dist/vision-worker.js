globalThis.exports = {};
globalThis.module = { exports: globalThis.exports };
importScripts("./assets/vision/vision_worker_bundle.js");

const { FilesetResolver, ImageSegmenter, PoseLandmarker } = globalThis.module.exports;
const pathTo = name => new URL("./assets/" + name, self.location.href).href;
let model;
let kind;

async function load(type) {
  kind = type;
  const files = await FilesetResolver.forVisionTasks(pathTo("vision/wasm"));
  if (kind === "pose") {
    model = await PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: pathTo("pose_landmarker_lite.task") },
      runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: .55,
      minPosePresenceConfidence: .55, minTrackingConfidence: .55,
    });
  } else {
    model = await ImageSegmenter.createFromOptions(files, {
      baseOptions: { modelAssetPath: pathTo("selfie_multiclass_256x256.tflite") },
      runningMode: "VIDEO", outputCategoryMask: true, outputConfidenceMasks: false,
    });
  }
  self.postMessage({ type: "ready" });
}

function predict({ bitmap, now, sequence }) {
  try {
    if (kind === "pose") {
      const { landmarks } = model.detectForVideo(bitmap, now);
      self.postMessage({ type: "pose", points: landmarks[0] ?? null, sequence });
    } else {
      model.segmentForVideo(bitmap, now, ({ categoryMask }) => {
        if (!categoryMask) {
          self.postMessage({ type: "mask", sequence });
          return;
        }
        const { width, height } = categoryMask;
        const categories = new Uint8Array(categoryMask.getAsUint8Array());
        self.postMessage({ type: "mask", categories, width, height, sequence }, [categories.buffer]);
      });
    }
  } catch (error) {
    self.postMessage({ type: "error", message: error.message, sequence });
  } finally {
    bitmap.close();
  }
}

self.onmessage = ({ data }) => {
  if (data.type === "init") {
    load(data.kind).catch(error => self.postMessage({ type: "error", message: error.message }));
  } else {
    predict(data);
  }
};
