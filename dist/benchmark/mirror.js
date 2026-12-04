import { loadClassifier, toCanvasPoints } from "../geometry.js";
import { createRenderer } from "../render.js";

const stress = new URLSearchParams(location.search).get("set") === "stress";
const poses = stress ? ["contrast", "turn40", "crossed"] : ["front", "side", "arm"];
const labels = { front: "正面", side: "侧身", arm: "抬手",
  contrast: "撞色原衣", turn40: "40° 侧身", crossed: "双臂交叉" };
const controls = Object.fromEntries(["run", "save", "status", "frames"].map(key => [key, document.getElementById(key)]));
let report;
let sequence = 0;

async function loadImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

function waitFor(worker, target) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(reject, new Error("姿态或分割 worker 超时")), 30000);
    function finish(complete, value) {
      clearTimeout(timer);
      worker.removeEventListener("message", onMessage);
      worker.removeEventListener("error", onError);
      complete(value);
    }
    function onMessage({ data }) {
      if (data.type === "error") finish(reject, new Error(data.message));
      if (data.type === target) finish(resolve, data);
    }
    function onError(event) {
      finish(reject, new Error(event.message || "无法启动视觉模型"));
    }
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
  });
}

function startWorker(kind) {
  const worker = new Worker("../vision-worker.js");
  const ready = waitFor(worker, "ready");
  worker.postMessage({ type: "init", kind });
  return { worker, ready };
}

async function predict(worker, source, type, width, now, sequence) {
  const bitmap = await createImageBitmap(source, {
    resizeWidth: width,
    resizeHeight: Math.round(width * source.height / source.width),
    resizeQuality: "low",
  });
  const prediction = waitFor(worker, type);
  worker.postMessage({ type: "frame", bitmap, now, sequence }, [bitmap]);
  return prediction;
}

function masksFor({ categories, width, height }) {
  if (!categories) throw new Error("分割模型没有返回像素掩码");
  const make = () => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    return { canvas, ctx, pixels: ctx.createImageData(width, height) };
  };
  const skin = make();
  const clothing = make();
  let clothingCount = 0;
  for (let i = 0; i < categories.length; i++) {
    const isClothing = categories[i] === 4;
    skin.pixels.data[4 * i + 3] = categories[i] === 2 ? 255 : 0;
    clothing.pixels.data[4 * i + 3] = isClothing ? 255 : 0;
    clothingCount += Number(isClothing);
  }
  skin.ctx.putImageData(skin.pixels, 0, 0);
  clothing.ctx.putImageData(clothing.pixels, 0, 0);
  return {
    skinMask: skin.canvas,
    clothingMask: clothingCount > categories.length * .018 ? clothing.canvas : null,
  };
}

async function run() {
  controls.run.disabled = true;
  controls.save.disabled = true;
  controls.frames.replaceChildren();
  controls.status.textContent = "正在加载模型";
  const began = performance.now();
  const poseTracker = startWorker("pose");
  const segmenter = startWorker("mask");
  try {
    const [garment, model, ...sources] = await Promise.all([
      loadImage("../assets/field-tee-photo.png"),
      fetch("../assets/occlusion-model.json").then(response => response.json()),
      ...poses.map(key => loadImage(`./${stress ? "neural-inputs" : "inputs"}/${key}.png`)),
      poseTracker.ready, segmenter.ready,
    ]);
    const canvas = document.createElement("canvas");
    canvas.width = sources[0].width;
    canvas.height = sources[0].height;
    const frame = { x: 0, y: 0, w: canvas.width, h: canvas.height };
    // The current mirror calibrates the same RGBA garment to its mesh coordinates.
    const texture = document.createElement("canvas");
    texture.width = 900;
    texture.height = 820;
    const scaleX = 790 / 1190;
    const scaleY = 705 / 1101;
    texture.getContext("2d").drawImage(garment, 55 - 62 * scaleX, 68 - 51 * scaleY,
      garment.naturalWidth * scaleX, garment.naturalHeight * scaleY);
    const draw = createRenderer(canvas, texture, loadClassifier(model));
    const ctx = canvas.getContext("2d");
    const load_ms = performance.now() - began;

    async function render(source) {
      const start = performance.now();
      const id = ++sequence;
      const [pose, mask] = await Promise.all([
        predict(poseTracker.worker, source, "pose", 416, start, id),
        predict(segmenter.worker, source, "mask", 288, start, id),
      ]);
      const points = pose.points ? toCanvasPoints(pose.points, frame) : null;
      const stats = draw({ source, frame, points, ...masksFor(mask),
        relight: true, matteFrame: id, occlusion: true, mirror: false });
      ctx.getImageData(0, 0, 1, 1);
      return { ...stats, ms: performance.now() - start };
    }

    const { ms: warmup_ms } = await render(sources[0]);
    const rows = {};
    for (let index = 0; index < poses.length; index++) {
      const key = poses[index];
      rows[key] = { ...await render(sources[index]), png: canvas.toDataURL("image/png") };
      const img = new Image();
      img.src = rows[key].png;
      img.alt = labels[key];
      controls.frames.append(img);
    }

    const gpuProbe = document.createElement("canvas").getContext("webgl");
    const gpuInfo = gpuProbe?.getExtension("WEBGL_debug_renderer_info");
    const gpu = gpuInfo ? gpuProbe.getParameter(gpuInfo.UNMASKED_RENDERER_WEBGL) : null;
    const median_ms = Object.values(rows).map(row => row.ms).sort((a, b) => a - b)[1];
    report = { user_agent: navigator.userAgent, gpu, load_ms, warmup_ms, median_ms, rows };
    controls.status.textContent = `三张对照已生成，单帧中位数 ${median_ms.toFixed(1)} 毫秒`;
    controls.save.disabled = false;
  } catch (error) {
    controls.status.textContent = `运行失败：${error.message}`;
    throw error;
  } finally {
    poseTracker.worker.terminate();
    segmenter.worker.terminate();
    controls.run.disabled = false;
  }
}

controls.run.addEventListener("click", run);
controls.save.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(report)], { type: "application/json" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: stress ? "browser-vton-stress-results.json" : "browser-vton-results.json" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
