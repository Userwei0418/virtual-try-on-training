import { coverRect, loadClassifier, toCanvasPoints } from "./geometry.js";
import { createDemo, createRenderer } from "./render.js";
import { createNeuralStream } from "./neural-stream.js";
import { createNeuralStreamV30 } from "./neural-stream-v30.js?v=70a1";

const fullFrameNeural = ["v30", "v31", "v41", "v43", "v50", "v51", "v60"].includes(document.body.dataset.neuralVersion);

const ui = Object.fromEntries([
  "stage", "video", "camera", "demo", "occlusion", "mirror", "source-dot", "source-status",
  "guide", "status", "frame-rate", "neural-rate", "tracker-status", "model-status", "sample-garment", "material-status", "neural-overlay",
].map(id => [id, document.getElementById(id)]));
const { width, height } = ui.stage;
const demo = createDemo(width, height);
const asset = name => new URL("./assets/" + name, import.meta.url).href;

let mode = "demo";
let stream = null;
let sequence = 0;
let poseWorker = null;
let maskWorker = null;
let poseReady = false;
let maskReady = false;
let poseBusy = false;
let maskBusy = false;
let posePoints = null;
let lastLandmarks = null;
let rendering = document.getElementById("render-mode").value;
let selectedGarment = null;
const isNeural = () => rendering === "neural" || rendering === "fashn_livemirror";
let skin = null;
let skinPixels = null;
let clothing = null;
let clothingPixels = null;
let hasClothing = false;
let videoTime = -1;
let lastPoseAt = -Infinity;
let lastVideoFrameAt = -Infinity;
let lastClockFallbackAt = -Infinity;
let lastMaskAt = -Infinity;
let lastMaskRequest = -Infinity;
let presentedFrame = 0;
let drawnFrame = -1;
let videoFrameCallback = null;
let sourceStatusAt = -Infinity;
let trackerFailure = false;
let renderFrame;
let demoStarted = performance.now();
let frames = 0;
let fpsStarted = performance.now();
let updateFrames = 0;
let updateStarted = performance.now();
const neuralFactory = fullFrameNeural ? createNeuralStreamV30 : createNeuralStream;
const neural = neuralFactory(ui.stage, showStatus, (e2e, model, server, method) => {
  const now = performance.now();
  updateFrames++;
  if (now - updateStarted >= 950) {
    const fps = (updateFrames * 1000 / (now - updateStarted)).toFixed(1);
    ui["neural-rate"].textContent = `${rendering === "fashn_livemirror" ? "试衣更新" : "神经合成"} ${fps} FPS`;
    updateStarted = now;
    updateFrames = 0;
  }
  if (now - sourceStatusAt > 300) {
    sourceStatusAt = now;
    const processing = method === 1 ? "光流合成" : "神经推理";
    showStatus(`${processing} ${model.toFixed(1)} ms · 本机往返 ${e2e.toFixed(1)} ms`);
  }
}, ui["neural-overlay"]);

if (isNeural() && neural.prewarm) {
  if (window.requestIdleCallback) requestIdleCallback(() => { if (isNeural()) neural.prewarm(); }, {timeout: 650});
  else setTimeout(() => { if (isNeural()) neural.prewarm(); }, 0);
}

const garmentPicker = document.getElementById("garment-picker");
const garmentPreview = document.body.dataset.garmentPicker === "enabled"
  || new URLSearchParams(location.search).get("garments") === "preview";
if (garmentPicker && garmentPreview) {
  garmentPicker.hidden = false;
  import("./garment-picker-v60.js").then(({ mountGarmentPicker }) => mountGarmentPicker(garmentPicker, {
    port: document.body.dataset.neuralPort,
    onStatus: showStatus,
    onPending: () => { if (rendering === "fashn_livemirror") neural.stop({keepCapture: true}); },
    onSelect: id => {
      selectedGarment = id;
      document.querySelector(".garment-card").hidden = Boolean(id);
      if (stream && rendering === "fashn_livemirror") neural.start(rendering, selectedGarment);
      else if (id) showStatus("已选样衣，打开摄像头即可试穿。");
    },
  })).catch(error => showStatus(error.message));
}

function countFrame(now) {
  frames++;
  if (now - fpsStarted > 850) {
    const fps = Math.round(frames * 1000 / (now - fpsStarted));
    ui["frame-rate"].textContent = fps + " FPS";
    fpsStarted = now;
    frames = 0;
  }
}

function showStatus(text) {
  if (ui.status.textContent !== text) ui.status.textContent = text;
}

function setMode(next) {
  mode = next;
  ui["source-status"].textContent = next === "camera" ? "摄像头实时" : "示范动作";
  ui["source-dot"].classList.toggle("live", next === "camera");
  ui.camera.textContent = next === "camera" ? "关闭摄像头" : "打开摄像头";
  ui.camera.disabled = next !== "camera" && !poseReady;
  ui.guide.hidden = true;
  resetNeuralCounter();
  setMaskWorker(next === "camera" && rendering === "mesh");
  syncVideoLayers();
}

function syncVideoLayers() {
  const overlay = ui["neural-overlay"];
  if (!overlay) return;
  const liveNeural = mode === "camera" && isNeural();
  ui.video.hidden = overlay.hidden = !liveNeural;
  ui.stage.hidden = liveNeural;
  ui.video.classList.toggle("is-mirrored", ui.mirror.checked);
  if (document.body.dataset.hdRoi === "enabled") {
    const viewport = ui.video.parentElement;
    const portrait = liveNeural && ui.video.videoHeight > ui.video.videoWidth;
    viewport.style.aspectRatio = liveNeural && ui.video.videoWidth ? `${ui.video.videoWidth} / ${ui.video.videoHeight}` : "";
    viewport.style.maxWidth = portrait ? "min(100%, 56vh)" : "";
    viewport.style.marginInline = portrait ? "auto" : "";
  }
}

function resetNeuralCounter() {
  updateFrames = 0;
  updateStarted = performance.now();
  ui["neural-rate"].textContent = "神经合成 — FPS";
  ui["neural-rate"].hidden = mode !== "camera" || !isNeural();
}

function stopCamera() {
  ++sequence;
  if (videoFrameCallback !== null) ui.video.cancelVideoFrameCallback(videoFrameCallback);
  videoFrameCallback = null;
  presentedFrame = 0;
  drawnFrame = -1;
  lastVideoFrameAt = -Infinity;
  lastClockFallbackAt = -Infinity;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  ui.video.srcObject = null;
  posePoints = lastLandmarks = null;
  neural.stop();
  videoTime = -1;
  lastMaskAt = lastPoseAt = -Infinity;
  lastMaskRequest = -Infinity;
  trackerFailure = false;
  setMode("demo");
}

function countVideoFrames() {
  if (mode !== "camera") return;
  videoFrameCallback = ui.video.requestVideoFrameCallback((now, metadata) => {
    lastVideoFrameAt = now;
    presentedFrame = metadata.presentedFrames;
    countVideoFrames();
    if (fullFrameNeural && isNeural()) neural.submit(ui.video, now, ui.mirror.checked);
  });
}

async function toggleCamera() {
  if (mode === "camera") {
    stopCamera();
    showStatus("摄像头已关闭，正在播放示范。");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    showStatus("请通过本机预览地址在 Chrome 打开，然后启用摄像头。");
    return;
  }
  const request = ++sequence;
  ui.camera.disabled = true;
  showStatus("正在等待 Chrome 的摄像头权限…");
  try {
    const feed = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } },
    });
    if (request !== sequence) {
      feed.getTracks().forEach(track => track.stop());
      return;
    }
    stream = feed;
    ui.video.srcObject = feed;
    await ui.video.play();
    if (request !== sequence) return;
    for (const track of feed.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (stream !== feed) return;
        stopCamera();
        showStatus("摄像头连接已结束，正在播放示范。");
      }, { once: true });
    }
    setMode("camera");
    if (isNeural()) neural.start(rendering, selectedGarment);
    if (ui.video.requestVideoFrameCallback) countVideoFrames();
    fpsStarted = performance.now();
    frames = 0;
    if (!isNeural()) showStatus("摄像头已开启。请让头部和双肩入镜。");
  } catch (error) {
    if (request !== sequence) return;
    stopCamera();
    const hint = {
      NotAllowedError: "Chrome 摄像头权限未开启。请允许此站点访问摄像头后重试。",
      NotFoundError: "未找到可用的摄像头。",
      NotReadableError: "摄像头暂时不可用，可能正在被其他应用占用。",
    }[error.name];
    showStatus(hint ?? "无法启动摄像头，请检查 Chrome 的设备设置。");
  }
}

function copyPersonMask(mask) {
  if (!mask.categories) return;
  if (!skin || skin.canvas.width !== mask.width || skin.canvas.height !== mask.height) {
    const canvas = document.createElement("canvas");
    canvas.width = mask.width;
    canvas.height = mask.height;
    skin = canvas.getContext("2d");
    skinPixels = skin.createImageData(mask.width, mask.height);
    const garmentCanvas = document.createElement("canvas");
    garmentCanvas.width = mask.width;
    garmentCanvas.height = mask.height;
    clothing = garmentCanvas.getContext("2d");
    clothingPixels = clothing.createImageData(mask.width, mask.height);
  }
  const skinAlpha = skinPixels.data;
  const clothingAlpha = clothingPixels.data;
  let clothingCount = 0;
  for (let i = 0; i < mask.categories.length; i++) {
    const isClothing = mask.categories[i] === 4;
    skinAlpha[i * 4 + 3] = mask.categories[i] === 2 ? 255 : 0;
    clothingAlpha[i * 4 + 3] = isClothing ? 255 : 0;
    clothingCount += Number(isClothing);
  }
  skin.putImageData(skinPixels, 0, 0);
  clothing.putImageData(clothingPixels, 0, 0);
  hasClothing = clothingCount > mask.categories.length * .018;
  lastMaskAt = performance.now();
}

function acceptPose(landmarks) {
  lastLandmarks = landmarks;
  const { video } = ui;
  const frame = coverRect(video.videoWidth, video.videoHeight, width, height);
  const next = landmarks ? toCanvasPoints(landmarks, frame) : null;
  if (next && posePoints) {
    for (let i = 0; i < next.length; i++) {
      const previous = posePoints[i];
      const distance = Math.hypot(next[i].x - previous.x, next[i].y - previous.y);
      const blend = Math.min(.93, .63 + distance / 180);
      for (const axis of ["x", "y", "z"]) next[i][axis] = previous[axis] + blend * (next[i][axis] - previous[axis]);
    }
  }
  trackerFailure = false;
  posePoints = next;
}

async function enqueue(worker, resolution, now, currentSequence, onError) {
  const { video } = ui;
  try {
    const bitmap = await createImageBitmap(video, {
      resizeWidth: resolution,
      resizeHeight: Math.round(resolution * video.videoHeight / video.videoWidth),
      resizeQuality: "low",
    });
    if (currentSequence !== sequence) {
      bitmap.close();
      onError();
      return;
    }
    worker.postMessage({ type: "frame", bitmap, now, sequence: currentSequence }, [bitmap]);
  } catch (error) {
    onError();
    console.warn("Could not submit camera frame", error);
  }
}

function cameraFrame(now) {
  const { video } = ui;
  const frame = coverRect(video.videoWidth, video.videoHeight, width, height);
  if (poseWorker && !poseBusy && video.currentTime !== videoTime && now - lastPoseAt > 24) {
    videoTime = video.currentTime;
    lastPoseAt = now;
    poseBusy = true;
    enqueue(poseWorker, 416, now, sequence, () => { poseBusy = false; });
  }
  if (rendering === "mesh" && posePoints && maskReady && !maskBusy && now - lastMaskRequest > 98) {
    lastMaskRequest = now;
    maskBusy = true;
    enqueue(maskWorker, 288, now, sequence, () => { maskBusy = false; });
  }
  const fresh = now - lastMaskAt < 340;
  return {
    source: video, frame, points: posePoints, relight: true,
    skinMask: fresh ? skin?.canvas : null,
    clothingMask: fresh && hasClothing ? clothing?.canvas : null,
    matteFrame: lastMaskAt,
  };
}

function onFrame(now) {
  requestAnimationFrame(onFrame);
  const live = mode === "camera" && ui.video.readyState >= 2 && ui.video.videoWidth > 0;
  if (live) {
    const staleVideoClock = !ui.video.requestVideoFrameCallback || now-lastVideoFrameAt > 160;
    if (staleVideoClock && now-lastClockFallbackAt >= 1000/30-2 && fullFrameNeural && isNeural()) {
      if (neural.submit(ui.video, now, ui.mirror.checked)) lastClockFallbackAt = now;
    }
    const cameraFrameNumber = staleVideoClock
      ? -(ui.video.getVideoPlaybackQuality?.().totalVideoFrames ?? Math.floor(ui.video.currentTime*30))-1
      : presentedFrame;
    if (cameraFrameNumber === drawnFrame) {
      if (fullFrameNeural && isNeural() && neural.needsPaint(now)) {
        neural.draw(ui.video, null, ui.mirror.checked, now);
      }
      return;
    }
    drawnFrame = cameraFrameNumber;
  }
  if (live && fullFrameNeural && isNeural()) {
    // Full-frame capture has its own 15 Hz pose worker.
    neural.draw(ui.video, null, ui.mirror.checked, now);
    ui.stage.dispatchEvent(new CustomEvent("vton-camera-paint", {detail: {frame: drawnFrame}}));
    ui.guide.hidden = neural.hasPatch();
    countFrame(now);
    return;
  }
  const source = live ? cameraFrame(now) : demo((now - demoStarted) / 1000);
  if (live && isNeural()) {
    ui.guide.hidden = !!lastLandmarks;
    neural.track(ui.video, lastLandmarks);
    neural.draw(ui.video, source.frame, ui.mirror.checked, now);
    neural.submit(ui.video, lastLandmarks, now);
    countFrame(now);
    return;
  }
  if (live && rendering === "raw") {
    const ctx = ui.stage.getContext("2d");
    ctx.save();
    if (ui.mirror.checked) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    const { x, y, w, h } = source.frame;
    ctx.drawImage(ui.video, x, y, w, h);
    ctx.restore();
    ui.guide.hidden = true;
    countFrame(now);
    return;
  }
  const state = renderFrame({
    ...source, occlusion: ui.occlusion.checked, mirror: live && ui.mirror.checked,
  });
  const materialText = state.material
    ? (state.fused ? "实拍光影与衣物轮廓已融合" : "实拍光影渲染就绪")
    : "当前使用基础布料渲染";
  if (ui["material-status"].textContent !== materialText) ui["material-status"].textContent = materialText;
  ui.guide.hidden = !live || state.tracked;
  if (live && now - sourceStatusAt > 300) {
    sourceStatusAt = now;
    if (trackerFailure) showStatus("姿态推理中断，请关闭摄像头后重试。");
    else if (!state.tracked) showStatus("正在寻找上半身。");
    else if (!ui.occlusion.checked) showStatus("已跟踪上半身 · 手臂遮挡已关闭。");
    else if (state.arms) showStatus("已跟踪上半身 · 前方手臂已合成。");
    else showStatus("已跟踪上半身 · 抬手横过胸前试试。");
  }
  countFrame(now);
}

function enableTracking() {
  if (poseWorker) return;
  const workerUrl = new URL("./vision-worker.js", import.meta.url);
  poseWorker = new Worker(workerUrl);
  const updateTracker = () => {
    if (poseReady) ui["tracker-status"].textContent = maskReady ? "姿态追踪与手臂分割就绪" : "姿态追踪就绪";
  };
  const poseFailed = message => {
    console.error("Pose worker failed", message);
    if (poseReady) {
      trackerFailure = true;
      posePoints = null;
    } else {
      ui["tracker-status"].textContent = "姿态追踪加载失败";
      showStatus("示范可用。摄像头追踪未就绪，请刷新页面重试。");
    }
  };
  poseWorker.onerror = event => poseFailed(event.message);
  poseWorker.onmessage = ({ data }) => {
    if (data.type === "ready") {
      poseReady = true;
      ui.camera.disabled = false;
      updateTracker();
      showStatus("可打开摄像头，或关闭遮挡开关对照示范。");
      return;
    }
    poseBusy = false;
    if (data.type === "error" && (data.sequence === sequence || data.sequence === undefined)) poseFailed(data.message);
    if (data.type === "pose" && data.sequence === sequence) acceptPose(data.points);
  };
  poseWorker.postMessage({ type: "init", kind: "pose" });
}

function setMaskWorker(enabled) {
  if (!enabled) {
    maskWorker?.terminate();
    maskWorker = null;
    maskReady = maskBusy = false;
    lastMaskAt = -Infinity;
    if (poseReady) ui["tracker-status"].textContent = "姿态追踪就绪";
    return;
  }
  if (maskWorker) return;
  const worker = new Worker(new URL("./vision-worker.js", import.meta.url));
  maskWorker = worker;
  const failed = message => {
    console.warn("Mask worker unavailable", message);
    setMaskWorker(false);
  };
  worker.onerror = event => failed(event.message);
  worker.onmessage = ({ data }) => {
    if (maskWorker !== worker) return;
    if (data.type === "ready") {
      maskReady = true;
      if (poseReady) ui["tracker-status"].textContent = "姿态追踪与手臂分割就绪";
      return;
    }
    maskBusy = false;
    if (data.type === "error" && (data.sequence === sequence || data.sequence === undefined)) failed(data.message);
    if (data.type === "mask" && data.sequence === sequence) copyPersonMask(data);
  };
  worker.postMessage({ type: "init", kind: "mask" });
}

async function boot() {
  const garment = ui["sample-garment"];
  const loadModel = fetch(asset("occlusion-model.json")).then(response => {
    if (!response.ok) throw new Error("没有找到 Colab 导出的遮挡模型");
    return response.json();
  });
  const [model] = await Promise.all([loadModel, garment.decode()]);
  // Keep the photograph's original alpha while aligning it to the sample garment mesh.
  const texture = document.createElement("canvas");
  texture.width = 900;
  texture.height = 820;
  const textureContext = texture.getContext("2d");
  const scaleX = 790 / 1190;
  const scaleY = 705 / 1101;
  textureContext.drawImage(garment, 55 - 62 * scaleX, 68 - 51 * scaleY,
    garment.naturalWidth * scaleX, garment.naturalHeight * scaleY);
  renderFrame = createRenderer(ui.stage, texture, loadClassifier(model));
  ui["model-status"].textContent = "Colab 遮挡模型已加载 · 合成数据训练";
  ui.demo.disabled = false;
  requestAnimationFrame(onFrame);
  if (fullFrameNeural) {
    ui.camera.disabled = false;
    ui["tracker-status"].textContent = "全画幅姿态追踪";
  } else {
    enableTracking();
  }
}

ui.camera.addEventListener("click", toggleCamera);
ui.video.addEventListener("resize", syncVideoLayers);
ui.demo.addEventListener("click", () => {
  stopCamera();
  demoStarted = performance.now();
  showStatus("正在播放示范。可关闭遮挡开关对照。");
});
document.getElementById("render-mode").addEventListener("change", event => {
  rendering = event.target.value;
  if (fullFrameNeural) {
    if (rendering === "mesh") {
      enableTracking();
    } else {
      poseWorker?.terminate();
      poseWorker = null;
      poseReady = poseBusy = false;
      lastLandmarks = posePoints = null;
    }
  }
  setMaskWorker(mode === "camera" && rendering === "mesh");
  syncVideoLayers();
  neural.stop();
  resetNeuralCounter();
  fpsStarted = performance.now();
  frames = 0;
  ui["frame-rate"].textContent = "— FPS";
  if (mode !== "camera") return;
  if (isNeural()) {
    ui.stage.getContext("2d").clearRect(0, 0, width, height);
    neural.start(rendering, selectedGarment);
  } else {
    showStatus(rendering === "raw" ? "正在查看原画面" : "正在使用旧版 2D 网格");
  }
});
ui.occlusion.addEventListener("change", () => {
  if (mode === "demo") showStatus(ui.occlusion.checked ? "示范 · 手臂遮挡已开启。" : "示范 · 手臂遮挡已关闭。");
});
ui.mirror.addEventListener("change", syncVideoLayers);
window.addEventListener("pagehide", stopCamera);
boot().catch(error => {
  console.error(error);
  showStatus(error.message || "试衣原型加载失败。");
  ui["model-status"].textContent = "遮挡模型加载失败";
});
