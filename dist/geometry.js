export const FEATURES = ["midNear", "endNear", "overlap", "visibility", "yaw", "forearm"];

export const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const lerp = (a, b, t) => a + (b - a) * t;
const dot = (a, b) => a.x * b.x + a.y * b.y;
const delta = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
const length = ({ x, y }) => Math.hypot(x, y);

export function blendPoint(a, b, t) {
  return {
    x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t),
    z: lerp(a.z, b.z, t), visibility: Math.min(a.visibility, b.visibility),
  };
}

export function loadClassifier(model) {
  const finite = values => Array.isArray(values) && values.every(Number.isFinite);
  const hiddenSize = model.b1?.length;
  const valid = model.schema === 1 &&
    model.features?.join(",") === FEATURES.join(",") &&
    hiddenSize > 0 && finite(model.b1) && finite(model.w2) && model.w2.length === hiddenSize &&
    Array.isArray(model.w1) && model.w1.length === hiddenSize &&
    model.w1.every(row => finite(row) && row.length === FEATURES.length) &&
    Number.isFinite(model.b2);
  if (!valid) throw new Error("遮挡模型格式与相机特征不一致");

  return features => {
    let logit = model.b2;
    for (let i = 0; i < hiddenSize; i++) {
      const activation = model.w1[i].reduce((sum, weight, j) => sum + weight * features[j], model.b1[i]);
      logit += model.w2[i] * Math.tanh(activation);
    }
    return 1 / (1 + Math.exp(-logit));
  };
}

function addBasis(origin, side, down, along, vertical) {
  return { x: origin.x + side.x * along + down.x * vertical, y: origin.y + side.y * along + down.y * vertical };
}

export function torsoFor(points) {
  if (!points || points[11].visibility < .54 || points[12].visibility < .54) return null;
  const isElevenLeft = points[11].x < points[12].x;
  const shoulders = isElevenLeft ? [points[11], points[12]] : [points[12], points[11]];
  let hips = isElevenLeft ? [points[23], points[24]] : [points[24], points[23]];
  const direction = delta(shoulders[1], shoulders[0]);
  const span = length(direction);
  if (span < 30) return null;
  const side = { x: direction.x / span, y: direction.y / span };
  const down = { x: -side.y, y: side.x };
  const shoulderCenter = blendPoint(...shoulders, .5);
  const hipCenter = blendPoint(...hips, .5);
  const measuredHeight = dot(delta(hipCenter, shoulderCenter), down);
  if (hips.some(hip => hip.visibility < .52) || measuredHeight < span * .54 || measuredHeight > span * 1.8) {
    hips = shoulders.map(shoulder => ({
      ...shoulder,
      ...addBasis(shoulderCenter, side, down, dot(delta(shoulder, shoulderCenter), side) * .78, span * 1.13),
    }));
  }
  const waist = blendPoint(...hips, .5);
  const height = dot(delta(waist, shoulderCenter), down);
  const yaw = clamp(Math.abs(shoulders[1].z - shoulders[0].z) / span, 0, .8);
  const hipSpan = clamp(Math.abs(dot(delta(hips[1], hips[0]), side)), span * .64, span * 1.14);
  return { shoulders, hips, side, down, shoulderCenter, waist, height, span, yaw, hipSpan, isElevenLeft };
}

function torsoCoordinates(torso, point) {
  const y = dot(delta(point, torso.shoulderCenter), torso.down) / torso.height;
  const center = blendPoint(torso.shoulderCenter, torso.waist, y);
  const x = dot(delta(point, center), torso.side) / torso.span;
  const side = clamp(x + .5, 0, 1);
  const shoulder = blendPoint(...torso.shoulders, side);
  const hip = blendPoint(...torso.hips, side);
  const torsoZ = lerp(shoulder.z, hip.z, clamp(y, 0, 1));
  return { x, y, near: clamp((torsoZ - point.z) / torso.span, -1.4, 1.4) };
}

export function armFeatures(torso, start, end, isForearm) {
  const samples = [.1, .3, .5, .7, .9].map(t => torsoCoordinates(torso, blendPoint(start, end, t)));
  const overlap = samples.filter(p => p.y > -.13 && p.y < 1.05 && Math.abs(p.x) < .57).length / samples.length;
  return [
    samples[2].near,
    torsoCoordinates(torso, end).near,
    overlap,
    Math.min(start.visibility, end.visibility),
    torso.yaw,
    Number(isForearm),
  ];
}

export function armSegments(points, torso, predict) {
  const candidates = [];
  for (const [shoulder, elbow, wrist, index] of [[11, 13, 15, 19], [12, 14, 16, 20]]) {
    const hand = points[index].visibility > .55 ? points[index] : points[wrist];
    for (const [start, end, forearm] of [[points[shoulder], points[elbow], false], [points[elbow], hand, true]]) {
      const features = armFeatures(torso, start, end, forearm);
      if (features[2] === 0 || features[3] < .37 || length(delta(start, end)) > torso.span * 1.45) continue;
      const probability = predict(features);
      if (probability < .46) continue;
      candidates.push({ start, end, probability, radius: torso.span * (forearm ? .092 : .104) });
    }
  }
  return candidates;
}

export function clothPoint(torso, points, u, v) {
  const t = (v - .165) / .69;
  const center = blendPoint(torso.shoulderCenter, torso.waist, t);
  const width = lerp(torso.span, torso.hipSpan * 1.04, clamp(t, 0, 1));
  const fix = addBasis(center, torso.side, torso.down, (u - .5) * width / .444, 0);
  const sideIndex = u < .5 ? 0 : 1;
  const elbowIndex = (sideIndex === 0) === torso.isElevenLeft ? 13 : 14;
  const elbow = points[elbowIndex];
  const influence = clamp((Math.abs(u - .5) - .22) / .25, 0, 1) *
    clamp(1 - Math.abs(v - .385) / .23, 0, 1) * elbow.visibility;
  const shoulder = torso.shoulders[sideIndex];
  const outward = sideIndex === 0 ? -.29 : .29;
  const natural = addBasis(shoulder, torso.side, torso.down, torso.span * outward, torso.span * .43);
  const limit = torso.span * .24;
  fix.x += clamp((elbow.x - natural.x) * .48, -limit, limit) * influence;
  fix.y += clamp((elbow.y - natural.y) * .48, -limit, limit) * influence;
  return fix;
}

export function coverRect(sourceWidth, sourceHeight, width, height) {
  const scale = Math.max(width / sourceWidth, height / sourceHeight);
  const w = sourceWidth * scale;
  const h = sourceHeight * scale;
  return { x: (width - w) / 2, y: (height - h) / 2, w, h };
}

export function toCanvasPoints(landmarks, frame) {
  return landmarks.map(point => ({
    x: frame.x + frame.w * point.x,
    y: frame.y + frame.h * point.y,
    z: frame.w * point.z,
    visibility: point.visibility ?? 1,
  }));
}
