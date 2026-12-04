import { armSegments, clamp, clothPoint, torsoFor } from "./geometry.js";

const U = [0, .1, .23, .36, .5, .64, .77, .9, 1];
const V = [0, .16, .32, .47, .63, .82, 1];

function buffer(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext("2d");
}

function makeClothMesh(width, height, image) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const gl = canvas.getContext("webgl", { alpha: true, antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
  if (!gl) return null;
  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  }
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, [
    "attribute vec2 point; attribute vec2 uv; varying vec2 tex; varying vec2 screenPoint;",
    "void main(){tex=uv; screenPoint=vec2(point.x+1.,1.-point.y)*.5; gl_Position=vec4(point,0.,1.);}",
  ].join("\n")));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, [
    "precision mediump float;",
    "uniform sampler2D cloth; uniform sampler2D camera; uniform sampler2D clothing;",
    "uniform vec4 frameMap; uniform vec2 pixelSize; uniform vec2 chestPoint;",
    "uniform bool relight; uniform bool useMask;",
    "varying vec2 tex; varying vec2 screenPoint;",
    "float luma(vec2 p){return dot(texture2D(camera,p).rgb,vec3(.2126,.7152,.0722));}",
    "float diffuse(vec2 p,vec2 d){return .25*(luma(p+vec2(d.x,0.))+luma(p-vec2(d.x,0.))+luma(p+vec2(0.,d.y))+luma(p-vec2(0.,d.y)));}",
    "void main(){",
    "  vec4 garment=texture2D(cloth,tex);",
    "  if(garment.a<.006){gl_FragColor=vec4(0.);return;}",
    "  if(relight){",
    "    vec2 p=screenPoint*frameMap.xy+frameMap.zw;",
    "    float originalCloth=useMask?smoothstep(.05,.87,texture2D(clothing,p).a):1.;",
    "    float nearby=diffuse(p,pixelSize*9.);",
    "    float average=diffuse(chestPoint,pixelSize*28.);",
    "    float crease=clamp((luma(p)-nearby)/max(nearby,.17),-.34,.30);",
    "    float shade=clamp((nearby-average)/max(average,.22),-.40,.28);",
    "    float lighting=clamp(1.04+originalCloth*(.56*crease+.31*shade),.69,1.30);",
    "    garment.rgb=garment.rgb*lighting+vec3(.014*max(lighting-1.,0.));",
    "    if(useMask){",
    "      float side=clamp((abs(tex.x-.5)-.15)*3.3,0.,1.);",
    "      float edge=max(side,smoothstep(.68,.90,tex.y));",
    "      garment.a*=mix(mix(.83,.40,edge),1.,originalCloth);",
    "      float neck=(1.-smoothstep(.10,.20,abs(tex.x-.5)))*(1.-smoothstep(.15,.25,tex.y));",
    "      garment.a*=mix(1.,mix(.20,1.,originalCloth),neck);",
    "    }",
    "  }",
    "  gl_FragColor=garment;",
    "}",
  ].join("\n")));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const vertices = new Float32Array(U.length * V.length * 4);
  const index = [];
  for (let row = 0; row < V.length; row++) {
    for (let column = 0; column < U.length; column++) {
      const vertex = row * U.length + column;
      vertices[vertex * 4 + 2] = U[column];
      vertices[vertex * 4 + 3] = V[row];
      if (row + 1 < V.length && column + 1 < U.length) {
        index.push(vertex, vertex + 1, vertex + U.length, vertex + 1, vertex + U.length + 1, vertex + U.length);
      }
    }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(index), gl.STATIC_DRAW);
  for (const [name, offset] of [["point", 0], ["uv", 8]]) {
    const location = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, 2, gl.FLOAT, false, 16, offset);
  }
  function texture(unit, name, source) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, axis, gl.CLAMP_TO_EDGE);
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR);
    gl.uniform1i(gl.getUniformLocation(program, name), unit);
    if (source) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    }
  }
  texture(0, "cloth", image);
  texture(1, "camera");
  texture(2, "clothing");
  const frameMap = gl.getUniformLocation(program, "frameMap");
  const pixelSize = gl.getUniformLocation(program, "pixelSize");
  const chestPoint = gl.getUniformLocation(program, "chestPoint");
  const relightUniform = gl.getUniformLocation(program, "relight");
  const useMask = gl.getUniformLocation(program, "useMask");
  let lastMatte = null;
  let lastMatteFrame = -1;
  gl.clearColor(0, 0, 0, 0);

  return {
    canvas,
    draw(torso, points, { source, frame, relight, clothingMask, matteFrame }) {
      V.forEach((v, row) => U.forEach((u, column) => {
        const { x, y } = clothPoint(torso, points, u, v);
        const offset = (row * U.length + column) * 4;
        vertices[offset] = x * 2 / width - 1;
        vertices[offset + 1] = 1 - y * 2 / height;
      }));
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, vertices);
      gl.uniform1i(relightUniform, Number(Boolean(relight)));
      gl.uniform1i(useMask, Number(Boolean(clothingMask)));
      if (relight) {
        gl.activeTexture(gl.TEXTURE1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        gl.uniform4f(frameMap, width / frame.w, height / frame.h, -frame.x / frame.w, -frame.y / frame.h);
        gl.uniform2f(pixelSize, 1 / frame.w, 1 / frame.h);
        const chest = torso.shoulderCenter;
        const centerX = chest.x + (torso.waist.x - chest.x) * .44;
        const centerY = chest.y + (torso.waist.y - chest.y) * .44;
        gl.uniform2f(chestPoint, (centerX - frame.x) / frame.w, (centerY - frame.y) / frame.h);
        if (clothingMask && (lastMatte !== clothingMask || lastMatteFrame !== matteFrame)) {
          gl.activeTexture(gl.TEXTURE2);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, clothingMask);
          lastMatte = clothingMask;
          lastMatteFrame = matteFrame;
        }
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.drawElements(gl.TRIANGLES, index.length, gl.UNSIGNED_SHORT, 0);
    },
  };
}

function triangle(ctx, image, source, target) {
  const [s0, s1, s2] = source;
  const [t0, t1, t2] = target;
  const x1 = s1.x - s0.x, y1 = s1.y - s0.y;
  const x2 = s2.x - s0.x, y2 = s2.y - s0.y;
  const p1 = t1.x - t0.x, q1 = t1.y - t0.y;
  const p2 = t2.x - t0.x, q2 = t2.y - t0.y;
  const det = x1 * y2 - x2 * y1;
  const a = (p1 * y2 - p2 * y1) / det, b = (q1 * y2 - q2 * y1) / det;
  const c = (p2 * x1 - p1 * x2) / det, d = (q2 * x1 - q1 * x2) / det;
  const center = { x: (t0.x + t1.x + t2.x) / 3, y: (t0.y + t1.y + t2.y) / 3 };
  ctx.save();
  ctx.beginPath();
  for (const corner of target) {
    const dx = corner.x - center.x, dy = corner.y - center.y;
    const scale = 1 + .6 / Math.max(1, Math.hypot(dx, dy));
    ctx.lineTo(center.x + dx * scale, center.y + dy * scale);
  }
  ctx.closePath();
  ctx.clip();
  ctx.setTransform(a, b, c, d, t0.x - a * s0.x - c * s0.y, t0.y - b * s0.x - d * s0.y);
  ctx.drawImage(image, 0, 0);
  ctx.restore();
}

function drawCloth(ctx, image, torso, points) {
  const imageWidth = image.naturalWidth || image.width;
  const imageHeight = image.naturalHeight || image.height;
  const src = V.map(v => U.map(u => ({ x: u * imageWidth, y: v * imageHeight })));
  const dst = V.map(v => U.map(u => clothPoint(torso, points, u, v)));
  for (let row = 0; row < V.length - 1; row++) {
    for (let column = 0; column < U.length - 1; column++) {
      triangle(ctx, image, [src[row][column], src[row][column + 1], src[row + 1][column]],
        [dst[row][column], dst[row][column + 1], dst[row + 1][column]]);
      triangle(ctx, image, [src[row][column + 1], src[row + 1][column + 1], src[row + 1][column]],
        [dst[row][column + 1], dst[row + 1][column + 1], dst[row + 1][column]]);
    }
  }
}

function drawArmMask(ctx, arms) {
  ctx.lineCap = "round";
  ctx.strokeStyle = "#fff";
  for (const { start, end, radius, probability } of arms) {
    ctx.globalAlpha = clamp((probability - .44) / .37, 0, 1);
    ctx.lineWidth = radius * 2;
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

export function createRenderer(canvas, garment, predict) {
  const { width, height } = canvas;
  const ctx = canvas.getContext("2d", { alpha: false });
  let cloth;
  try {
    cloth = makeClothMesh(width, height, garment);
  } catch (error) {
    console.warn("WebGL mesh unavailable, using Canvas mesh", error);
  }
  const material = Boolean(cloth);
  if (!cloth) {
    const surface = buffer(width, height);
    cloth = {
      canvas: surface.canvas,
      draw(torso, points) {
        surface.clearRect(0, 0, width, height);
        drawCloth(surface, garment, torso, points);
      },
    };
  }
  const mask = buffer(width, height);
  const foreground = buffer(width, height);
  let lastMeshPoints = null;

  return ({ source, frame, points, skinMask, clothingMask, relight, matteFrame, occlusion, mirror }) => {
    ctx.save();
    if (mirror) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(source, frame.x, frame.y, frame.w, frame.h);
    const torso = torsoFor(points);
    if (!torso) {
      ctx.restore();
      return { tracked: false, arms: 0, material, fused: false };
    }
    if (points !== lastMeshPoints || relight) {
      cloth.draw(torso, points, { source, frame, relight, clothingMask, matteFrame });
      lastMeshPoints = points;
    }
    ctx.drawImage(cloth.canvas, 0, 0);

    const activeArms = occlusion ? armSegments(points, torso, predict) : [];
    if (activeArms.length) {
      mask.clearRect(0, 0, width, height);
      drawArmMask(mask, activeArms);
      mask.globalCompositeOperation = "destination-in";
      if (skinMask) {
        mask.drawImage(skinMask, frame.x, frame.y, frame.w, frame.h);
      }
      mask.drawImage(cloth.canvas, 0, 0);
      mask.globalCompositeOperation = "source-over";

      foreground.clearRect(0, 0, width, height);
      foreground.drawImage(source, frame.x, frame.y, frame.w, frame.h);
      foreground.globalCompositeOperation = "destination-in";
      foreground.drawImage(mask.canvas, 0, 0);
      foreground.globalCompositeOperation = "source-over";
      ctx.drawImage(foreground.canvas, 0, 0);
    }
    ctx.restore();
    return { tracked: true, arms: activeArms.length, material, fused: Boolean(material && relight && clothingMask) };
  };
}

function capsule(ctx, points, width, style) {
  ctx.beginPath();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = style;
  ctx.lineWidth = width;
  points.forEach((point, index) => index === 0 ? ctx.moveTo(point.x, point.y) : ctx.lineTo(point.x, point.y));
  ctx.stroke();
}

export function createDemo(width, height) {
  const ctx = buffer(width, height);
  const frame = { x: 0, y: 0, w: width, h: height };
  const backdrop = ctx.createLinearGradient(0, 0, width, height);
  backdrop.addColorStop(0, "#182623");
  backdrop.addColorStop(.56, "#2b3a35");
  backdrop.addColorStop(1, "#1b2724");
  const glow = ctx.createRadialGradient(width * .51, height * .38, 23, width * .51, height * .38, width * .62);
  glow.addColorStop(0, "#87a38b50");
  glow.addColorStop(1, "#10191566");

  return seconds => {
    ctx.fillStyle = backdrop;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = "#dcead81a";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([7, 11]);
    ctx.strokeRect(width * .235, 70, width * .53, height - 125);
    ctx.setLineDash([]);
    const move = Math.sin(seconds * .91);
    const raised = (1 - Math.cos(seconds * 1.47)) / 2;
    const cx = width * .5 + 40 * move;
    const shoulders = 213 - Math.abs(move) * 20;
    const points = Array.from({ length: 33 }, () => ({ x: cx, y: 330, z: 0, visibility: 0 }));
    const put = (i, x, y, z = 0) => { points[i] = { x: cx + x, y, z, visibility: 1 }; };
    put(11, -shoulders / 2, 237 + move * 10, move * 19);
    put(12, shoulders / 2, 237 - move * 10, -move * 19);
    put(23, -83, 526, move * 8);
    put(24, 83, 526, -move * 8);
    put(13, -134, 383, 23);
    put(15, -120, 502, 20);
    put(19, -113, 527, 18);
    put(14, 145 - raised * 57, 385 + raised * 2, 9 - raised * 62);
    put(16, 127 - raised * 171, 498 - raised * 192, 13 - raised * 73);
    put(20, 121 - raised * 202, 524 - raised * 221, 15 - raised * 80);

    const skin = ctx.createLinearGradient(cx - 153, 90, cx + 143, 500);
    skin.addColorStop(0, "#9a5e43");
    skin.addColorStop(.53, "#d39871");
    skin.addColorStop(1, "#ae6b4d");
    const shirt = ctx.createLinearGradient(cx - 114, 195, cx + 105, 525);
    shirt.addColorStop(0, "#525e57");
    shirt.addColorStop(1, "#353f3b");

    ctx.fillStyle = "#38423c";
    ctx.beginPath();
    ctx.moveTo(cx - 83, 510);
    ctx.lineTo(cx + 83, 510);
    ctx.lineTo(cx + 101, height);
    ctx.lineTo(cx - 102, height);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = skin;
    ctx.fillRect(cx - 28, 177, 56, 66);
    ctx.beginPath();
    ctx.ellipse(cx + move * 6, 132, 55, 68, move * .08, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#2a2622";
    ctx.beginPath();
    ctx.ellipse(cx - 4, 100, 56, 37, -.10, Math.PI, Math.PI * 2 + .15);
    ctx.quadraticCurveTo(cx + 11, 99, cx - 39, 113);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = shirt;
    ctx.beginPath();
    ctx.ellipse(cx, 333, 119, 121, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillRect(cx - 94, 319, 188, 218);
    capsule(ctx, [points[11], points[13], points[15]], 38, skin);
    capsule(ctx, [points[15], points[19]], 31, skin);
    capsule(ctx, [points[12], points[14], points[16]], 39, skin);
    capsule(ctx, [points[16], points[20]], 29, skin);
    return { source: ctx.canvas, frame, points, skinMask: null };
  };
}
