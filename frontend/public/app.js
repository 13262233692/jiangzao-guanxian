(function () {
  "use strict";

  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  if (!gl) {
    alert("WebGL2 不可用");
    return;
  }

  const MAX_POINTS = 600000;
  const MAX_BBOXES = 16;

  let ws = null;
  let totalEvents = 0;
  let frameCount = 0;
  let lastFpsTime = performance.now();
  let currentFps = 0;
  let timeWindowUs = 50000;
  let speed = 1.0;

  let camera = {
    rotX: 0.4,
    rotY: 0.6,
    zoom: 1.0,
    panX: 0,
    panY: 0,
  };
  let isDragging = false;
  let dragStartDist = 0;
  let lastMouse = { x: 0, y: 0 };

  let sensorW = 346;
  let sensorH = 260;

  let pointBufferT = new Float32Array(MAX_POINTS);
  let pointBufferX = new Float32Array(MAX_POINTS);
  let pointBufferY = new Float32Array(MAX_POINTS);
  let pointBufferPol = new Float32Array(MAX_POINTS);
  let pointCount = 0;
  let latestT = 0;

  let bboxes = [];
  let bboxVerts = new Float32Array(MAX_BBOXES * 24 * 3);
  let bboxColors = new Float32Array(MAX_BBOXES * 24 * 3);
  let bboxCount = 0;

  const vsSource = `#version 300 es
    precision highp float;

    uniform mat4 uProjection;
    uniform mat4 uView;
    uniform float uTimeWindow;
    uniform float uLatestT;
    uniform float uSensorW;
    uniform float uSensorH;

    in float aT;
    in float aX;
    in float aY;
    in float aPol;

    out vec4 vColor;
    out float vAge;

    void main() {
      float normX = (aX / uSensorW - 0.5) * 2.0;
      float normY = (aY / uSensorH - 0.5) * 2.0;
      float normT = (aT - uLatestT + uTimeWindow) / uTimeWindow;

      vec3 pos = vec3(normX, normY, normT * 2.0 - 1.0);

      gl_Position = uProjection * uView * vec4(pos, 1.0);

      float age = clamp(1.0 - normT, 0.0, 1.0);
      vAge = age;

      if (aPol > 0.5) {
        vColor = vec4(0.3, 0.9, 1.0, age * 0.9);
      } else {
        vColor = vec4(1.0, 0.35, 0.2, age * 0.9);
      }

      gl_PointSize = max(1.0, age * 3.5);
    }
  `;

  const fsSource = `#version 300 es
    precision highp float;

    in vec4 vColor;
    in float vAge;

    out vec4 fragColor;

    void main() {
      vec2 coord = gl_PointCoord - vec2(0.5);
      float dist = length(coord);
      if (dist > 0.5) discard;

      float alpha = vColor.a * smoothstep(0.5, 0.15, dist);
      fragColor = vec4(vColor.rgb, alpha);
    }
  `;

  const gridVsSource = `#version 300 es
    precision highp float;

    uniform mat4 uProjection;
    uniform mat4 uView;

    in vec3 aPos;

    void main() {
      gl_Position = uProjection * uView * vec4(aPos, 1.0);
    }
  `;

  const gridFsSource = `#version 300 es
    precision highp float;

    uniform vec4 uGridColor;

    out vec4 fragColor;

    void main() {
      fragColor = uGridColor;
    }
  `;

  const bboxVsSource = `#version 300 es
    precision highp float;

    uniform mat4 uProjection;
    uniform mat4 uView;

    in vec3 aPos;
    in vec3 aColor;

    out vec3 vColor;

    void main() {
      gl_Position = uProjection * uView * vec4(aPos, 1.0);
      vColor = aColor;
    }
  `;

  const bboxFsSource = `#version 300 es
    precision highp float;

    in vec3 vColor;

    out vec4 fragColor;

    void main() {
      fragColor = vec4(vColor, 1.0);
    }
  `;

  function compileShader(src, type) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(s));
      gl.deleteShader(s);
      return null;
    }
    return s;
  }

  function createProgram(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(vs, gl.VERTEX_SHADER));
    gl.attachShader(p, compileShader(fs, gl.FRAGMENT_SHADER));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      console.error(gl.getProgramInfoLog(p));
      return null;
    }
    return p;
  }

  const pointProgram = createProgram(vsSource, fsSource);
  const gridProgram = createProgram(gridVsSource, gridFsSource);
  const bboxProgram = createProgram(bboxVsSource, bboxFsSource);

  const pointLocs = {
    aT: gl.getAttribLocation(pointProgram, "aT"),
    aX: gl.getAttribLocation(pointProgram, "aX"),
    aY: gl.getAttribLocation(pointProgram, "aY"),
    aPol: gl.getAttribLocation(pointProgram, "aPol"),
    uProjection: gl.getUniformLocation(pointProgram, "uProjection"),
    uView: gl.getUniformLocation(pointProgram, "uView"),
    uTimeWindow: gl.getUniformLocation(pointProgram, "uTimeWindow"),
    uLatestT: gl.getUniformLocation(pointProgram, "uLatestT"),
    uSensorW: gl.getUniformLocation(pointProgram, "uSensorW"),
    uSensorH: gl.getUniformLocation(pointProgram, "uSensorH"),
  };

  const gridLocs = {
    aPos: gl.getAttribLocation(gridProgram, "aPos"),
    uProjection: gl.getUniformLocation(gridProgram, "uProjection"),
    uView: gl.getUniformLocation(gridProgram, "uView"),
    uGridColor: gl.getUniformLocation(gridProgram, "uGridColor"),
  };

  const bboxLocs = {
    aPos: gl.getAttribLocation(bboxProgram, "aPos"),
    aColor: gl.getAttribLocation(bboxProgram, "aColor"),
    uProjection: gl.getUniformLocation(bboxProgram, "uProjection"),
    uView: gl.getUniformLocation(bboxProgram, "uView"),
  };

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const bufT = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bufT);
  gl.bufferData(gl.ARRAY_BUFFER, pointBufferT, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(pointLocs.aT);
  gl.vertexAttribPointer(pointLocs.aT, 1, gl.FLOAT, false, 0, 0);

  const bufX = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bufX);
  gl.bufferData(gl.ARRAY_BUFFER, pointBufferX, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(pointLocs.aX);
  gl.vertexAttribPointer(pointLocs.aX, 1, gl.FLOAT, false, 0, 0);

  const bufY = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bufY);
  gl.bufferData(gl.ARRAY_BUFFER, pointBufferY, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(pointLocs.aY);
  gl.vertexAttribPointer(pointLocs.aY, 1, gl.FLOAT, false, 0, 0);

  const bufPol = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bufPol);
  gl.bufferData(gl.ARRAY_BUFFER, pointBufferPol, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(pointLocs.aPol);
  gl.vertexAttribPointer(pointLocs.aPol, 1, gl.FLOAT, false, 0, 0);

  gl.bindVertexArray(null);

  const gridVerts = [];
  const gridN = 10;
  for (let i = 0; i <= gridN; i++) {
    const v = (i / gridN) * 2.0 - 1.0;
    gridVerts.push(v, -1, -1, v, 1, -1);
    gridVerts.push(-1, v, -1, 1, v, -1);
  }
  for (let i = 0; i <= gridN; i++) {
    const v = (i / gridN) * 2.0 - 1.0;
    gridVerts.push(-1, -1, v, 1, -1, v);
    gridVerts.push(-1, v, v, -1, -1, v);
  }

  const gridVao = gl.createVertexArray();
  gl.bindVertexArray(gridVao);
  const gridBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(gridLocs.aPos);
  gl.vertexAttribPointer(gridLocs.aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const gridVertCount = gridVerts.length / 3;

  const bboxVao = gl.createVertexArray();
  gl.bindVertexArray(bboxVao);
  const bboxPosBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bboxPosBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bboxVerts, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(bboxLocs.aPos);
  gl.vertexAttribPointer(bboxLocs.aPos, 3, gl.FLOAT, false, 0, 0);

  const bboxColBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bboxColBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bboxColors, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(bboxLocs.aColor);
  gl.vertexAttribPointer(bboxLocs.aColor, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  function bboxCubeLines(x1, y1, z1, x2, y2, z2) {
    return [
      x1, y1, z1, x2, y1, z1,
      x2, y1, z1, x2, y2, z1,
      x2, y2, z1, x1, y2, z1,
      x1, y2, z1, x1, y1, z1,
      x1, y1, z2, x2, y1, z2,
      x2, y1, z2, x2, y2, z2,
      x2, y2, z2, x1, y2, z2,
      x1, y2, z2, x1, y1, z2,
      x1, y1, z1, x1, y1, z2,
      x2, y1, z1, x2, y1, z2,
      x2, y2, z1, x2, y2, z2,
      x1, y2, z1, x1, y2, z2,
    ];
  }

  function updateBBoxVertices() {
    bboxCount = 0;
    for (let i = 0; i < bboxes.length && i < MAX_BBOXES; i++) {
      const b = bboxes[i];
      const x1 = (b.x1 / sensorW - 0.5) * 2.0;
      const x2 = (b.x2 / sensorW - 0.5) * 2.0;
      const y1 = (b.y1 / sensorH - 0.5) * 2.0;
      const y2 = (b.y2 / sensorH - 0.5) * 2.0;

      let z1, z2;
      if (latestT > 0) {
        z1 = ((b.t_start - latestT + timeWindowUs) / timeWindowUs) * 2.0 - 1.0;
        z2 = ((b.t_end - latestT + timeWindowUs) / timeWindowUs) * 2.0 - 1.0;
        z1 = Math.max(-1.0, Math.min(1.0, z1));
        z2 = Math.max(-1.0, Math.min(1.0, z2));
      } else {
        z1 = -1.0;
        z2 = 1.0;
      }

      const hue = (i * 0.38) % 1.0;
      const col = hslToRgb(hue, 0.8, 0.5);

      const verts = bboxCubeLines(x1, y1, z1, x2, y2, z2);
      for (let j = 0; j < 24; j++) {
        bboxVerts[(i * 24 + j) * 3] = verts[j * 3];
        bboxVerts[(i * 24 + j) * 3 + 1] = verts[j * 3 + 1];
        bboxVerts[(i * 24 + j) * 3 + 2] = verts[j * 3 + 2];
        bboxColors[(i * 24 + j) * 3] = col[0];
        bboxColors[(i * 24 + j) * 3 + 1] = col[1];
        bboxColors[(i * 24 + j) * 3 + 2] = col[2];
      }
      bboxCount++;
    }
  }

  function hslToRgb(h, s, l) {
    let r, g, b;
    if (s === 0) {
      r = g = b = l;
    } else {
      const hue2rgb = (p, q, t) => {
        if (t < 0) t += 1;
        if (t > 1) t -= 1;
        if (t < 1/6) return p + (q - p) * 6 * t;
        if (t < 1/2) return q;
        if (t < 2/3) return p + (q - p) * (2/3 - t) * 6;
        return p;
      };
      const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
      const p = 2 * l - q;
      r = hue2rgb(p, q, h + 1/3);
      g = hue2rgb(p, q, h);
      b = hue2rgb(p, q, h - 1/3);
    }
    return [r, g, b];
  }

  function perspective(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function lookAt(eye, center, up) {
    const zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let len = Math.sqrt(zx * zx + zy * zy + zz * zz);
    const z0 = zx / len, z1 = zy / len, z2 = zz / len;

    const xx = up[1] * z2 - up[2] * z1;
    const xy = up[2] * z0 - up[0] * z2;
    const xz = up[0] * z1 - up[1] * z0;
    len = Math.sqrt(xx * xx + xy * xy + xz * xz);
    const x0 = xx / len, x1 = xy / len, x2 = xz / len;

    const y0 = z1 * x2 - z2 * x1;
    const y1 = z2 * x0 - z0 * x2;
    const y2 = z0 * x1 - z1 * x0;

    return new Float32Array([
      x0, y0, z0, 0,
      x1, y1, z1, 0,
      x2, y2, z2, 0,
      -(x0 * eye[0] + x1 * eye[1] + x2 * eye[2]),
      -(y0 * eye[0] + y1 * eye[1] + y2 * eye[2]),
      -(z0 * eye[0] + z1 * eye[1] + z2 * eye[2]),
      1,
    ]);
  }

  function buildViewMatrix() {
    const dist = 4.0 / camera.zoom;
    const cosX = Math.cos(camera.rotX), sinX = Math.sin(camera.rotX);
    const cosY = Math.cos(camera.rotY), sinY = Math.sin(camera.rotY);

    const eye = [
      dist * sinY * cosX + camera.panX,
      -dist * sinX + camera.panY,
      dist * cosY * cosX,
    ];
    const center = [camera.panX, camera.panY, 0];
    return lookAt(eye, center, [0, 1, 0]);
  }

  function unproject(screenX, screenY) {
    const x = (screenX / window.innerWidth) * 2 - 1;
    const y = -(screenY / window.innerHeight) * 2 + 1;

    const view = buildViewMatrix();
    const aspect = canvas.width / canvas.height;
    const proj = perspective(Math.PI / 4, aspect, 0.1, 100);

    const invView = new Float32Array(16);
    const invProj = new Float32Array(16);
    mat4Invert(invView, view);
    mat4Invert(invProj, proj);

    const clip = [x, y, -1, 1];
    const eye = mat4MulVec(invProj, clip);
    eye[2] = -1;
    eye[3] = 0;

    const world = mat4MulVec(invView, eye);
    const len = Math.sqrt(world[0]**2 + world[1]**2 + world[2]**2);

    const dist = 4.0 / camera.zoom;
    const origin = [
      camera.panX,
      camera.panY,
      0,
    ];

    const dir = [world[0] / len, world[1] / len, world[2] / len];

    const t = -origin[2] / dir[2];
    const hitX = origin[0] + dir[0] * t;
    const hitY = origin[1] + dir[1] * t;

    const pixelX = (hitX / 2 + 0.5) * sensorW;
    const pixelY = (hitY / 2 + 0.5) * sensorH;

    return { x: pixelX, y: pixelY };
  }

  function mat4Invert(out, a) {
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
    const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
    const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

    const b00 = a00 * a11 - a01 * a10;
    const b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11;
    const b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30;
    const b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31;
    const b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return null;
    det = 1.0 / det;

    out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return out;
  }

  function mat4MulVec(m, v) {
    const out = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      out[i] = m[i] * v[0] + m[i + 4] * v[1] + m[i + 8] * v[2] + m[i + 12] * v[3];
    }
    return out;
  }

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = window.innerWidth * dpr;
    canvas.height = window.innerHeight * dpr;
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  window.addEventListener("resize", resize);
  resize();

  canvas.addEventListener("mousedown", (e) => {
    isDragging = true;
    dragStartDist = Math.abs(e.clientX - lastMouse.x) + Math.abs(e.clientY - lastMouse.y);
    lastMouse.x = e.clientX;
    lastMouse.y = e.clientY;
  });
  canvas.addEventListener("mousemove", (e) => {
    const dx = e.clientX - lastMouse.x;
    const dy = e.clientY - lastMouse.y;
    if (!isDragging) {
      lastMouse.x = e.clientX;
      lastMouse.y = e.clientY;
      return;
    }
    if (e.buttons & 1) {
      camera.rotY += dx * 0.005;
      camera.rotX += dy * 0.005;
      camera.rotX = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, camera.rotX));
    }
    if (e.buttons & 2 || e.buttons & 4) {
      camera.panX += dx * 0.005;
      camera.panY -= dy * 0.005;
    }
    lastMouse.x = e.clientX;
    lastMouse.y = e.clientY;
  });
  canvas.addEventListener("mouseup", (e) => {
    if (isDragging) {
      const dist = Math.abs(e.clientX - lastMouse.x) + Math.abs(e.clientY - lastMouse.y);
      if (dist < 3) {
        const hit = unproject(e.clientX, e.clientY);
        if (hit.x >= 0 && hit.x <= sensorW && hit.y >= 0 && hit.y <= sensorH) {
          sendControl({ type: "add_track", x: hit.x, y: hit.y });
        }
      }
    }
    isDragging = false;
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.zoom *= e.deltaY > 0 ? 0.9 : 1.1;
    camera.zoom = Math.max(0.1, Math.min(20, camera.zoom));
  }, { passive: false });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  function pushEvents(tArr, xArr, yArr, polArr) {
    const n = tArr.length;
    if (n === 0) return;

    const newLatest = tArr[n - 1];
    const windowStart = newLatest - timeWindowUs;

    if (newLatest > latestT) {
      let keepStart = 0;
      for (let i = 0; i < pointCount; i++) {
        if (pointBufferT[i] >= windowStart) {
          keepStart = i;
          break;
        }
        if (i === pointCount - 1) {
          keepStart = pointCount;
        }
      }
      if (keepStart > 0) {
        const kept = pointCount - keepStart;
        pointBufferT.copyWithin(0, keepStart, pointCount);
        pointBufferX.copyWithin(0, keepStart, pointCount);
        pointBufferY.copyWithin(0, keepStart, pointCount);
        pointBufferPol.copyWithin(0, keepStart, pointCount);
        pointCount = kept;
      }
    }

    const space = MAX_POINTS - pointCount;
    const toAdd = Math.min(n, space);
    const srcStart = n - toAdd;

    pointBufferT.set(tArr.subarray(srcStart), pointCount);
    pointBufferX.set(xArr.subarray(srcStart), pointCount);
    pointBufferY.set(yArr.subarray(srcStart), pointCount);
    pointBufferPol.set(polArr.subarray(srcStart), pointCount);
    pointCount += toAdd;

    latestT = newLatest;
    totalEvents += n;
  }

  function parseBinary(data) {
    const view = new DataView(data);
    const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
    if (magic !== "\x00EVT") return null;

    const count = view.getUint32(4, true);
    const floatT = new Float32Array(count);
    const floatX = new Float32Array(count);
    const floatY = new Float32Array(count);
    const floatPol = new Float32Array(count);

    const tOffset = 8;
    const xOffset = tOffset + count * 8;
    const yOffset = xOffset + count * 2;
    const polOffset = yOffset + count * 2;

    const tRaw = new BigInt64Array(data, tOffset, count);
    const xRaw = new Int16Array(data, xOffset, count);
    const yRaw = new Int16Array(data, yOffset, count);
    const polRaw = new Int8Array(data, polOffset, count);

    for (let i = 0; i < count; i++) {
      floatT[i] = Number(tRaw[i]);
      floatX[i] = xRaw[i];
      floatY[i] = yRaw[i];
      floatPol[i] = polRaw[i];
    }

    return { t: floatT, x: floatX, y: floatY, pol: floatPol };
  }

  function connectWS() {
    const url = document.getElementById("wsUrl").value;
    if (ws) ws.close();

    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      updateStatus("已连接");
      document.getElementById("btnConnect").textContent = "断开";
    };
    ws.onclose = () => {
      updateStatus("未连接");
      document.getElementById("btnConnect").textContent = "连接";
      ws = null;
    };
    ws.onerror = () => {
      updateStatus("连接失败");
    };
    ws.onmessage = (e) => {
      if (typeof e.data === "string") {
        const msg = JSON.parse(e.data);
        if (msg.type === "status") {
          updateStatus(msg.playing ? "播放中" : "已暂停");
          document.getElementById("btnClearTracks").disabled = !msg.playing;
        } else if (msg.type === "bboxes") {
          bboxes = msg.bboxes || [];
          updateBBoxVertices();
          document.getElementById("statTracks").textContent = "追踪: " + bboxes.length;
        }
      } else {
        const parsed = parseBinary(e.data);
        if (parsed) {
          pushEvents(parsed.t, parsed.x, parsed.y, parsed.pol);
        }
      }
    };
  }

  function sendControl(msg) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(msg));
    }
  }

  function updateStatus(text) {
    document.getElementById("statStatus").textContent = "状态: " + text;
  }

  function render() {
    gl.clearColor(0.02, 0.02, 0.05, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.disable(gl.DEPTH_TEST);

    const aspect = canvas.width / canvas.height;
    const proj = perspective(Math.PI / 4, aspect, 0.1, 100);
    const view = buildViewMatrix();

    gl.useProgram(gridProgram);
    gl.uniformMatrix4fv(gridLocs.uProjection, false, proj);
    gl.uniformMatrix4fv(gridLocs.uView, false, view);
    gl.uniform4f(gridLocs.uGridColor, 0.15, 0.18, 0.25, 0.4);
    gl.bindVertexArray(gridVao);
    gl.drawArrays(gl.LINES, 0, gridVertCount);

    if (pointCount > 0) {
      gl.useProgram(pointProgram);
      gl.uniformMatrix4fv(pointLocs.uProjection, false, proj);
      gl.uniformMatrix4fv(pointLocs.uView, false, view);
      gl.uniform1f(pointLocs.uTimeWindow, timeWindowUs);
      gl.uniform1f(pointLocs.uLatestT, latestT);
      gl.uniform1f(pointLocs.uSensorW, sensorW);
      gl.uniform1f(pointLocs.uSensorH, sensorH);

      gl.bindBuffer(gl.ARRAY_BUFFER, bufT);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointBufferT.subarray(0, pointCount));
      gl.bindBuffer(gl.ARRAY_BUFFER, bufX);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointBufferX.subarray(0, pointCount));
      gl.bindBuffer(gl.ARRAY_BUFFER, bufY);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointBufferY.subarray(0, pointCount));
      gl.bindBuffer(gl.ARRAY_BUFFER, bufPol);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pointBufferPol.subarray(0, pointCount));

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.POINTS, 0, pointCount);
    }

    if (bboxCount > 0) {
      updateBBoxVertices();
      gl.useProgram(bboxProgram);
      gl.uniformMatrix4fv(bboxLocs.uProjection, false, proj);
      gl.uniformMatrix4fv(bboxLocs.uView, false, view);

      gl.bindBuffer(gl.ARRAY_BUFFER, bboxPosBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, bboxVerts.subarray(0, bboxCount * 24 * 3));
      gl.bindBuffer(gl.ARRAY_BUFFER, bboxColBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, bboxColors.subarray(0, bboxCount * 24 * 3));

      gl.bindVertexArray(bboxVao);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.lineWidth(2);
      gl.drawArrays(gl.LINES, 0, bboxCount * 24);
    }

    gl.bindVertexArray(null);

    frameCount++;
    const now = performance.now();
    if (now - lastFpsTime >= 1000) {
      currentFps = frameCount;
      frameCount = 0;
      lastFpsTime = now;
    }
    document.getElementById("statEvents").textContent = "事件: " + totalEvents.toLocaleString();
    document.getElementById("statFps").textContent = "FPS: " + currentFps;

    requestAnimationFrame(render);
  }

  document.getElementById("btnConnect").addEventListener("click", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.close();
    } else {
      connectWS();
    }
  });

  document.getElementById("btnLoad").addEventListener("click", () => {
    const file = document.getElementById("filePath").value.trim();
    if (!file) return;
    pointCount = 0;
    totalEvents = 0;
    latestT = 0;
    bboxes = [];
    bboxCount = 0;
    sendControl({ type: "load", file, speed });
    document.getElementById("btnPause").disabled = false;
    document.getElementById("btnResume").disabled = false;
    document.getElementById("btnStop").disabled = false;
  });

  document.getElementById("btnPause").addEventListener("click", () => {
    sendControl({ type: "pause" });
  });

  document.getElementById("btnResume").addEventListener("click", () => {
    sendControl({ type: "resume", speed });
  });

  document.getElementById("btnStop").addEventListener("click", () => {
    sendControl({ type: "stop" });
    pointCount = 0;
    totalEvents = 0;
    latestT = 0;
    bboxes = [];
    bboxCount = 0;
    document.getElementById("btnPause").disabled = true;
    document.getElementById("btnResume").disabled = true;
    document.getElementById("btnStop").disabled = true;
    document.getElementById("btnClearTracks").disabled = true;
  });

  document.getElementById("btnClearTracks").addEventListener("click", () => {
    sendControl({ type: "clear_tracks" });
  });

  document.getElementById("speed").addEventListener("input", (e) => {
    speed = parseFloat(e.target.value);
    document.getElementById("speedVal").textContent = speed.toFixed(1) + "x";
  });

  document.getElementById("timeWindow").addEventListener("input", (e) => {
    timeWindowUs = parseInt(e.target.value);
    const ms = (timeWindowUs / 1000).toFixed(0);
    document.getElementById("twVal").textContent = ms + "ms";
  });

  requestAnimationFrame(render);
})();
