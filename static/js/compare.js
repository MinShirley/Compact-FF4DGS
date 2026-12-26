// Two point clouds side by side: one camera, one clock, one display rule. Plain WebGL.
// <model>_<k>.pts: gzip of byte planes, delta-coded along the points: x, y, z (low and high byte), r, g, b, size weight.
(function () {
  'use strict';
  // point files come from Hugging Face; the copies next to this page are the fallback
  var DATA = ['https://huggingface.co/MinShirley/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting/resolve/494244a609bc41b085bab70a2392c46a1ec9e8cd/project_page/', 'static/data/'], BG = [13 / 255, 16 / 255, 23 / 255], MAX_ANG = 25 * Math.PI / 180;
  var root = document.getElementById('viewer'), q = function (s) { return root.querySelector(s); };
  var canvas = q('canvas'), overlay = q('.v4d-overlay'), msg = q('.v4d-msg'), bar = q('.v4d-progress i'), hint = q('.v4d-hint');
  var slider = q('.v4d-time input'), timeOut = q('.v4d-time output'), playBtn = q('[data-act="play"]'), speedSel = q('[data-opt="speed"]'), sizeIn = q('[data-opt="size"]');
  var NAMES = ['ours', 'nopo4d'];
  function show(t, p) { overlay.hidden = false; msg.textContent = t; bar.style.width = ((p || 0) * 100).toFixed(1) + '%'; }
  var gl = canvas.getContext('webgl', { antialias: true, alpha: false });
  if (!gl) { show('WebGL is not available in this browser.'); return; }

  // ---------- math ----------
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function rotate(v, axis, ang) { // Rodrigues
    var k = norm(axis), c = Math.cos(ang), s = Math.sin(ang);
    return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c)));
  }
  function lookAt(eye, target, up) {
    var z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  }
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }


  var VS = 'attribute vec3 aPos; attribute vec4 aCol; uniform mat4 uView, uProj; uniform vec3 uMin, uSpan; uniform float uPx; varying vec3 vCol;' +
    'void main(){ vec4 p = uView * vec4(uMin + aPos * uSpan, 1.0); gl_Position = uProj * p; float s = uPx * aCol.a / max(-p.z, 1e-3);' +
    ' if (s < 0.7) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = clamp(s, 1.0, 40.0); vCol = aCol.rgb; }';
  var FS = 'precision mediump float; varying vec3 vCol; void main(){ vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25) discard; gl_FragColor = vec4(vCol, 1.0); }';
  var prog = gl.createProgram();
  [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]].forEach(function (x) {
    var s = gl.createShader(x[0]); gl.shaderSource(s, x[1]); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(prog, s);
  });
  gl.linkProgram(prog); gl.useProgram(prog); gl.enable(gl.DEPTH_TEST); gl.enable(gl.SCISSOR_TEST);
  var U = {}; ['uView', 'uProj', 'uMin', 'uSpan', 'uPx'].forEach(function (k) { U[k] = gl.getUniformLocation(prog, k); });
  var aPos = gl.getAttribLocation(prog, 'aPos'), aCol = gl.getAttribLocation(prog, 'aCol');
  gl.enableVertexAttribArray(aPos); gl.enableVertexAttribArray(aCol);

  var J = null, frames = null, frame = 0, playing = true, clock = 0, last = 0, dirty = true, onScreen = true;
  var clouds = [[], []];                         // per model, per frame: {buf, n, colOffset, first}
  var START = Math.exp(0.35);   // start three wheel notches out from the starting camera
  var home = null, yaw = 0, pitch = 0, dolly = START, shift = [0, 0, 0], fovy = 1, baseSize = 1;

  function eyeTarget() {
    var off = sub(home.eye, home.target), right = norm(cross(home.up, mul(off, -1))), t = add(home.target, shift);
    return { eye: add(t, mul(rotate(rotate(off, right, pitch), home.up, yaw), dolly)), target: t };
  }
  function draw() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2), W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    var c = eyeTarget(), view = lookAt(c.eye, c.target, home.up), dist = Math.hypot.apply(null, sub(c.eye, c.target));
    var wide = W > H, w = wide ? W >> 1 : W, h = wide ? H : H >> 1;
    var f = Math.min(w, h) / (2 * Math.tan(fovy / 2));
    gl.uniformMatrix4fv(U.uView, false, view);
    gl.uniformMatrix4fv(U.uProj, false, perspective(2 * Math.atan(h / (2 * f)), w / h, dist * 0.01, dist * 50));
    gl.uniform3fv(U.uMin, J.bbox_min); gl.uniform3fv(U.uSpan, sub(J.bbox_max, J.bbox_min));
    gl.uniform1f(U.uPx, baseSize * parseFloat(sizeIn.value) * f);
    for (var k = 0; k < 2; k++) {
      var x = wide ? k * w : 0, y = wide ? 0 : (1 - k) * h, F = clouds[k][frame];
      gl.viewport(x, y, w, h); gl.scissor(x, y, w, h);
      gl.clearColor(BG[0], BG[1], BG[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.bindBuffer(gl.ARRAY_BUFFER, F.buf);
      gl.vertexAttribPointer(aPos, 3, gl.UNSIGNED_SHORT, true, 6, 0);
      gl.vertexAttribPointer(aCol, 4, gl.UNSIGNED_BYTE, true, 4, F.colOffset);
      gl.drawArrays(gl.POINTS, F.first, F.n);
    }
  }
  function setFrame(i) {
    frame = ((i % frames.length) + frames.length) % frames.length; slider.value = frame; dirty = true;
    timeOut.textContent = 'frame ' + frames[frame] + ' · ' + (frames[frame] / J.fps).toFixed(2) + ' s';
  }
  function tick(now) {
    var dt = last ? Math.min((now - last) / 1000, 0.25) : 0; last = now;
    if (!home || !onScreen) { requestAnimationFrame(tick); return; }
    if (playing) {
      clock += dt * J.fps / (frames[1] - frames[0]) * parseFloat(speedSel.value);
      if (clock >= 1) { var n = Math.floor(clock); clock -= n; setFrame(frame + n); }
    }
    if (dirty) { draw(); dirty = false; }
    requestAnimationFrame(tick);
  }
  function setPlaying(p) { playing = p; playBtn.textContent = p ? '❚❚ Pause' : '▶ Play'; }
  function reset() { yaw = pitch = 0; dolly = START; shift = [0, 0, 0]; dirty = true; }
  function lim(v, a) { return Math.max(-a, Math.min(a, v)); }

  var drag = null;
  canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); });
  canvas.addEventListener('pointerdown', function (e) { if (!home) return; canvas.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; hint.classList.add('fade'); });
  canvas.addEventListener('pointermove', function (e) {
    if (!drag) return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      var c = eyeTarget(), off = sub(c.eye, c.target), fw = norm(mul(off, -1)), r = norm(cross(fw, home.up)), k = Math.hypot.apply(null, off) * 0.002;
      shift = add(shift, add(mul(r, -dx * k), mul(cross(r, fw), dy * k)));
    } else { yaw = lim(yaw - dx * 0.004, MAX_ANG); pitch = lim(pitch - dy * 0.004, MAX_ANG); }
    dirty = true;
  });
  ['pointerup', 'pointercancel'].forEach(function (n) { canvas.addEventListener(n, function () { drag = null; }); });
  canvas.addEventListener('wheel', function (e) { if (!home) return; e.preventDefault(); dolly = Math.max(0.2, Math.min(2.5, dolly * Math.exp(lim(e.deltaY / 300, 1) * 0.35))); dirty = true; }, { passive: false });
  canvas.addEventListener('dblclick', reset); q('[data-act="reset"]').addEventListener('click', reset);
  playBtn.addEventListener('click', function () { setPlaying(!playing); });
  slider.addEventListener('input', function () { if (!home) return; setPlaying(false); setFrame(+slider.value); });
  sizeIn.addEventListener('input', function () { dirty = true; }); window.addEventListener('resize', function () { dirty = true; });

  // ---------- scenes ----------
  // size: point size as a fraction of the scene's bounding-box diagonal
  var SCENES = [
    { id: 'cut_roasted_beef', set: 'n3dv', name: 'Cut Roasted Beef', size: 0.0051 },
    { id: 'cooking', set: 'exorecon', name: 'Cooking', size: 0.00426 }
  ];
  var current = SCENES[0], started = false, loading = null, chosen = {};
  var setBtns = root.querySelectorAll('[data-set]');

  // Read one gzipped file. If a source fails or sends nothing for 12 s, start over from the next one.
  function read(path, signal, onBytes, k) {
    k = k || 0;
    var ctl = new AbortController(), stop = function () { ctl.abort(); }, timer, got = 0;
    function alive() { clearTimeout(timer); timer = setTimeout(stop, 12000); }
    signal.addEventListener('abort', stop); alive();
    return fetch(DATA[k] + path, { signal: ctl.signal }).then(function (r) {
      if (!r.ok) throw new Error(r.status + ' ' + path);
      var count = new TransformStream({ transform: function (c, out) { alive(); got += c.byteLength; onBytes(c.byteLength); out.enqueue(c); } });
      return new Response(r.body.pipeThrough(count).pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    }).then(function (b) { clearTimeout(timer); return b; }, function (e) {
      clearTimeout(timer); onBytes(-got);
      if (signal.aborted) throw new DOMException('replaced', 'AbortError');
      if (k + 1 >= DATA.length) throw new Error(ctl.signal.aborted ? 'the connection stalled' : e.message);
      return read(path, signal, onBytes, k + 1);
    });
  }
  function getIndex(path, signal, k) {
    k = k || 0;
    return fetch(DATA[k] + path, { signal: signal }).then(function (r) { if (!r.ok) throw new Error(r.status + ' ' + path); return r.json(); })
      .catch(function (e) { if (signal.aborted || k + 1 >= DATA.length) throw e; return getIndex(path, signal, k + 1); });
  }
  function unpack(b, n, max) { // -> uint16 xyz for all points, then uint8 rgb + size
    var u = new Uint8Array(b), out = new ArrayBuffer(n * 10), pos = new Uint16Array(out, 0, n * 3), col = new Uint8Array(out, n * 6), a, i, v, k = 65535 / max;
    if (u.length !== n * 10) throw new Error('incomplete file');
    for (a = 0; a < 3; a++) for (i = 0, v = 0; i < n; i++) { v = (v + u[2 * a * n + i] + (u[(2 * a + 1) * n + i] << 8)) & 65535; pos[i * 3 + a] = v * k + 0.5; }
    for (a = 0; a < 3; a++) for (i = 0, v = 0; i < n; i++) { v = (v + u[(6 + a) * n + i]) & 255; col[i * 4 + a] = v; }
    for (i = 0; i < n; i++) col[i * 4 + 3] = u[9 * n + i];
    return out;
  }
  function clearClouds() {
    var seen = [];
    clouds.forEach(function (c) { c.forEach(function (F) { if (seen.indexOf(F.buf) < 0) { seen.push(F.buf); gl.deleteBuffer(F.buf); } }); });
    clouds = [[], []]; home = null;
    gl.disable(gl.SCISSOR_TEST); gl.clearColor(BG[0], BG[1], BG[2], 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.SCISSOR_TEST);
  }
  function load(scene) {
    if (loading) loading.abort();
    var ctl = loading = new AbortController(), dir = scene.id + '/', total = 0, done = 0, firstPos = null, jobs = [], j;
    clearClouds(); show('Loading ' + scene.name + '…', 0);
    if (!window.DecompressionStream) { show('Please update this browser to view the point clouds.'); return; }
    // the small index ships with the page; the point files come from DATA
    getIndex(dir + 'index.json', ctl.signal, DATA.length - 1).then(function (json) {
      j = json;
      NAMES.forEach(function (n, k) { var at = 0; j.models[n].parts.forEach(function (p) { jobs.push([k, p, at]); total += p.bytes; at += p.frames; }); });
      function progress(n) {
        done += n; if (loading !== ctl || ctl.signal.aborted) return;
        show('Loading ' + scene.name + ' · ' + Math.round(done / 1e6) + ' / ' + Math.round(total / 1e6) + ' MB', done / total);
      }
      progress(0);
      function next() {
        var job = jobs.shift(); if (!job) return;
        var k = job[0], p = job[1], at = job[2];
        return read(dir + p.file, ctl.signal, progress).then(function (raw) {
          if (ctl.signal.aborted) throw new DOMException('replaced', 'AbortError');
          var b = unpack(raw, p.points, j.max), buf = gl.createBuffer(), first = 0, counts = j.models[NAMES[k]].counts;
          gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, b, gl.STATIC_DRAW);
          if (k === 0 && at === 0) firstPos = new Uint16Array(b.slice(0, counts[0] * 6));
          for (var i = 0; i < p.frames; i++) { var n = counts[at + i]; clouds[k][at + i] = { buf: buf, n: n, first: first, colOffset: p.points * 6 }; first += n; }
          return next();
        });
      }
      return Promise.all([next(), next(), next()]);
    }).then(function () {
      J = j; frames = J.frames;
      var m = J.c2w, eye = [m[0][3], m[1][3], m[2][3]], fwd = norm([m[0][2], m[1][2], m[2][2]]), span = sub(J.bbox_max, J.bbox_min), d = [];
      for (var i = 0; i < firstPos.length; i += 45) d.push(dot(sub([0, 1, 2].map(function (a) { return J.bbox_min[a] + firstPos[i + a] / 65535 * span[a]; }), eye), fwd));
      d.sort(function (a, b) { return a - b; });
      home = { eye: eye, target: add(eye, mul(fwd, d[d.length >> 1])), up: norm([-m[0][1], -m[1][1], -m[2][1]]) };
      fovy = 2 * Math.atan(J.image_shape[0] / (2 * J.K[1][1])); baseSize = Math.hypot.apply(null, span) * scene.size;
      slider.max = frames.length - 1; overlay.hidden = true; clock = 0; reset(); setFrame(0); setPlaying(true);
    }).catch(function (e) { if (e.name !== 'AbortError' && loading === ctl) { ctl.abort(); show('Could not load the points: ' + e.message + '. Please reload the page.'); } });
  }
  function choose(scene) {
    current = scene; chosen[scene.set] = scene;
    setBtns.forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.set === scene.set); });
    if (started) load(scene);
  }
  setBtns.forEach(function (b) {
    b.addEventListener('click', function () {
      var set = b.dataset.set; if (set === current.set) return;
      choose(chosen[set] || SCENES.filter(function (s) { return s.set === set; })[0]);
    });
  });
  choose(current);

  // each scene is over 100 MB: start loading only when the viewer comes near the screen, and draw only while it is visible
  function start() { if (!started) { started = true; load(current); } }
  var ask = (navigator.connection && navigator.connection.saveData) || matchMedia('(hover: none) and (pointer: coarse)').matches;
  if (ask) { // phones and data-saver: load only on request
    show('Tap to load (over 100 MB)', 0); canvas.addEventListener('click', start);
    new IntersectionObserver(function (es) { onScreen = es[es.length - 1].isIntersecting; }).observe(canvas);
  } else if ('IntersectionObserver' in window) {
    var near = new IntersectionObserver(function (es) { if (es.some(function (e) { return e.isIntersecting; })) { near.disconnect(); start(); } }, { rootMargin: '200px' });
    var seen = new IntersectionObserver(function (es) { onScreen = es[es.length - 1].isIntersecting; });
    near.observe(root); seen.observe(canvas);
  } else start();
  requestAnimationFrame(tick);
})();
