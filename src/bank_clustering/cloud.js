// A cloud of points in three dimensions, drawn with WebGL, under a canvas for words and lines. Shared by the pages.
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), lerp = (a, b, f) => a + (b - a) * f;
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }, rgba = (c, a) => `rgba(${c.join(",")},${a})`;
const COLORS = [[70, 235, 170], [92, 150, 255], [255, 150, 60], [255, 100, 215]], GREY = [120, 130, 160], BRIGHT = "#f2f5ff", SOFT = "rgba(214,221,240,0.92)", DIM = "rgba(150,161,190,0.9)", FONT = 'Inter, "Segoe UI", system-ui, sans-serif';
const FAR = 26, address = new URLSearchParams(location.search), TEXT = +address.get("text") || 1;
const back = document.getElementById("gl"), over = document.getElementById("over"), ctx = over.getContext("2d");
const gl = back.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
let W, H, dpr, S, turned = 0;

const program = gl.createProgram();
[[gl.VERTEX_SHADER, `#version 300 es
in vec3 p; in vec4 color; in float size; uniform vec4 cam; uniform vec3 view; uniform vec2 room; out vec4 c;
void main(){ float x=cam.x*p.x-cam.y*p.y, y=cam.y*p.x+cam.x*p.y, d=cam.z*y-cam.w*p.z, up=cam.w*y+cam.z*p.z, k=${FAR.toFixed(1)}/(${FAR.toFixed(1)}+d);
 gl_Position=vec4((view.x+x*k*view.z)/room.x*2.-1.,1.-(view.y-up*k*view.z)/room.y*2.,0.,1.); gl_PointSize=size*k*k; c=vec4(color.rgb,color.a*clamp(k*k*k,.25,1.6)); }`],
[gl.FRAGMENT_SHADER, `#version 300 es
precision highp float; in vec4 c; out vec4 o;
void main(){ float r=length(gl_PointCoord-.5)*2., a=c.a*(smoothstep(1.,.0,r)*.55+smoothstep(.55,.35,r)*.6); o=vec4(c.rgb*a,a*.55); }`]].forEach(([type, source]) => {
  const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(shader); gl.attachShader(program, shader);
});
gl.linkProgram(program); gl.useProgram(program); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
[["p", 3, 0], ["color", 4, 12], ["size", 1, 28]].forEach(([name, count, offset]) => { const at = gl.getAttribLocation(program, name); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, count, gl.FLOAT, false, 32, offset); });
gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
const uniform = (name) => gl.getUniformLocation(program, name);

const fit = () => { dpr = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight; S = clamp(W / 1400, 0.72, 1.25) * TEXT; for (const c of [back, over]) { c.width = W * dpr; c.height = H * dpr; } };
const camera = (yaw, pitch, x, y, scale) => {
  const cam = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  return { cam, view: [x, y, scale], at: ([a, b, c]) => { const px = cam[0] * a - cam[1] * b, py = cam[1] * a + cam[0] * b, k = FAR / (FAR + cam[2] * py - cam[3] * c); return [x + px * k * scale, y - (cam[3] * py + cam[2] * c) * k * scale]; } };
};
// vertices: x, y, z, red, green, blue, opacity, size for every point
const cloud = (vertices, eye) => {
  gl.viewport(0, 0, back.width, back.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
  gl.uniform4f(uniform("cam"), ...eye.cam); gl.uniform3f(uniform("view"), ...eye.view); gl.uniform2f(uniform("room"), W, H); gl.drawArrays(gl.POINTS, 0, vertices.length / 8);
};
const clean = () => { ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); };
const text = (words, x, y, size, color = DIM, weight = 400, align = "left") => { ctx.font = `${weight} ${size * S}px ${FONT}`; ctx.textAlign = align; ctx.fillStyle = color; ctx.shadowColor = "#05060b"; ctx.shadowBlur = 6 * dpr; ctx.fillText(words, x, y); ctx.shadowBlur = 0; return ctx.measureText(words).width; };
const trace = (points, color, width, alpha = 1, glow = 0) => { if (points.length < 2) return; ctx.save(); ctx.lineCap = ctx.lineJoin = "round"; ctx.strokeStyle = rgba(color, alpha); ctx.lineWidth = width; if (glow) { ctx.shadowColor = rgba(color, alpha); ctx.shadowBlur = glow * dpr; } ctx.beginPath(); points.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke(); ctx.restore(); };
const ball = ([x, y], radius, color) => { ctx.save(); ctx.shadowColor = rgba(color, 1); ctx.shadowBlur = 16 * dpr; ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, radius, 0, 7); ctx.fill(); ctx.lineWidth = radius * 0.55; ctx.strokeStyle = rgba(color, 1); ctx.stroke(); ctx.restore(); };
// one short title, and on the right a number or a date
const title = (words, right = "", alpha = 1) => { ctx.globalAlpha = alpha; text(words, W * 0.035, H * 0.078, 17, BRIGHT, 500); text(right, W * 0.965, H * 0.078, 17, SOFT, 400, "right"); ctx.globalAlpha = 1; };
// a name over the points, on a dark veil that keeps it readable, with a quieter line below
const label = (name, line, x, y, color, alpha) => {
  ctx.globalAlpha = alpha; ctx.font = `400 ${12.5 * S}px ${FONT}`; const below = line ? ctx.measureText(line).width : 0; ctx.font = `600 ${15 * S}px ${FONT}`; const width = Math.max(below, ctx.measureText(name).width);
  ctx.fillStyle = "rgba(5,6,11,0.66)"; ctx.beginPath(); ctx.roundRect(x - 8 * S, y - 17 * S, width + 16 * S, (line ? 42 : 25) * S, 7 * S); ctx.fill();
  text(name, x, y, 15, color, 600); if (line) text(line, x, y + 17 * S, 12.5, SOFT); ctx.globalAlpha = 1;
};
// the groups: a colored dot, the name and, if there is one, a number
const names = (shown, y) => { let x = W * 0.06; shown.forEach(([name, color, count]) => { ctx.fillStyle = rgba(color, 1); ctx.beginPath(); ctx.arc(x + 4 * S, y - 4.5 * S, 4 * S, 0, 7); ctx.fill(); x += 14 * S; x += text(name, x, y, 13, SOFT); if (count !== undefined) x += 6 * S + text(count, x + 6 * S, y, 13, BRIGHT, 600); x += 24 * S; }); };

// drag: turn the cloud; arrows: move through time; space: stop and go. ?t= shows a single moment, from 0 to 1
const play = (draw, seconds) => {
  const fixed = address.get("t"); fit();
  if (fixed !== null) { const still = () => { fit(); draw(+fixed, +fixed * seconds); }; still(); addEventListener("resize", still); return; }
  let share = 0, playing = true, last = performance.now(), clock = 0, held = null;
  addEventListener("resize", fit);
  addEventListener("keydown", (e) => { if (e.key === "ArrowRight" || e.key === "ArrowLeft") { playing = false; share = clamp(share + (e.key === "ArrowRight" ? 0.005 : -0.005), 0, 1); e.preventDefault(); } else if (e.key === " ") { playing = !playing; e.preventDefault(); } });
  over.onpointerdown = (e) => { over.setPointerCapture(e.pointerId); held = { x: e.clientX, turned }; };
  over.onpointermove = (e) => { if (held) turned = held.turned + (held.x - e.clientX) / 260; };
  over.onpointerup = over.onpointercancel = () => { held = null; };
  (function loop(time) { const step = Math.min(0.1, (time - last) / 1000); last = time; clock += step; if (playing) { share += step / seconds; if (share >= 1.1) share = 0; } draw(Math.min(share, 1), clock); requestAnimationFrame(loop); })(last);
};
