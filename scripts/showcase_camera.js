() => {
  const el = selector => document.querySelector(selector);
  const rect = selector => el(selector).getBoundingClientRect();
  const point = (selector, x = .5, y = .5) => {
    const b = rect(selector);
    return [b.x + b.width*x, b.y + b.height*y];
  };
  const paint = () => new Promise(requestAnimationFrame);
  function shader() {
    const canvas = el("#screen canvas");
    const gl = canvas.getContext("webgl2");
    const program = gl.getParameter(gl.CURRENT_PROGRAM);
    const uniform = key => gl.getUniform(program, gl.getUniformLocation(program, key));
    const row = new Uint8Array(canvas.width * 4);
    gl.readPixels(0, canvas.height >> 1, canvas.width, 1, gl.RGBA, gl.UNSIGNED_BYTE, row);
    const stamp = row.reduce((a, b) => Math.imul(a ^ b, 16777619), 2166136261) >>> 0;
    if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) throw Error("WebGL2 readback failed");
    return {stamp, split: uniform("uSplit"), original: uniform("uShowOriginal"), grid: uniform("uLutSize")};
  }
  async function seek(frame) {
    const video = el("video");
    video.pause();
    const target = (frame + .5) / 24;
    if (!(target < video.duration)) throw Error("Bridge Clip frame out of range");
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error("Bridge Clip seek timed out")), 5000);
      video.addEventListener("seeked", () => { clearTimeout(timer); resolve(); }, {once: true});
      video.currentTime = target;
    });
    await paint();
    if (Math.abs(video.currentTime - target) > .001 || video.readyState < 2) throw Error("Bad seek");
    return {frame, ...shader()};
  }
  const room = el("#room");
  const looks = [...room.querySelectorAll("[data-look]")];
  const sources = [...room.querySelectorAll("[data-source]")];
  const desk = rect("#desk");
  const box = rect("#room");
  const macro = index => {
    const left = index ? looks[index].getBoundingClientRect().x - 6 : rect("#looks").x - 11;
    const right = looks[index+2].getBoundingClientRect().right + 6;
    const z = 1280 / (right-left);
    return [(left+right)/2, rect("#looks").top - 7 + 360/z, z];
  };
  const screen = rect(".mask");
  const poses = {
    screen: [...point(".mask"), 1280 / screen.width],
    steel: macro(0),
    acam: macro(2),
    pool: [(16+730)/2, rect("#sources").y - 10 + 360*714/1280, 1280/714],
    source: [(sources[2].getBoundingClientRect().x + sources[3].getBoundingClientRect().right)/2,
      rect("#sources .frames").y + rect("#sources .frames").height/2, 5.9],
    trim: [desk.x + desk.width/2 + 10, desk.y + 108, 3.35],
    export: [desk.x + desk.width/2, desk.y + 82, 3.50],
    whole: [...point("#room"), Math.min(1280 / box.width, 720 / box.height)],
  };
  room.style.transformOrigin = "0 0";
  function go([name, to, t]) {
    if (name === "scopeTabs" && !poses.scopeTabs) {
      room.style.transform = "none";
      const top = rect(".scope-tabs").top - 6;
      const cx = desk.x + desk.width/2;
      poses.scopeTabs = [cx, top + 360/2.94, 2.94];
      poses.scopes = [cx, top + 360/2.23, 2.23];
    }
    let [x, y, z] = poses[name];
    if (to) {
      const [u, v, w] = poses[to];
      x += (u - x)*t;
      y += (v - y)*t;
      z *= Math.pow(w/z, t);
    }
    room.style.transform = `translate(${640-z*x+(z-1)*box.x}px,${360-z*y+(z-1)*box.y}px) scale(${z})`;
  }
  const started = new WeakMap();
  function animate(n) {
    for (const a of document.getAnimations()) {
      const end = a.effect.getComputedTiming().endTime;
      if (!Number.isFinite(end)) continue;
      if (!started.has(a)) {
        a.pause();
        started.set(a, n);
      }
      const dt = (n - started.get(a)) * 1000 / 30;
      if (dt < end) a.currentTime = dt;
      else if (a.playState !== "finished") a.finish();
    }
  }
  function offset() {
    const wheel = "[data-wheel=midtones]";
    const [x,y] = point(wheel);
    const [u,v] = point(wheel + " .wheel-puck");
    const distance = Math.hypot(u-x, v-y);
    const radius = rect(wheel).width * .36;
    return {distance, radius, fraction: distance/radius};
  }
  window.camera = {point, paint, shader, seek, go, poses, animate, offset};
  return poses;
}
