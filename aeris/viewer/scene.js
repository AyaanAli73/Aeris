/* AERIS Offline 3D Cube Scene (Phase 13 Part 13.2)
 * Self-contained software-projected 3D cube (zero external CDN requests,
 * zero Three.js remote fetch, zero eval/filesystem access).
 * Accepts ONLY narrow structured messages on window.aerisApplyCommand(msg).
 */
(function () {
  "use strict";

  const INITIAL_STATE = Object.freeze({
    tool: "rotate",
    rotX: -0.45,
    rotY: 0.60,
    panX: 0.0,
    panY: 0.0,
    zoom: 1.0,
  });

  const ALLOWED_TOOLS = new Set(["rotate", "move", "zoom"]);
  const ALLOWED_ACTIONS = new Set(["set_tool", "transform", "set_transform", "reset", "resize"]);
  const MIN_ZOOM = 0.4;
  const MAX_ZOOM = 3.0;
  const MAX_PAN = 2.5;

  const state = {
    tool: INITIAL_STATE.tool,
    rotX: INITIAL_STATE.rotX,
    rotY: INITIAL_STATE.rotY,
    panX: INITIAL_STATE.panX,
    panY: INITIAL_STATE.panY,
    zoom: INITIAL_STATE.zoom,
    width: 640,
    height: 400,
  };

  // Original unit cube vertices & faces (relative UI geometry, not physical depth).
  const VERTS = [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
  ];
  const FACES = [
    { idx: [0, 1, 2, 3], color: "#0f766e" }, // back
    { idx: [4, 5, 6, 7], color: "#14b8a6" }, // front
    { idx: [0, 1, 5, 4], color: "#0284c7" }, // bottom
    { idx: [3, 2, 6, 7], color: "#38bdf8" }, // top
    { idx: [0, 3, 7, 4], color: "#334155" }, // left
    { idx: [1, 2, 6, 5], color: "#475569" }, // right
  ];

  const canvas = document.getElementById("stage");
  const hud = document.getElementById("hud");
  const ctx = canvas ? canvas.getContext("2d") : null;

  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function resizeCanvas(w, h) {
    if (!canvas) return;
    const width = Math.max(64, Math.floor(isFiniteNum(w) ? w : window.innerWidth));
    const height = Math.max(64, Math.floor(isFiniteNum(h) ? h : window.innerHeight));
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    state.width = width;
    state.height = height;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    render();
  }

  function projectVertex(v) {
    const cx = Math.cos(state.rotX), sx = Math.sin(state.rotX);
    const cy = Math.cos(state.rotY), sy = Math.sin(state.rotY);

    // Rotate around Y then X
    const x1 = v[0] * cy + v[2] * sy;
    const z1 = -v[0] * sy + v[2] * cy;
    const y2 = v[1] * cx - z1 * sx;
    const z2 = v[1] * sx + z1 * cx;

    const dist = 4.6;
    const persp = dist / Math.max(0.8, dist - z2);
    const scale = Math.min(state.width, state.height) * 0.24 * state.zoom;
    return {
      x: state.width * 0.5 + (x1 + state.panX) * scale * persp,
      y: state.height * 0.5 - (y2 + state.panY) * scale * persp,
      z: z2,
    };
  }

  function render() {
    if (!ctx) return;
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, state.width, state.height);

    const pts = VERTS.map(projectVertex);
    const sorted = FACES.map((face) => {
      const avgZ = face.idx.reduce((acc, i) => acc + pts[i].z, 0) / 4;
      return { face, avgZ };
    }).sort((a, b) => a.avgZ - b.avgZ);

    for (const item of sorted) {
      const idx = item.face.idx;
      ctx.beginPath();
      ctx.moveTo(pts[idx[0]].x, pts[idx[0]].y);
      for (let k = 1; k < idx.length; k++) {
        ctx.lineTo(pts[idx[k]].x, pts[idx[k]].y);
      }
      ctx.closePath();
      ctx.fillStyle = item.face.color;
      ctx.fill();
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    if (hud) {
      hud.textContent =
        "Offline 3D Cube — Relative UI view | Tool: " +
        state.tool +
        " | Zoom: " +
        state.zoom.toFixed(2) +
        "x";
    }
  }

  function applyCommand(msg) {
    if (!msg || typeof msg !== "object" || Array.isArray(msg)) {
      return { ok: false, reason: "invalid_payload" };
    }
    const action = msg.action;
    if (typeof action !== "string" || !ALLOWED_ACTIONS.has(action)) {
      return { ok: false, reason: "unknown_action" };
    }
    if (action === "reset") {
      Object.assign(state, INITIAL_STATE);
      render();
      return { ok: true, state: Object.assign({}, state) };
    }
    if (action === "set_tool") {
      if (typeof msg.tool !== "string" || !ALLOWED_TOOLS.has(msg.tool)) {
        return { ok: false, reason: "unknown_tool" };
      }
      state.tool = msg.tool;
      render();
      return { ok: true, state: Object.assign({}, state) };
    }
    if (action === "resize") {
      if (!isFiniteNum(msg.width) || !isFiniteNum(msg.height) || msg.width <= 0 || msg.height <= 0) {
        return { ok: false, reason: "invalid_dimensions" };
      }
      resizeCanvas(msg.width, msg.height);
      return { ok: true, state: Object.assign({}, state) };
    }
    if (action === "set_transform") {
      if (
        !isFiniteNum(msg.rot_x) ||
        !isFiniteNum(msg.rot_y) ||
        !isFiniteNum(msg.pan_x) ||
        !isFiniteNum(msg.pan_y) ||
        !isFiniteNum(msg.zoom)
      ) {
        return { ok: false, reason: "non_finite_value" };
      }
      if (typeof msg.tool === "string" && ALLOWED_TOOLS.has(msg.tool)) {
        state.tool = msg.tool;
      }
      state.rotX = clamp(msg.rot_x, -1.5, 1.5);
      state.rotY = msg.rot_y;
      state.panX = clamp(msg.pan_x, -MAX_PAN, MAX_PAN);
      state.panY = clamp(msg.pan_y, -MAX_PAN, MAX_PAN);
      state.zoom = clamp(msg.zoom, MIN_ZOOM, MAX_ZOOM);
      render();
      return { ok: true, state: Object.assign({}, state) };
    }
    if (action === "transform") {
      const dx = msg.dx === undefined ? 0 : msg.dx;
      const dy = msg.dy === undefined ? 0 : msg.dy;
      const scaleDelta = msg.scale_delta === undefined ? 0 : msg.scale_delta;
      if (!isFiniteNum(dx) || !isFiniteNum(dy) || !isFiniteNum(scaleDelta)) {
        return { ok: false, reason: "non_finite_value" };
      }
      const tool = typeof msg.tool === "string" && ALLOWED_TOOLS.has(msg.tool) ? msg.tool : state.tool;
      state.tool = tool;
      if (tool === "rotate") {
        state.rotY += dx * 2.5;
        state.rotX = clamp(state.rotX + dy * 2.5, -1.5, 1.5);
      } else if (tool === "move") {
        state.panX = clamp(state.panX + dx * 2.0, -MAX_PAN, MAX_PAN);
        state.panY = clamp(state.panY - dy * 2.0, -MAX_PAN, MAX_PAN);
      } else if (tool === "zoom") {
        state.zoom = clamp(state.zoom + (scaleDelta !== 0 ? scaleDelta : -dy * 1.5), MIN_ZOOM, MAX_ZOOM);
      }
      render();
      return { ok: true, state: Object.assign({}, state) };
    }
    return { ok: false, reason: "unhandled_action" };
  }

  // Physical pointer drag fallback directly inside the viewer page.
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  if (canvas) {
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("pointerup", () => { dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = (e.clientX - lastX) / Math.max(1, state.width);
      const dy = (e.clientY - lastY) / Math.max(1, state.height);
      lastX = e.clientX;
      lastY = e.clientY;
      applyCommand({ action: "transform", tool: state.tool, dx, dy, scale_delta: 0 });
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      applyCommand({ action: "transform", tool: "zoom", dx: 0, dy: 0, scale_delta: e.deltaY < 0 ? 0.12 : -0.12 });
    }, { passive: false });
  }

  window.addEventListener("resize", () => resizeCanvas(window.innerWidth, window.innerHeight));
  window.aerisApplyCommand = applyCommand;
  window.aerisGetState = () => Object.assign({}, state);

  resizeCanvas(window.innerWidth, window.innerHeight);
})();
