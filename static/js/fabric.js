/* fabric.js — animated crystal-yellow dot-starfield background.
   Renders tiny twinkling dots and dot-cluster star shapes across depth layers
   in the crystal-yellow / gold palette, moving smoothly with cursor parallax
   and subtle cursor attraction + dotted constellation highlights.
   No libraries, no network, no build step.
   Public API:
     legalFabric.start()
     legalFabric.stop()
     legalFabric.setMode("idle" | "searching" | "result" | "calm")
     legalFabric.stats()
*/

(function (root) {
  "use strict";

  var CONFIG = {
    COLOURS: [
      [10, 9, 7],      // deep gold base (near-black)
      [184, 134, 11],  // amber
      [255, 216, 58],  // bright crystal yellow
      [255, 246, 207]  // pale crystal
    ],
    DOT_COUNT: 120,
    STAR_COUNT: 28,
    LINK_RADIUS: 135,
    CURSOR_RADIUS: 180,
    PARALLAX_PX: 42,
    CURSOR_PULL: 26,
    DPR_CAP: 1.5,
    FRAME_MS: 1000 / 30,
    MAX_FRAME_MS: 40,
    CALM_SPEED: 0.45,
    SEARCH_SPEED: 2.2
  };

  var state = {
    canvas: null,
    ctx: null,
    width: 0,
    height: 0,
    dpr: 1,
    cx: 0,
    cy: 0,
    running: false,
    hidden: false,
    reduced: false,
    staticMode: false,
    bound: false,
    mode: "idle",
    time: 0,
    dots: [],
    stars: [],
    pointer: {
      x: 0,
      y: 0,
      targetX: 0,
      targetY: 0,
      px: 0,
      py: 0,
      active: false,
      strength: 0
    },
    lastTime: 0,
    rafId: null,
    fps: 0,
    averageDrawMs: 0,
    perf: { quality: 2, frames: 0, drawMs: 0, since: 0, frameCount: 0 }
  };

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function rgba(rgb, alpha) {
    return "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha.toFixed(3) + ")";
  }

  function pickColour(t) {
    if (t < 0.28) return CONFIG.COLOURS[1];
    if (t < 0.76) return CONFIG.COLOURS[2];
    return CONFIG.COLOURS[3];
  }

  function makeParticles() {
    var i;
    state.dots = [];
    for (i = 0; i < CONFIG.DOT_COUNT; i++) {
      var depth = 0.25 + Math.random() * 0.85;
      state.dots.push({
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.012 * depth,
        vy: (Math.random() - 0.5) * 0.012 * depth,
        depth: depth,
        radius: 0.7 + depth * 1.35,
        phase: Math.random() * Math.PI * 2,
        twinkleSpeed: 1.2 + Math.random() * 2.2,
        colour: pickColour(Math.random()),
        alpha: 0.28 + Math.random() * 0.55
      });
    }

    state.stars = [];
    for (i = 0; i < CONFIG.STAR_COUNT; i++) {
      var sDepth = 0.45 + Math.random() * 0.8;
      state.stars.push({
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.009 * sDepth,
        vy: (Math.random() - 0.5) * 0.009 * sDepth,
        depth: sDepth,
        points: Math.random() < 0.65 ? 4 : 5,
        size: 7 + sDepth * 8,
        angle: Math.random() * Math.PI * 2,
        spin: (Math.random() - 0.5) * 0.32,
        phase: Math.random() * Math.PI * 2,
        twinkleSpeed: 1.0 + Math.random() * 1.6,
        colour: pickColour(0.35 + Math.random() * 0.65),
        alpha: 0.42 + Math.random() * 0.48
      });
    }
  }

  function ensureCanvas() {
    if (state.canvas) return true;
    var canvas = document.getElementById("fabric-canvas");
    if (!canvas) {
      canvas = document.createElement("canvas");
      canvas.id = "fabric-canvas";
      document.body.insertBefore(canvas, document.body.firstChild);
    }
    var ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) {
      if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
      return false;
    }
    state.canvas = canvas;
    state.ctx = ctx;
    return true;
  }

  function resize() {
    if (!state.canvas || !state.ctx) return;
    state.width = Math.max(1, root.innerWidth);
    state.height = Math.max(1, root.innerHeight);
    state.dpr = Math.min(root.devicePixelRatio || 1, CONFIG.DPR_CAP);
    state.canvas.width = Math.round(state.width * state.dpr);
    state.canvas.height = Math.round(state.height * state.dpr);
    state.canvas.style.width = state.width + "px";
    state.canvas.style.height = state.height + "px";
    state.ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    state.cx = state.width * 0.5;
    state.cy = state.height * 0.5;
    if (!state.pointer.active) {
      state.pointer.px = state.cx;
      state.pointer.py = state.cy;
    }
    if (state.staticMode || (state.reduced && state.running)) {
      drawFrame(0, true);
    }
  }

  function pageMode() {
    var page = document.body ? document.body.getAttribute("data-page") : "";
    var path = root.location ? root.location.pathname : "";
    if (page === "section") return "calm";
    if (/^\/threads\/\d+$/.test(path)) return "calm";
    return "idle";
  }

  function modeSpeed() {
    if (state.mode === "searching") return CONFIG.SEARCH_SPEED;
    if (state.mode === "calm") return CONFIG.CALM_SPEED;
    return 1.0;
  }

  function wrapUnit(v) {
    if (v < -0.05) return v + 1.1;
    if (v > 1.05) return v - 1.1;
    return v;
  }

  function drawDotStar(ctx, x, y, star, twinkle, boost) {
    var rMax = star.size * (0.9 + twinkle * 0.16 + boost * 0.25);
    var dotR = Math.max(0.85, 1.15 * star.depth + boost * 0.65);
    var alpha = clamp(star.alpha * (0.58 + 0.42 * twinkle) + boost * 0.35, 0, 1);

    // Center bright dot
    ctx.fillStyle = rgba(CONFIG.COLOURS[3], alpha);
    ctx.beginPath();
    ctx.arc(x, y, dotR * 1.45, 0, Math.PI * 2);
    ctx.fill();

    // Radiating dot-dot star arms (2 or 3 dots per arm)
    var pts = star.points;
    var step = (Math.PI * 2) / pts;
    var ringCount = pts === 4 ? 3 : 2;
    ctx.fillStyle = rgba(star.colour, alpha * 0.9);
    for (var p = 0; p < pts; p++) {
      var a = star.angle + p * step;
      var ca = Math.cos(a);
      var sa = Math.sin(a);
      for (var ring = 1; ring <= ringCount; ring++) {
        var frac = ring / ringCount;
        var dist = rMax * frac;
        var dr = dotR * (1.05 - frac * 0.48);
        ctx.beginPath();
        ctx.arc(x + ca * dist, y + sa * dist, Math.max(0.55, dr), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Subtle inner diagonal accent dots for 4-point sparkle stars
    if (pts === 4) {
      ctx.fillStyle = rgba(star.colour, alpha * 0.55);
      var innerDist = rMax * 0.34;
      for (var d = 0; d < 4; d++) {
        var da = star.angle + (d + 0.5) * step;
        ctx.beginPath();
        ctx.arc(
          x + Math.cos(da) * innerDist,
          y + Math.sin(da) * innerDist,
          Math.max(0.5, dotR * 0.65),
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }
  }

  function drawFrame(dt, still) {
    var ctx = state.ctx;
    var w = state.width;
    var h = state.height;
    var speed = modeSpeed();
    var calmScale = state.mode === "calm" ? 0.65 : 1.0;

    if (!still) {
      state.time += dt * speed;
      var ease = Math.min(1, dt * 6);
      state.pointer.x += (state.pointer.targetX - state.pointer.x) * ease;
      state.pointer.y += (state.pointer.targetY - state.pointer.y) * ease;
      var targetStrength = state.pointer.active ? 1 : 0;
      state.pointer.strength += (targetStrength - state.pointer.strength) * Math.min(1, dt * 4);
    }

    // Backdrop radial gradient matching #0a0907 / #050403
    var glowX = state.cx + state.pointer.x * 90;
    var glowY = state.height * 0.36 + state.pointer.y * 60;
    var bg = ctx.createRadialGradient(glowX, glowY, 0, state.cx, state.cy, Math.max(w, h) * 0.78);
    bg.addColorStop(0, "#171308");
    bg.addColorStop(0.48, "#0a0907");
    bg.addColorStop(1, "#050403");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle warm cursor halo when pointer is active
    if (state.pointer.strength > 0.02) {
      var halo = ctx.createRadialGradient(
        state.pointer.px, state.pointer.py, 0,
        state.pointer.px, state.pointer.py, CONFIG.CURSOR_RADIUS
      );
      halo.addColorStop(0, rgba(CONFIG.COLOURS[2], 0.10 * state.pointer.strength * calmScale));
      halo.addColorStop(0.5, rgba(CONFIG.COLOURS[1], 0.04 * state.pointer.strength * calmScale));
      halo.addColorStop(1, "rgba(10,9,7,0)");
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, w, h);
    }

    var i, d, s;
    var dotCount = state.perf.quality === 2 ? state.dots.length : Math.floor(state.dots.length * 0.65);

    // Layer 1: twinkling starfield dots moving with cursor parallax
    for (i = 0; i < dotCount; i++) {
      d = state.dots[i];
      if (!still) {
        d.x = wrapUnit(d.x + d.vx * dt * speed);
        d.y = wrapUnit(d.y + d.vy * dt * speed);
      }
      var sx = d.x * w - state.pointer.x * CONFIG.PARALLAX_PX * d.depth;
      var sy = d.y * h - state.pointer.y * CONFIG.PARALLAX_PX * d.depth;

      var boost = 0;
      if (state.pointer.strength > 0.01) {
        var dx = sx - state.pointer.px;
        var dy = sy - state.pointer.py;
        var distSq = dx * dx + dy * dy;
        var maxR = CONFIG.CURSOR_RADIUS;
        if (distSq < maxR * maxR && distSq > 1) {
          var dist = Math.sqrt(distSq);
          var factor = (1 - dist / maxR) * state.pointer.strength;
          boost = factor;
          sx -= (dx / dist) * factor * CONFIG.CURSOR_PULL * 0.45 * d.depth;
          sy -= (dy / dist) * factor * CONFIG.CURSOR_PULL * 0.45 * d.depth;
        }
      }

      var tw = 0.5 + 0.5 * Math.sin(state.time * d.twinkleSpeed + d.phase);
      var alpha = clamp((d.alpha * (0.45 + 0.55 * tw) + boost * 0.4) * calmScale, 0.05, 1);
      ctx.fillStyle = rgba(d.colour, alpha);
      ctx.beginPath();
      ctx.arc(sx, sy, d.radius + boost * 0.85, 0, Math.PI * 2);
      ctx.fill();
    }

    // Compute screen positions for dot-cluster star shapes
    var starCoords = [];
    for (i = 0; i < state.stars.length; i++) {
      s = state.stars[i];
      if (!still) {
        s.x = wrapUnit(s.x + s.vx * dt * speed);
        s.y = wrapUnit(s.y + s.vy * dt * speed);
        s.angle += s.spin * dt * speed;
      }
      var stx = s.x * w - state.pointer.x * CONFIG.PARALLAX_PX * 1.35 * s.depth;
      var sty = s.y * h - state.pointer.y * CONFIG.PARALLAX_PX * 1.35 * s.depth;

      var sBoost = 0;
      if (state.pointer.strength > 0.01) {
        var sdx = stx - state.pointer.px;
        var sdy = sty - state.pointer.py;
        var sDistSq = sdx * sdx + sdy * sdy;
        var sMaxR = CONFIG.CURSOR_RADIUS * 1.15;
        if (sDistSq < sMaxR * sMaxR && sDistSq > 1) {
          var sDist = Math.sqrt(sDistSq);
          var sFactor = (1 - sDist / sMaxR) * state.pointer.strength;
          sBoost = sFactor;
          stx -= (sdx / sDist) * sFactor * CONFIG.CURSOR_PULL * s.depth;
          sty -= (sdy / sDist) * sFactor * CONFIG.CURSOR_PULL * s.depth;
        }
      }
      starCoords.push({ x: stx, y: sty, boost: sBoost, star: s });
    }

    // Subtle dotted constellation threads near cursor
    if (state.pointer.strength > 0.02 && state.perf.quality >= 1) {
      ctx.save();
      ctx.setLineDash([1.5, 5]);
      ctx.lineWidth = 1;
      for (i = 0; i < starCoords.length; i++) {
        var item = starCoords[i];
        var cdx = item.x - state.pointer.px;
        var cdy = item.y - state.pointer.py;
        var cdist = Math.sqrt(cdx * cdx + cdy * cdy);
        if (cdist < CONFIG.LINK_RADIUS) {
          var linkAlpha = (1 - cdist / CONFIG.LINK_RADIUS) * 0.36 * state.pointer.strength * calmScale;
          ctx.strokeStyle = rgba(CONFIG.COLOURS[2], linkAlpha);
          ctx.beginPath();
          ctx.moveTo(state.pointer.px, state.pointer.py);
          ctx.lineTo(item.x, item.y);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Layer 2: dot-dot star shapes
    for (i = 0; i < starCoords.length; i++) {
      var c = starCoords[i];
      var sTw = 0.5 + 0.5 * Math.sin(state.time * c.star.twinkleSpeed + c.star.phase);
      drawDotStar(ctx, c.x, c.y, c.star, sTw, c.boost * calmScale);
    }
  }

  function measure(drawMs, timestamp) {
    var perf = state.perf;
    perf.frames++;
    perf.drawMs += drawMs;
    perf.frameCount++;
    if (!perf.since) perf.since = timestamp;
    var span = timestamp - perf.since;
    if (span >= 1000) {
      state.fps = perf.frameCount * 1000 / span;
      state.averageDrawMs = perf.drawMs / Math.max(1, perf.frames);
      perf.frames = 0;
      perf.drawMs = 0;
      perf.frameCount = 0;
      perf.since = timestamp;

      if (state.averageDrawMs > CONFIG.MAX_FRAME_MS) {
        if (perf.quality === 2) {
          perf.quality = 1;
        } else if (perf.quality === 1) {
          perf.quality = 0;
          drawStaticFallback();
        }
      }
    }
  }

  function drawStaticFallback() {
    state.staticMode = true;
    drawFrame(0, true);
  }

  function frame(timestamp) {
    if (!state.running || state.hidden || state.staticMode) {
      state.rafId = null;
      return;
    }
    state.rafId = requestAnimationFrame(frame);
    if (state.reduced) {
      drawFrame(0, true);
      return;
    }
    if (state.lastTime && timestamp - state.lastTime < CONFIG.FRAME_MS - 1.5) {
      return;
    }
    var dt = state.lastTime
      ? Math.min(0.05, (timestamp - state.lastTime) / 1000)
      : 1 / 30;
    state.lastTime = timestamp;
    var started = root.performance && root.performance.now
      ? root.performance.now()
      : Date.now();
    drawFrame(dt, false);
    measure((root.performance && root.performance.now
      ? root.performance.now()
      : Date.now()) - started, timestamp);
  }

  function setPointerTarget(x, y) {
    state.pointer.px = x;
    state.pointer.py = y;
    state.pointer.active = true;
    state.pointer.targetX = clamp((x / Math.max(1, state.width) - 0.5) * 2, -1, 1);
    state.pointer.targetY = clamp((y / Math.max(1, state.height) - 0.5) * 2, -1, 1);
  }

  function clearPointer() {
    state.pointer.active = false;
    state.pointer.targetX = 0;
    state.pointer.targetY = 0;
  }

  function onVisibilityChange() {
    state.hidden = document.hidden;
    if (state.hidden) {
      if (state.rafId !== null) cancelAnimationFrame(state.rafId);
      state.rafId = null;
      return;
    }
    if (state.running && !state.reduced && !state.staticMode) {
      state.lastTime = 0;
      if (state.rafId === null) state.rafId = requestAnimationFrame(frame);
    }
  }

  function bindEvents() {
    if (state.bound) return;
    state.bound = true;
    root.addEventListener("resize", resize);
    document.addEventListener("visibilitychange", onVisibilityChange);
    root.addEventListener("pointermove", function (event) {
      if (!state.reduced) setPointerTarget(event.clientX, event.clientY);
    }, { passive: true });
    document.addEventListener("pointerleave", clearPointer);
    root.addEventListener("blur", clearPointer);
  }

  root.legalFabric = {
    start: function () {
      if (state.running) return true;
      if (!document.body || !ensureCanvas()) return false;
      state.running = true;
      state.hidden = document.hidden;
      state.reduced = root.matchMedia
        ? root.matchMedia("(prefers-reduced-motion: reduce)").matches
        : false;
      state.staticMode = false;
      state.perf = { quality: 2, frames: 0, drawMs: 0, since: 0, frameCount: 0 };
      state.fps = 0;
      state.averageDrawMs = 0;
      state.time = 0;
      state.mode = pageMode();
      if (!state.dots.length) makeParticles();
      document.body.classList.remove("fabric-disabled");
      document.body.classList.add("fabric-on");
      bindEvents();
      resize();
      if (state.reduced) {
        drawFrame(0, true);
        return true;
      }
      state.lastTime = 0;
      state.rafId = requestAnimationFrame(frame);
      return true;
    },

    stop: function () {
      state.running = false;
      if (state.rafId !== null) {
        cancelAnimationFrame(state.rafId);
        state.rafId = null;
      }
      if (state.canvas && state.canvas.parentNode) {
        state.canvas.parentNode.removeChild(state.canvas);
      }
      state.canvas = null;
      state.ctx = null;
      if (document.body) {
        document.body.classList.remove("fabric-on");
        document.body.classList.add("fabric-disabled");
      }
    },

    setMode: function (mode) {
      if (mode === "result") {
        state.mode = pageMode();
      } else if (mode === "searching" || mode === "calm" || mode === "idle") {
        state.mode = mode;
      } else {
        return;
      }
      if (state.running && !state.reduced && !state.staticMode &&
          state.rafId === null) {
        state.lastTime = 0;
        state.rafId = requestAnimationFrame(frame);
      }
    },

    stats: function () {
      return {
        running: state.running,
        mode: state.mode,
        fps: Math.round(state.fps * 10) / 10,
        drawMs: Math.round(state.averageDrawMs * 100) / 100,
        quality: state.perf.quality,
        static: state.staticMode
      };
    }
  };

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", function () {
        root.legalFabric.start();
      });
    } else {
      root.legalFabric.start();
    }
  }
})(typeof window !== "undefined" ? window : {});
