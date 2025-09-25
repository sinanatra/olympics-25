<script>
  import { onMount, onDestroy, createEventDispatcher } from "svelte";
  import { browser } from "$app/environment";

  let PoseLandmarker, FilesetResolver;

  const dispatch = createEventDispatcher();

  export let modelUrl = "/models";
  export let intervalMs = 150;
  export let showLandmarks = true;
  export let showSkeleton = true;

  let videoEl, canvasEl;
  let ctx = null;

  let landmarker = null;
  let timer = null;
  let running = false;

  const KP_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
  ];

  function syncCanvasToVideo() {
    if (!videoEl || !canvasEl) return;
    const w = videoEl.videoWidth || 640;
    const h = videoEl.videoHeight || 480;
    canvasEl.width = w;
    canvasEl.height = h;
    ctx = canvasEl.getContext("2d");
  }

  function dist(ax, ay, bx, by) {
    const dx = ax - bx,
      dy = ay - by;
    return Math.hypot(dx, dy) || 1e-6;
  }

  function makePoseDescriptor(result) {
    const lm = result.landmarks && result.landmarks[0];
    if (!lm || !lm.length) return null;

    const W = (canvasEl && canvasEl.width) || 1;
    const H = (canvasEl && canvasEl.height) || 1;

    const pts = lm.map((p) => ({
      x: p.x * W,
      y: p.y * H,
      v: (p.visibility || 0) > 0 ? 1 : 0,
    }));

    const Lhip = pts[24],
      Rhip = pts[23];
    const Lsh = pts[11],
      Rsh = pts[12];

    const pelvis =
      Lhip && Rhip
        ? { x: (Lhip.x + Rhip.x) / 2, y: (Lhip.y + Rhip.y) / 2 }
        : { x: pts[0].x, y: pts[0].y };

    let scale = Lsh && Rsh ? dist(Lsh.x, Lsh.y, Rsh.x, Rsh.y) : 0;
    if (!Number.isFinite(scale) || scale < 1e-3) {
      scale = Lhip && Rhip ? dist(Lhip.x, Lhip.y, Rhip.x, Rhip.y) : 1;
    }
    if (!Number.isFinite(scale) || scale < 1e-3) scale = 1;

    const geo = [];
    const vis = [];
    for (let i = 0; i < KP_NAMES.length; i++) {
      const p = pts[i];
      if (!p) {
        geo.push(0, 0);
        vis.push(0);
        continue;
      }
      const x = (p.x - pelvis.x) / scale;
      const y = (p.y - pelvis.y) / scale;
      geo.push(Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0);
      vis.push(p.v);
    }

    let s = 0;
    for (const v of geo) s += v * v;
    const n = Math.sqrt(s) || 1;
    const geoN = geo.map((v) => v / n);
    return [...geoN, ...vis];
  }

  function draw(result) {
    if (!ctx || !canvasEl) return;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    const lm = result.landmarks && result.landmarks[0];
    if (!lm || !lm.length) return;

    const W = canvasEl.width,
      H = canvasEl.height;

    const pairs = [
      [11, 12],
      [23, 24],
      [11, 23],
      [12, 24],
      [11, 13],
      [13, 15],
      [12, 14],
      [14, 16],
      [23, 25],
      [25, 27],
      [24, 26],
      [26, 28],
      [27, 29],
      [29, 31],
      [28, 30],
      [30, 32],
    ];

    if (showSkeleton) {
      ctx.lineWidth = 2;
      for (const [a, b] of pairs) {
        const A = lm[a],
          B = lm[b];
        if (!A || !B) continue;
        if ((A.visibility || 0) < 0.3 || (B.visibility || 0) < 0.3) continue;
        ctx.beginPath();
        ctx.moveTo(A.x * W, A.y * H);
        ctx.lineTo(B.x * W, B.y * H);
        ctx.stroke();
      }
    }

    if (showLandmarks) {
      ctx.lineWidth = 2;
      for (const k of lm) {
        if ((k.visibility || 0) < 0.3) continue;
        ctx.beginPath();
        ctx.arc(k.x * W, k.y * H, 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  async function init() {
    if (!browser) return;

    const mod = await import("@mediapipe/tasks-vision");
    PoseLandmarker = mod.PoseLandmarker;
    FilesetResolver = mod.FilesetResolver;

    const fileset = await FilesetResolver.forVisionTasks(`${modelUrl}/wasm`);
    const modelPath = `${modelUrl}/pose_landmarker_lite.task`;

    landmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: modelPath },
      runningMode: "VIDEO",
      numPoses: 1,
    });

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();

    const go = () => {
      syncCanvasToVideo();
      running = true;
      loop();
    };
    (videoEl.videoWidth || 0) === 0
      ? videoEl.addEventListener("loadedmetadata", go, { once: true })
      : go();
  }

  function loop() {
    if (!running || !landmarker || !videoEl) return;
    const ts = performance.now();
    const res = landmarker.detectForVideo(videoEl, ts);

    const descriptor = makePoseDescriptor(res);
    draw(res);
    dispatch("update", {
      descriptor,
      keypoints: (res.landmarks && res.landmarks[0]) || null,
    });

    timer = window.setTimeout(loop, intervalMs);
  }

  function stop() {
    running = false;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (videoEl && videoEl.srcObject) {
      videoEl.srcObject.getTracks().forEach((t) => t.stop());
      try {
        videoEl.srcObject = null;
      } catch {}
    }
    if (ctx && canvasEl) ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    landmarker = null;
  }

  onMount(init);
  onDestroy(stop);
</script>

<div class="wrap">
  <video bind:this={videoEl} playsinline muted></video>
  <canvas bind:this={canvasEl}></canvas>
</div>

<style>
  .wrap {
    position: relative;
    width: 100%;
    height: 100%;
  }
  video,
  canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  canvas {
    pointer-events: none;
  }
</style>
