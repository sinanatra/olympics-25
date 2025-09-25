<script>
  import { onMount, onDestroy, createEventDispatcher } from "svelte";
  import { browser } from "$app/environment";

  let faceapi = null;
  const dispatch = createEventDispatcher();

  export let modelUrl = "/models";
  export let inputSize = 224;
  export let scoreThreshold = 0.5;
  export let intervalMs = 200;
  export let showBox = false;
  export let showLandmarks = true;

  let videoEl, canvasEl;
  let running = false,
    timer = null;

  const mouth_idx = [...Array(20).keys()].map((i) => i + 48);
  const left_eye = 36,
    right_eye = 45;

  async function loadModels() {
    if (faceapi) return;
    faceapi = await import("face-api.js");
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(modelUrl),
      faceapi.nets.faceLandmark68TinyNet.loadFromUri(modelUrl),
    ]);
  }

  function syncCanvasToVideo() {
    if (!videoEl || !canvasEl) return;
    const w = videoEl.videoWidth || 640;
    const h = videoEl.videoHeight || 480;
    canvasEl.width = w;
    canvasEl.height = h;
  }

  async function start() {
    if (!browser) return;
    try {
      await loadModels();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
      if (!videoEl) return;
      videoEl.srcObject = stream;
      await videoEl.play();

      const go = () => {
        syncCanvasToVideo();
        beginLoop();
      };
      (videoEl.videoWidth || 0) === 0
        ? videoEl.addEventListener("loadedmetadata", go, { once: true })
        : go();
    } catch (e) {
      dispatch("error", { message: e?.message ?? String(e) });
    }
  }

  function beginLoop() {
    running = true;
    loop();
  }

  function makeMouthDescriptor(allPts) {
    const L = allPts[left_eye],
      R = allPts[right_eye];
    const dx = R.x - L.x,
      dy = R.y - L.y;
    const scale = Math.hypot(dx, dy) || 1;
    const angle = Math.atan2(dy, dx);
    const s = Math.sin(-angle),
      c = Math.cos(-angle);
    let cx = 0,
      cy = 0;
    for (const p of allPts) {
      cx += p.x;
      cy += p.y;
    }
    cx /= allPts.length;
    cy /= allPts.length;

    const v = new Array(40);
    let k = 0;
    for (const i of mouth_idx) {
      let x = allPts[i].x - cx;
      let y = allPts[i].y - cy;
      x /= scale;
      y /= scale;
      const xr = c * x - s * y;
      const yr = s * x + c * y;
      v[k++] = +xr.toFixed(6);
      v[k++] = +yr.toFixed(6);
    }
    return v;
  }

  async function loop() {
    if (!running || !faceapi || !videoEl) return;

    try {
      if (videoEl.readyState >= 2) {
        const opts = new faceapi.TinyFaceDetectorOptions({
          inputSize,
          scoreThreshold,
        });
        const det = await faceapi
          .detectSingleFace(videoEl, opts)
          .withFaceLandmarks(true);

        const ctx = canvasEl?.getContext("2d");
        if (ctx && canvasEl)
          ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

        if (det?.landmarks) {
          const dims = faceapi.matchDimensions(canvasEl, videoEl, true);
          const resized = faceapi.resizeResults(det, dims);
          const b = resized.detection.box;

          if (showBox && ctx) {
            ctx.lineWidth = 3;
            ctx.strokeStyle = "#00D1B2";
            ctx.shadowColor = "rgba(0,0,0,.35)";
            ctx.shadowBlur = 6;
            ctx.strokeRect(b.x, b.y, b.width, b.height);
          }
          if (showLandmarks) {
            faceapi.draw.drawFaceLandmarks(canvasEl, resized);
          }

          const pts = det.landmarks.positions.map((p) => ({ x: p.x, y: p.y }));
          const descriptor = makeMouthDescriptor(pts);
          dispatch("update", { descriptor, landmarks: pts });
        } else {
          dispatch("update", { descriptor: null, landmarks: null });
        }
      }
    } catch (e) {
      console.warn(e);
    } finally {
      if (running) timer = window.setTimeout(loop, intervalMs);
    }
  }

  function stop() {
    if (!browser) return;
    running = false;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (videoEl && "srcObject" in videoEl && videoEl.srcObject) {
      const stream = videoEl.srcObject;
      if (stream && typeof stream === "object" && "getTracks" in stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      try {
        videoEl.srcObject = null;
      } catch {}
    }
    const ctx = canvasEl?.getContext("2d");
    if (ctx && canvasEl) ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  }

  if (browser) {
    onMount(start);
    onDestroy(stop);
  }
</script>

<div>
  <video bind:this={videoEl} playsinline muted></video>
  <canvas bind:this={canvasEl}></canvas>
</div>

<style>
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
