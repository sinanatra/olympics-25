<script>
  import { onMount, onDestroy } from "svelte";
  import { fade } from "svelte/transition";
  import { base } from "$app/paths";
  import Pose from "$lib/components/Pose.svelte";

  let dataset = [];
  let liveDesc = null;
  let ranked = [];

  let minSim = 0.9999;
  let topN = 1;

  let current = 0;
  let shown = null;
  let timer = null;
  let imageIntervalMs = 5000;

  async function loadCsv(p = `${base}/poses.csv`) {
    const r = await fetch(p);
    return r.text();
  }
  function splitCsvLine(l) {
    let out = [],
      cell = "",
      q = false;
    for (let i = 0; i < l.length; i++) {
      const ch = l[i];
      if (ch === '"') {
        if (q && l[i + 1] === '"') {
          cell += '"';
          i++;
        } else q = !q;
      } else if (ch === "," && !q) {
        out.push(cell);
        cell = "";
      } else cell += ch;
    }
    out.push(cell);
    return out;
  }
  function parseCsv(t) {
    const lines = t.trim().split(/\r?\n/);
    const header = splitCsvLine(lines.shift());
    const idx = header
      .map((n, i) => (n === "file" ? null : i))
      .filter((i) => i != null);
    return lines.map((l) => {
      const cells = splitCsvLine(l);
      return { file: cells[0], desc: idx.map((i) => +cells[i] || 0) };
    });
  }
  function norm(v) {
    let s = 0;
    for (const x of v) s += x * x;
    return Math.sqrt(s) || 1;
  }
  function l2(v) {
    const n = norm(v);
    return v.map((x) => x / n);
  }
  function cos(a, b) {
    let d = 0;
    for (let i = 0; i < a.length; i++) d += a[i] * b[i];
    return d / (norm(a) * norm(b));
  }
  function rank() {
    if (!liveDesc) {
      ranked = [];
      shown = null;
      return;
    }
    const lv = l2(liveDesc);
    const scored = dataset
      .map((r) => ({ file: r.file, score: cos(lv, l2(r.desc)) }))
      .filter((s) => Number.isFinite(s.score))
      .sort((a, b) => b.score - a.score);
    const filt = scored.filter((s) => s.score >= minSim).slice(0, topN);
    ranked = filt.length ? filt : scored.slice(0, topN);
    current = 0;
    shown = ranked[0] ?? null;
    restart();
  }
  function onUpdate(e) {
    liveDesc = e.detail && e.detail.descriptor;
    rank();
  }
  function restart() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    if (ranked.length > 1) {
      timer = setInterval(() => {
        current = (current + 1) % ranked.length;
        shown = ranked[current];
      }, imageIntervalMs);
    }
  }

  onMount(async () => {
    dataset = parseCsv(await loadCsv());
    rank();
    restart();
  });
  onDestroy(() => timer && clearInterval(timer));
</script>

<section class="grid">
  <figure class="card live">
    <div class="media">
      <Pose
        on:update={onUpdate}
        intervalMs={150}
        showLandmarks={true}
        showSkeleton={true}
        modelUrl={`${base}/models`}
      />
    </div>
    <figcaption>{liveDesc}</figcaption>
  </figure>

  <div class="hero">
    {#if shown}
      {#key shown.file}
        <img
          src={`${base}/poses/${shown.file}`}
          alt={shown.file}
          in:fade={{ duration: 800 }}
          out:fade={{ duration: 800 }}
        />
      {/key}
    {/if}
    {#if shown}
      <div class="badge">{shown.file} • {shown.score.toFixed(3)}</div>
    {/if}
  </div>
</section>

<style>
  :global(html),
  :global(body) {
    padding: 0;
    margin: 0;
  }
  .grid {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 10px;
    align-items: start;
    background: black;
    color: yellow;
  }
  .card {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .media {
    height: 240px;
    position: relative;
  }
  .media :global(video),
  .media :global(canvas) {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  figure {
    padding: 0;
    margin: 0;
  }
  figcaption {
    padding: 5px;
    text-align: center;
  }
  .hero {
    position: relative;
    height: 100dvh;
    overflow: hidden;
  }
  .hero img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .badge {
    position: absolute;
    left: 10px;
    bottom: 10px;
  }
</style>
