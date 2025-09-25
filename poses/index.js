import fs from "node:fs/promises";
import path from "node:path";
import { glob } from "glob";
import puppeteer from "puppeteer";

const imagesDir = process.argv[2] || "../static/poses";
const outCsv = process.argv[3] || "../static/poses.csv";

const localModelPath = path.resolve(
  "../static/models/pose_landmarker_lite.task"
);
const wasmBase =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";

async function writeCsvHeader(filePath, dimCount) {
  const headers = [
    "file",
    ...Array.from({ length: dimCount }, (_, i) => `d${i}`),
  ];
  await fs.mkdir(path.dirname(filePath), { recursive: true }).catch(() => {});
  await fs.writeFile(filePath, headers.join(",") + "\n");
}
async function appendCsvRow(filePath, fileName, desc) {
  const line =
    [fileName, ...desc.map((v) => Number(v).toFixed(6))].join(",") + "\n";
  await fs.appendFile(filePath, line);
}

async function main() {
  const relFiles = await glob("**/*.{jpg,jpeg,png,webp}", {
    cwd: imagesDir,
    nodir: true,
  });
  if (relFiles.length === 0) {
    console.error(`No images found in ${imagesDir}`);
    process.exit(1);
  }
  console.log(`Found ${relFiles.length} image(s).`);

  const modelBuf = await fs.readFile(localModelPath);

  console.log(
    `Loaded model: ${localModelPath} (${(modelBuf.length / 1e6).toFixed(2)} MB)`
  );

  const browser = await puppeteer.launch({
    headless: "new",
    args: ["--no-sandbox", "--disable-setuid-sandbox"],
  });
  const page = await browser.newPage();

  await page.setContent(
    `<!doctype html><meta charset="utf-8"><title>Pretag</title>`
  );

  await page.exposeFunction("nodeLog", (msg) => console.log(msg));

  const initOk = await page.evaluate(
    async ({ wasmBase, modelBytes }) => {
      const { PoseLandmarker, FilesetResolver } = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest"
      );

      const modelU8 = new Uint8Array(modelBytes);
      const modelBlob = new Blob([modelU8], {
        type: "application/octet-stream",
      });
      const modelUrl = URL.createObjectURL(modelBlob);

      function dist(ax, ay, bx, by) {
        const dx = ax - bx,
          dy = ay - by;
        return Math.hypot(dx, dy) || 1e-6;
      }
      function makePoseDescriptor(result, W, H) {
        const lm = result.landmarks && result.landmarks[0];
        if (!lm || !lm.length) return null;
        const pts = lm.map((p) => ({
          x: p.x * W,
          y: p.y * H,
          v: (p.visibility ?? 0) >= 0.3 ? 1 : 0,
        }));
        const Lhip = pts[24],
          Rhip = pts[23],
          Lsh = pts[11],
          Rsh = pts[12];
        const pelvis =
          Lhip && Rhip
            ? { x: (Lhip.x + Rhip.x) / 2, y: (Lhip.y + Rhip.y) / 2 }
            : { x: pts[0].x, y: pts[0].y };
        let scale = Lsh && Rsh ? dist(Lsh.x, Lsh.y, Rsh.x, Rsh.y) : 0;
        if (!Number.isFinite(scale) || scale < 1e-3)
          scale = Lhip && Rhip ? dist(Lhip.x, Lhip.y, Rhip.x, Rhip.y) : 1;
        const kpCount = 33,
          geo = [],
          vis = [];
        for (let i = 0; i < kpCount; i++) {
          const p = pts[i];
          if (!p) {
            geo.push(0, 0);
            vis.push(0);
            continue;
          }
          const x = (p.x - pelvis.x) / scale,
            y = (p.y - pelvis.y) / scale;
          geo.push(Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0);
          vis.push(p.v);
        }
        let s = 0;
        for (const v of geo) s += v * v;
        const n = Math.sqrt(s) || 1;
        const geoN = geo.map((v) => v / n);
        return [...geoN, ...vis];
      }

      const fileset = await FilesetResolver.forVisionTasks(wasmBase);

      const landmarker = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelUrl },
        runningMode: "IMAGE",
        numPoses: 1,
      });
      window.__poseLandmarker = landmarker;
      window.__makePoseDescriptor = makePoseDescriptor;

      window.__processPose = async (bytes, fileName) => {
        try {
          const blob = new Blob([new Uint8Array(bytes)], {
            type: "application/octet-stream",
          });
          const url = URL.createObjectURL(blob);
          const img = new Image();
          img.src = url;
          await img.decode();
          let bmp;
          try {
            bmp = await createImageBitmap(img /*, { resizeWidth: 1280 }*/);
          } catch {
            bmp = img;
          }
          const W = bmp.width || img.naturalWidth,
            H = bmp.height || img.naturalHeight;
          const res = window.__poseLandmarker.detect(bmp);
          URL.revokeObjectURL(url);
          const desc = window.__makePoseDescriptor(res, W, H);
          await window.nodeLog?.(
            desc ? `✔ ${fileName}` : `✖ ${fileName} (no pose)`
          );
          return desc || null;
        } catch (e) {
          await window.nodeLog?.(`✖ ${fileName}: ${e?.message || e}`);
          return null;
        }
      };

      return true;
    },
    { wasmBase, modelBytes: Array.from(modelBuf) }
  );

  if (!initOk) {
    await browser.close();
    throw new Error("Failed to initialize landmarker in page.");
  }

  let wroteHeader = false;
  let dimCount = 0;
  let ok = 0,
    fail = 0;

  for (const rel of relFiles) {
    const abs = path.resolve(imagesDir, rel);
    const buf = await fs.readFile(abs);

    const desc = await page.evaluate(
      (bytes, name) => {
        return window.__processPose(new Uint8Array(bytes), name);
      },
      [...buf],
      path.basename(rel)
    );

    if (Array.isArray(desc) && desc.length > 0) {
      if (!wroteHeader) {
        dimCount = desc.length;
        await writeCsvHeader(outCsv, dimCount);
        wroteHeader = true;
      }
      await appendCsvRow(outCsv, path.basename(rel), desc);
      ok++;
    } else {
      fail++;
    }
  }

  await browser.close();
  console.log(`Done. ${ok} ok, ${fail} failed → ${outCsv}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
