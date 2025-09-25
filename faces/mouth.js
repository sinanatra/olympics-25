import util from "util";
if (!util.isNullOrUndefined)
  util.isNullOrUndefined = (x) => x === null || x === undefined;

import * as faceapi from "@vladmandic/face-api";
import { Canvas, Image, ImageData, createCanvas, loadImage } from "canvas";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

faceapi.env.monkeyPatch({ Canvas, Image, ImageData, createCanvas });

const MODELS_DIR = path.resolve(__dirname, "../static/models");
const IMAGES_DIR = path.resolve(__dirname, "../static/images");
const OUT_CSV = path.resolve(__dirname, "../static/mouth.csv");

const MOUTH_IDX = [...Array(20).keys()].map((i) => i + 48);
const LEFT_EYE = 36;
const RIGHT_EYE = 45;

function csvEscape(v) {
  const s = String(v ?? "");
  return s.includes(",") || s.includes('"') || s.includes("\n")
    ? `"${s.replace(/"/g, '""')}"`
    : s;
}

async function listImages(dir) {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const out = [];
  for (const e of entries) {
    if (!e.isFile()) continue;
    const ext = path.extname(e.name).toLowerCase();
    if ([".jpg", ".jpeg", ".png", ".webp", ".bmp"].includes(ext))
      out.push(path.join(dir, e.name));
  }
  out.sort();
  return out;
}

async function loadModels() {
  await faceapi.nets.tinyFaceDetector.loadFromDisk(MODELS_DIR);
  await faceapi.nets.faceLandmark68TinyNet.loadFromDisk(MODELS_DIR);
}

function makeMouthDescriptor(allPts) {
  const L = allPts[LEFT_EYE];
  const R = allPts[RIGHT_EYE];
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

  const mouth = MOUTH_IDX.map((i) => {
    let x = allPts[i].x - cx;
    let y = allPts[i].y - cy;

    x /= scale;
    y /= scale;

    const xr = c * x - s * y;
    const yr = s * x + c * y;
    return { x: xr, y: yr };
  });

  const vec = [];
  for (const p of mouth) {
    vec.push(+p.x.toFixed(6), +p.y.toFixed(6));
  }
  return vec;
}

async function analyzeImage(fp) {
  const img = await loadImage(fp);
  const canvas = createCanvas(img.width, img.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);

  const det = await faceapi
    .detectSingleFace(
      canvas,
      new faceapi.TinyFaceDetectorOptions({
        inputSize: 224,
        scoreThreshold: 0.5,
      })
    )
    .withFaceLandmarks(true);

  if (!det?.landmarks) return { file: path.basename(fp), desc: null };

  const pts = det.landmarks.positions.map((p) => ({ x: p.x, y: p.y }));
  const desc = makeMouthDescriptor(pts);
  return { file: path.basename(fp), desc };
}

async function main() {
  await loadModels();
  const files = await listImages(IMAGES_DIR);

  const header = ["file", ...Array.from({ length: 40 }, (_, i) => `d${i}`)];
  const rows = [header.join(",")];

  for (const fp of files) {
    try {
      const { file, desc } = await analyzeImage(fp);
      const cols = [file, ...(desc ?? Array(40).fill(0))];
      rows.push(cols.map(csvEscape).join(","));
      console.log(desc ? "ok:" : "no face:", file);
    } catch (e) {
      const file = path.basename(fp);
      rows.push([file, ...Array(40).fill(0)].map(csvEscape).join(","));
      console.warn("error:", file, e?.message);
    }
  }

  await fs.writeFile(OUT_CSV, rows.join("\n"), "utf8");
  console.log(`Wrote ${rows.length - 1} rows to ${OUT_CSV}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
