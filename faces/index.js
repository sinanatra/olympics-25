import util from "util";
if (!util.isNullOrUndefined)
  util.isNullOrUndefined = (x) => x === null || x === undefined;

import * as tf from "@tensorflow/tfjs-node";
import * as faceapi from "@vladmandic/face-api";
import { Canvas, Image, ImageData, createCanvas, loadImage } from "canvas";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

faceapi.env.monkeyPatch({ Canvas, Image, ImageData, createCanvas });

const MODELS_DIR = path.resolve(__dirname, "models");
const IMAGES_DIR = path.resolve(__dirname, "../static/images");
const OUT_CSV = path.resolve(__dirname, "expressions.csv");

const exOrder = [
  "neutral",
  "happy",
  "sad",
  "angry",
  "fearful",
  "disgusted",
  "surprised",
];

function csvEscape(v) {
  const s = String(v ?? "");
  return s.includes(",") || s.includes('"') || s.includes("\n")
    ? `"${s.replace(/"/g, '""')}"`
    : s;
}

async function listImages(dir) {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files = [];
  for (const e of entries) {
    if (e.isFile()) {
      const ext = path.extname(e.name).toLowerCase();
      if ([".jpg", ".jpeg", ".png", ".webp", ".bmp"].includes(ext))
        files.push(path.join(dir, e.name));
    }
  }
  return files.sort();
}

async function loadModels() {
  await faceapi.nets.tinyFaceDetector.loadFromDisk(MODELS_DIR);
  await faceapi.nets.faceExpressionNet.loadFromDisk(MODELS_DIR);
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
    .withFaceExpressions();
  if (!det || !det.expressions)
    return {
      file: path.basename(fp),
      top: "",
      ...Object.fromEntries(exOrder.map((k) => [k, 0])),
    };
  const probs = det.expressions;
  let top = "";
  let topVal = -1;
  for (const [k, v] of Object.entries(probs))
    if (v > topVal) {
      topVal = v;
      top = k;
    }
  const row = { file: path.basename(fp), top };
  for (const k of exOrder) row[k] = Number(probs[k] ?? 0);
  return row;
}

async function main() {
  await loadModels();
  const files = await listImages(IMAGES_DIR);
  const header = ["file", "top", ...exOrder];
  const rows = [header.join(",")];
  for (const fp of files) {
    try {
      const r = await analyzeImage(fp);
      const cols = [r.file, r.top, ...exOrder.map((k) => r[k])];
      rows.push(cols.map(csvEscape).join(","));
    } catch {
      const cols = [path.basename(fp), "", ...exOrder.map(() => 0)];
      rows.push(cols.map(csvEscape).join(","));
    }
  }
  await fs.writeFile(OUT_CSV, rows.join("\n"), "utf8");
  console.log(`Wrote ${rows.length - 1} rows to ${OUT_CSV}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
