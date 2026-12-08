// Downloads the MediaPipe Holistic model into public/ when it is missing (fresh clones and
// Vercel builds). It is 14 MB and published by Google, so it is fetched instead of committed.
import { existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";

const URL_ =
  "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task";
const dir = new URL("../public/mediapipe/", import.meta.url);
const file = new URL("holistic_landmarker.task", dir);

if (existsSync(file) && statSync(file).size > 1_000_000) {
  console.log("MediaPipe model present");
} else {
  mkdirSync(dir, { recursive: true });
  const r = await fetch(URL_);
  if (!r.ok) throw new Error(`MediaPipe model download failed: HTTP ${r.status}`);
  const bytes = Buffer.from(await r.arrayBuffer());
  writeFileSync(file, bytes);
  console.log(`downloaded MediaPipe model (${(bytes.length / 1e6).toFixed(1)} MB)`);
}

const model = new URL("../public/models/ase/signs.onnx", import.meta.url);
if (!existsSync(model)) console.warn("warning: public/models/ase/signs.onnx is missing; sign recognition will be off");
