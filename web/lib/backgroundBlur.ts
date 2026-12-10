// Video-call style background blur for the camera preview. The person mask comes from MediaPipe
// Holistic (the same pass that finds the landmarks), so no extra model runs. Only the preview is
// blurred: the landmarker still sees the original frames, so recognition is unaffected.
import type { MPMask } from "@mediapipe/tasks-vision";

const STEP = 4;        // the mask is sampled at 1/4 resolution; edges are smoothed when scaled up
const BLUR_PX = 18;    // background blur, in video pixels
const EDGE_PX = 3;     // feathering of the person's outline

/** Copies the person mask (confidence 0..1) into a small alpha image. Must be called inside the
 *  landmarker callback, while the mask is still valid. */
export function maskToImage(m: MPMask): ImageData {
  const src = m.getAsFloat32Array();
  const w = Math.ceil(m.width / STEP), h = Math.ceil(m.height / STEP);
  const img = new ImageData(w, h);
  for (let y = 0; y < h; y++) {
    const row = y * STEP * m.width;
    for (let x = 0; x < w; x++) img.data[(y * w + x) * 4 + 3] = src[row + x * STEP] * 255;
  }
  return img;
}

export class BackgroundBlur {
  private maskCanvas = document.createElement("canvas");
  private person = document.createElement("canvas");
  private mask: ImageData | null = null;

  /** Draws the blurred background with the sharp person on top. Until the first mask arrives
   *  the whole picture is blurred, so the room is never shown sharp by accident. */
  paint(out: HTMLCanvasElement, video: HTMLVideoElement, mask?: ImageData | null) {
    if (mask) this.mask = mask;
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) return;
    if (out.width !== w || out.height !== h) { out.width = w; out.height = h; }
    const ctx = out.getContext("2d")!;

    // Drawn slightly larger, so the blur does not pull dark edges in from outside the frame.
    const pad = BLUR_PX * 2;
    ctx.filter = `blur(${BLUR_PX}px)`;
    ctx.drawImage(video, -pad, -pad, w + 2 * pad, h + 2 * pad);
    ctx.filter = "none";
    if (!this.mask) return;

    const mc = this.maskCanvas;
    if (mc.width !== this.mask.width || mc.height !== this.mask.height) {
      mc.width = this.mask.width;
      mc.height = this.mask.height;
    }
    mc.getContext("2d")!.putImageData(this.mask, 0, 0);

    const p = this.person;
    if (p.width !== w || p.height !== h) { p.width = w; p.height = h; }
    const pc = p.getContext("2d")!;
    pc.globalCompositeOperation = "source-over";
    pc.clearRect(0, 0, w, h);
    pc.drawImage(video, 0, 0, w, h);
    pc.globalCompositeOperation = "destination-in";
    pc.filter = `blur(${EDGE_PX}px)`;
    pc.drawImage(mc, 0, 0, w, h);
    pc.filter = "none";
    pc.globalCompositeOperation = "source-over";
    ctx.drawImage(p, 0, 0);
  }

  reset() { this.mask = null; }
}
