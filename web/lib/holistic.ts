// MediaPipe Holistic in the browser -> frames in the (543, 3) training layout.
// Frames go to the landmarker unmirrored; only the preview is mirrored, so
// "left hand" means the signer's left hand, as in the training data.
import type { HolisticLandmarker, HolisticLandmarkerResult, NormalizedLandmark } from "@mediapipe/tasks-vision";
import { maskToImage } from "./backgroundBlur";
import { N_HOLISTIC, SPEC, type HolisticFrame } from "./preprocess";

const WASM = "/mediapipe/wasm"; // copied from node_modules by scripts/sync-shared.mjs
const MODEL = "/mediapipe/holistic_landmarker.task";

export async function createHolistic(): Promise<HolisticLandmarker> {
  const { FilesetResolver, HolisticLandmarker } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const opts = { baseOptions: { modelAssetPath: MODEL, delegate: "GPU" as "GPU" | "CPU" }, runningMode: "VIDEO" as const,
    outputPoseSegmentationMasks: true }; // person mask for the background blur
  try {
    return await HolisticLandmarker.createFromOptions(fileset, opts);
  } catch {
    opts.baseOptions.delegate = "CPU";
    return HolisticLandmarker.createFromOptions(fileset, opts);
  }
}

function put(out: Float32Array, offset: number, pts: NormalizedLandmark[] | undefined, limit: number) {
  if (!pts) return;
  for (let i = 0; i < Math.min(limit, pts.length); i++) {
    out[(offset + i) * 3] = pts[i].x;
    out[(offset + i) * 3 + 1] = pts[i].y;
    out[(offset + i) * 3 + 2] = pts[i].z;
  }
}

export function toFrame(r: HolisticLandmarkerResult): HolisticFrame {
  const out = new Float32Array(N_HOLISTIC * 3).fill(NaN);
  put(out, SPEC.layout.face, r.faceLandmarks[0], 468); // drop the 10 iris points
  put(out, SPEC.layout.left_hand, r.leftHandLandmarks[0], 21);
  put(out, SPEC.layout.pose, r.poseLandmarks[0], 33);
  put(out, SPEC.layout.right_hand, r.rightHandLandmarks[0], 21);
  return out;
}

/** Landmarks for one video frame, plus the person mask when `withMask` (for the background blur). */
export function detect(lm: HolisticLandmarker, video: HTMLVideoElement, ts: number, withMask = false):
    { frame: HolisticFrame; mask: ImageData | null } | null {
  let out: { frame: HolisticFrame; mask: ImageData | null } | null = null;
  lm.detectForVideo(video, ts, (r) => {
    // The mask is only valid inside this callback, so it is copied here.
    const m = withMask ? r.poseSegmentationMasks?.[0] : undefined;
    out = { frame: toFrame(r), mask: m ? maskToImage(m) : null };
  });
  return out;
}
