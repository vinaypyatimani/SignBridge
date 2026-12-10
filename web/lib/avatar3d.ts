// The realistic signing avatar: a rigged 3D person (Microsoft Rocketbox, MIT licence, see
// public/avatar/LICENSE.txt) driven by the same frames as the 2D avatar in lib/avatar.ts.
//
// Each frame is retargeted onto the skeleton: wrists are placed relative to the mouth, a
// two-bone solve finds the elbows, and every arm, hand and finger bone is turned so its
// direction (and a second reference direction against twisting) matches the landmarks.
// Brows, mouth and head roll come from the face points; blinking, breathing, small head
// motion and gaze are added on top unless the viewer prefers reduced motion.
import * as THREE from "three";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { SPEC } from "./preprocess";
import { cross, faceOf, liftHand, solveElbow, sub, unit, world, wristDepth, type V3 } from "./pose3d";

type Frame = number[][];
const G = SPEC.groups;

const BASE = "/avatar/";
const MODEL = "signer.fbx";
// Material name in the model → colour map and normal map in public/avatar.
const MATERIALS: Record<string, { map: string; normal?: string; roughness: number; cutout?: boolean }> = {
  m006_body: { map: "m006_body_color.jpg", normal: "m006_body_normal.jpg", roughness: 0.78 },
  m006_head: { map: "m006_head_color.jpg", normal: "m006_head_normal.jpg", roughness: 0.6 },
  m006_opacity: { map: "m006_opacity_color.webp", roughness: 0.7, cutout: true }, // hair, lashes, brows
};
// Blendshapes the avatar uses; the rest are dropped at load to save GPU memory.
const MORPHS = {
  blinkL: "AK_09_EyeBlinkLeft", blinkR: "AK_10_EyeBlinkRight",
  browInnerUp: "AK_03_BrowInnerUp", browOuterUpL: "AK_04_BrowOuterUpLeft", browOuterUpR: "AK_05_BrowOuterUpRight",
  browDownL: "AK_01_BrowDownLeft", browDownR: "AK_02_BrowDownRight",
  jawOpen: "AK_25_JawOpen", smileL: "AK_44_MouthSmileLeft", smileR: "AK_45_MouthSmileRight",
  squintL: "AK_19_EyeSquintLeft", squintR: "AK_20_EyeSquintRight",
} as const;
type Morph = keyof typeof MORPHS;

const FINGERS: [string[], number[]][] = [ // bone suffixes (Rocketbox) and MediaPipe hand points
  [["Finger0", "Finger01", "Finger02"], [1, 2, 3, 4]],
  [["Finger1", "Finger11", "Finger12"], [5, 6, 7, 8]],
  [["Finger2", "Finger21", "Finger22"], [9, 10, 11, 12]],
  [["Finger3", "Finger31", "Finger32"], [13, 14, 15, 16]],
  [["Finger4", "Finger41", "Finger42"], [17, 18, 19, 20]],
];
// The body's right arm is the library's `right_hand` (the signing hand) and appears on the image left.
const ARMS = [
  { side: 1 as const, prefix: "Bip01_R_", hand: G.right_hand, elbow: G.pose[3] },
  { side: -1 as const, prefix: "Bip01_L_", hand: G.left_hand, elbow: G.pose[2] },
];

const BODY_FRONT = 5; // cm in front of the spine where wrist depth is measured from
const FRIENDLY_SMILE = 0.38; // resting smile weight (0 neutral, ~0.6 broad grin)
const FOV = 26;

const v3 = (a: V3) => new THREE.Vector3(a[0], a[1], a[2]);
const arr = (v: THREE.Vector3): V3 => [v.x, v.y, v.z];
const smooth = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

/** Rotation taking the frame (primary, secondary) of the rest pose to that of the target. */
const basis = (() => {
  const m = new THREE.Matrix4();
  return (primary: V3, secondary: V3, out = new THREE.Quaternion()) => {
    const x = unit(primary);
    const d = secondary[0] * x[0] + secondary[1] * x[1] + secondary[2] * x[2];
    let y = unit([secondary[0] - x[0] * d, secondary[1] - x[1] * d, secondary[2] - x[2] * d], [0, 0, 0]);
    if (y[0] === 0 && y[1] === 0 && y[2] === 0) y = unit(cross(x, Math.abs(x[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
    const z = cross(x, y);
    m.makeBasis(v3(x), v3(y), v3(z));
    return out.setFromRotationMatrix(m);
  };
})();

/** The part of `q` that turns about `axis` (unit). */
function twistOf(q: THREE.Quaternion, axis: THREE.Vector3): THREE.Quaternion {
  const d = q.x * axis.x + q.y * axis.y + q.z * axis.z;
  const t = new THREE.Quaternion(axis.x * d, axis.y * d, axis.z * d, q.w);
  return t.lengthSq() < 1e-12 ? new THREE.Quaternion() : t.normalize();
}

type Rest = { local: THREE.Quaternion; world: THREE.Quaternion; pos: THREE.Vector3 };

export type PoseOptions = { motion: boolean; spelling: boolean };

export class Avatar3D {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 4 / 3, 10, 1000);
  private bones = new Map<string, THREE.Bone>();
  private rest = new Map<string, Rest>();
  private face: THREE.SkinnedMesh | null = null;
  private morph = new Map<Morph, number>();
  private size = [0, 0];
  private K = 42; // model shoulder width, cm: one library unit
  private mouthY = 161;
  private lens: Record<string, [number, number]> = {};
  private gaze = { next: 0, x: 0, y: 0 };
  private disposed = false;

  private constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.setClearColor(0x000000, 0);
  }

  /** Loads the avatar; rejects when WebGL or the model is unavailable (the caller keeps the 2D avatar). */
  static async create(canvas: HTMLCanvasElement): Promise<Avatar3D> {
    const a = new Avatar3D(canvas);
    try {
      await a.load();
      return a;
    } catch (e) {
      a.dispose();
      throw e;
    }
  }

  private async load() {
    const manager = new THREE.LoadingManager();
    // The model names its original TGA textures; ours are web copies, applied below.
    manager.addHandler(/\.tga$/i, new (class extends THREE.Loader<THREE.Texture> {
      load() { return new THREE.Texture(); }
    })(manager));
    const textures = new THREE.TextureLoader();
    const tex = (file: string, colour: boolean) => textures.loadAsync(BASE + file).then((t) => {
      t.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
      return t;
    });
    const [model, ...maps] = await Promise.all([
      new FBXLoader(manager).loadAsync(BASE + MODEL),
      ...Object.values(MATERIALS).flatMap((m) => [tex(m.map, true), m.normal ? tex(m.normal, false) : Promise.resolve(null)]),
    ]) as [THREE.Group, ...(THREE.Texture | null)[]];
    if (this.disposed) return;

    const mats = new Map<string, THREE.Material>();
    Object.entries(MATERIALS).forEach(([name, m], i) => {
      const map = maps[2 * i]!, normalMap = maps[2 * i + 1];
      mats.set(name, new THREE.MeshStandardMaterial({
        name, map, normalMap: normalMap ?? null, roughness: m.roughness, metalness: 0,
        ...(m.cutout ? { alphaTest: 0.4, alphaToCoverage: true, side: THREE.DoubleSide } : {}),
      }));
    });
    model.traverse((o) => {
      if ((o as THREE.Bone).isBone) this.bones.set(o.name, o as THREE.Bone);
      const mesh = o as THREE.SkinnedMesh;
      if (!mesh.isMesh) return;
      const swap = (m: THREE.Material) => { const r = mats.get(m.name) ?? m; if (r !== m) m.dispose(); return r; };
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(swap) : swap(mesh.material);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false; // arms move far from the bind pose's bounds
      if (mesh.morphTargetDictionary) { this.keepMorphs(mesh); this.face = mesh; }
    });
    for (const name of ["Bip01_Spine1", "Bip01_Spine2", "Bip01_Neck", "Bip01_Head", "Bip01_R_UpperArm", "Bip01_L_UpperArm"])
      if (!this.bones.has(name)) throw new Error(`avatar model lacks bone ${name}`);
    this.scene.add(model);
    model.updateMatrixWorld(true);
    for (const [name, b] of this.bones)
      this.rest.set(name, { local: b.quaternion.clone(), world: b.getWorldQuaternion(new THREE.Quaternion()), pos: b.getWorldPosition(new THREE.Vector3()) });

    const P = (n: string) => this.rest.get(n)!.pos;
    this.K = P("Bip01_R_UpperArm").distanceTo(P("Bip01_L_UpperArm"));
    this.mouthY = this.bones.has("Bip01_MUpperLip") ? (P("Bip01_MUpperLip").y + P("Bip01_MBottomLip").y) / 2 : P("Bip01_Head").y + 3;
    for (const { prefix } of ARMS)
      this.lens[prefix] = [P(prefix + "UpperArm").distanceTo(P(prefix + "Forearm")), P(prefix + "Forearm").distanceTo(P(prefix + "Hand"))];

    this.light();
  }

  /** Keep only the blendshapes in MORPHS; a full set would take over 100 MB of GPU memory. */
  private keepMorphs(mesh: THREE.SkinnedMesh) {
    const dict = mesh.morphTargetDictionary!, g = mesh.geometry;
    const wanted = Object.values(MORPHS) as string[];
    const idx: number[] = [], names: string[] = [];
    for (const [name, i] of Object.entries(dict)) {
      const short = name.split(".").pop()!;
      if (wanted.includes(short)) { idx.push(i); names.push(short); }
    }
    const attrs = g.morphAttributes as Record<string, THREE.BufferAttribute[]>;
    for (const key of Object.keys(attrs)) attrs[key] = idx.map((i) => attrs[key][i]);
    mesh.morphTargetDictionary = Object.fromEntries(names.map((n, i) => [n, i]));
    mesh.morphTargetInfluences = names.map(() => 0);
    for (const [k, n] of Object.entries(MORPHS)) { const i = names.indexOf(n); if (i >= 0) this.morph.set(k as Morph, i); }
  }

  private light() {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.45;
    pmrem.dispose();
    const key = new THREE.DirectionalLight(0xfff1e4, 2.4);
    key.position.set(-70, 230, 190);
    key.target.position.set(0, 135, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -60, right: 60, top: 70, bottom: -60, near: 50, far: 500 });
    key.shadow.camera.updateProjectionMatrix();
    key.shadow.normalBias = 0.6;
    key.shadow.radius = 4;
    const fill = new THREE.DirectionalLight(0xdfe8ff, 0.7);
    fill.position.set(140, 150, 120);
    const rim = new THREE.DirectionalLight(0xffffff, 1.3);
    rim.position.set(40, 220, -180);
    this.scene.add(key, key.target, fill, rim, new THREE.HemisphereLight(0xffffff, 0x6b5d55, 0.55));
  }

  /** Match the drawing buffer to the canvas's size on screen and keep head to waist in view. */
  private fit() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h || (w === this.size[0] && h === this.size[1])) return;
    this.size = [w, h];
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.setSize(w, h, false);
    const aspect = w / h, t = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    const viewH = 100, viewW = 112; // cm: above the crown to below the waist, both elbows out
    const d = Math.max(viewH / (2 * t), viewW / (2 * t * aspect));
    const cy = this.mouthY - 19;
    this.camera.aspect = aspect;
    this.camera.position.set(0, cy + 6, d);
    this.camera.lookAt(0, cy, 0);
    this.camera.updateProjectionMatrix();
  }

  private bone(name: string) { return this.bones.get(name); }

  /** Give a bone this world rotation (its parent must already be posed). */
  private setWorld(b: THREE.Bone, q: THREE.Quaternion) {
    const parent = b.parent!.getWorldQuaternion(new THREE.Quaternion());
    b.quaternion.copy(parent.invert().multiply(q));
  }

  /** Turn a bone about a world axis, on top of its current pose. */
  private turnWorld(b: THREE.Bone | undefined, axis: THREE.Vector3, angle: number) {
    if (!b || !angle) return;
    const q = b.getWorldQuaternion(new THREE.Quaternion());
    this.setWorld(b, new THREE.Quaternion().setFromAxisAngle(axis, angle).multiply(q));
  }

  /** The world rotation that turns a bone from its rest frame to the target frame. */
  private aim(name: string, restPrimary: V3, restSecondary: V3, primary: V3, secondary: V3): THREE.Quaternion {
    const r = basis(restPrimary, restSecondary).invert();
    return basis(primary, secondary).multiply(r).multiply(this.rest.get(name)!.world);
  }

  private restDir(a: string, b: string): V3 { return arr(this.rest.get(b)!.pos.clone().sub(this.rest.get(a)!.pos)); }

  render(f: Frame, now: number, opts: PoseOptions) {
    if (this.disposed) return;
    this.fit();
    for (const [name, r] of this.rest) this.bones.get(name)!.quaternion.copy(r.local);
    const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
    const t = now / 1000, m = opts.motion ? 1 : 0;

    // Torso: lean with the shoulder line, and breathe.
    const sh = sub(world(f[G.pose[0]]), world(f[G.pose[1]]));
    this.turnWorld(this.bone("Bip01_Spine2"), Z, THREE.MathUtils.clamp(Math.atan2(sh[1], sh[0]) * 0.7, -0.12, 0.12));
    this.turnWorld(this.bone("Bip01_Spine1"), X, m * 0.012 * Math.sin(t * 2 * Math.PI / 4.2));
    this.turnWorld(this.bone("Bip01_Spine"), Z, m * 0.008 * Math.sin(t * 2 * Math.PI / 9.5));

    // Head: roll from the face, small drifting motion, and a slight nod with each new sign.
    const face = faceOf(f);
    const head = this.bone("Bip01_Head"), neck = this.bone("Bip01_Neck");
    this.turnWorld(neck, Z, -face.roll * 0.4);
    this.turnWorld(head, Z, -face.roll * 0.6 + m * 0.015 * Math.sin(t * 0.7 + 1));
    this.turnWorld(head, Y, m * (0.03 * Math.sin(t * 0.43) + 0.015 * Math.sin(t * 1.3)));
    this.turnWorld(head, X, m * 0.02 * Math.sin(t * 0.51 + 2) - face.brows * 0.04);

    // Arms: wrists relative to the mouth, elbows from a two-bone solve towards the recorded elbow.
    const lips = G.lips.slice(0, 20).reduce((a, i) => [a[0] + f[i][0] / 20, a[1] + f[i][1] / 20], [0, 0]);
    const place = (p: readonly number[], depth: number): V3 =>
      [p[0] * this.K, this.mouthY - (p[1] - lips[1]) * this.K, BODY_FRONT + depth * this.K];
    let gazeAt: V3 | null = null;
    for (const arm of ARMS) {
      const P = arm.prefix, ua = this.bone(P + "UpperArm")!, fa = this.bone(P + "Forearm")!, hand = this.bone(P + "Hand")!;
      const [U, F] = this.lens[P];
      const s = arr(ua.getWorldPosition(new THREE.Vector3()));
      const wristLib = f[arm.hand[0]];
      const target = place(wristLib, wristDepth(wristLib[1]));
      const elbowLib = f[arm.elbow];
      const pole: V3 = [elbowLib[0] * this.K + arm.side * -0.35 * this.K, s[1] - 0.6 * this.K, -0.05 * this.K];
      const { elbow, wrist } = solveElbow(s, target, U, F, pole);
      if (arm.side === 1) gazeAt = wrist;

      const upper = sub(elbow, s), fore = sub(wrist, elbow);
      const bend = unit(cross(upper, fore), unit(cross(upper, [0, 0, 1])));
      const rUpper = this.restDir(P + "UpperArm", P + "Forearm"), rFore = this.restDir(P + "Forearm", P + "Hand");
      const rBend = unit(cross(rUpper, rFore), unit(cross(rUpper, [0, 0, 1])));
      this.setWorld(ua, this.aim(P + "UpperArm", rUpper, rBend, upper, bend));
      this.setWorld(fa, this.aim(P + "Forearm", rFore, rBend, fore, bend));

      // Hand: knuckle direction and the line across the knuckles.
      const pts = liftHand(arm.hand.map((i) => f[i]), arm.side);
      const along = pts[9], across = sub(pts[5], pts[17]);
      const palm = cross(across, along);
      const rAlong = this.restDir(P + "Hand", P + "Finger2"), rAcross = this.restDir(P + "Finger4", P + "Finger1");
      const rPalm = cross(rAcross, rAlong);
      const handQ = this.aim(P + "Hand", rAlong, rAcross, along, across);
      // Share the forearm's roll between forearm and wrist so the wrist does not wring.
      const faQ = fa.getWorldQuaternion(new THREE.Quaternion());
      const local = faQ.clone().invert().multiply(handQ);
      const twist = twistOf(local, hand.position.clone().normalize());
      this.setWorld(fa, faQ.multiply(new THREE.Quaternion().slerp(twist, 0.6)));
      this.setWorld(hand, handQ);

      for (const [names, lm] of FINGERS) {
        const thumb = names[0] === "Finger0";
        names.forEach((n, j) => {
          const b = this.bone(P + n);
          if (!b) return;
          const rDir = j + 1 < names.length ? this.restDir(P + n, P + names[j + 1]) : this.restDir(P + names[j - 1], P + n);
          const dir = sub(pts[lm[j + 1]], pts[lm[j]]);
          this.setWorld(b, thumb ? this.aim(P + n, rDir, rPalm, dir, palm) : this.aim(P + n, rDir, rAcross, dir, across));
        });
      }
    }

    // Eyes: on the viewer, glancing at the hand while fingerspelling, with small saccades.
    if (m && now > this.gaze.next) {
      this.gaze = { next: now + 900 + Math.random() * 2200, x: (Math.random() - 0.5) * 4, y: (Math.random() - 0.5) * 2.5 };
    }
    const viewer = this.camera.position.clone().add(new THREE.Vector3(this.gaze.x * m, this.gaze.y * m, 0));
    const look = opts.spelling && gazeAt ? viewer.lerp(v3(gazeAt), 0.3) : viewer;
    for (const e of ["Bip01_REye", "Bip01_LEye"]) {
      const b = this.bone(e);
      if (!b) continue;
      const dir = look.clone().sub(b.getWorldPosition(new THREE.Vector3())).normalize();
      const turn = new THREE.Quaternion().setFromUnitVectors(Z, dir);
      const limit = THREE.MathUtils.degToRad(22), angle = 2 * Math.acos(Math.min(1, Math.abs(turn.w)));
      if (angle > limit) turn.slerp(new THREE.Quaternion(), 1 - limit / angle);
      this.setWorld(b, turn.multiply(this.rest.get(e)!.world));
    }

    // Face: brows carry grammar (raised for yes/no questions, furrowed for wh-questions).
    const phase = now % 4300;
    const blink = m && phase < 160 ? Math.sin((phase / 160) * Math.PI) : 0;
    const up = smooth(face.brows), down = smooth(-face.brows);
    // A friendly resting face: a soft smile with a hint of cheek raise ("smiling eyes"). It eases
    // off for furrowed brows (wh-questions) and while the mouth is open, so grammar still reads.
    const warm = FRIENDLY_SMILE * (1 - 0.7 * down) * (1 - 0.5 * face.mouth);
    this.setMorphs({
      blinkL: blink, blinkR: blink,
      browInnerUp: up * 0.9, browOuterUpL: up * 0.7, browOuterUpR: up * 0.7,
      browDownL: down * 0.8, browDownR: down * 0.8,
      squintL: down * 0.3 + warm * 0.3, squintR: down * 0.3 + warm * 0.3,
      jawOpen: face.mouth * 0.45, smileL: warm, smileR: warm * 0.94, // a touch of asymmetry looks less posed
    });

    this.renderer.render(this.scene, this.camera);
  }

  private setMorphs(w: Partial<Record<Morph, number>>) {
    const inf = this.face?.morphTargetInfluences;
    if (!inf) return;
    for (const [k, v] of Object.entries(w)) { const i = this.morph.get(k as Morph); if (i !== undefined) inf[i] = v; }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry.dispose();
      for (const mat of ([] as THREE.Material[]).concat(mesh.material)) {
        for (const v of Object.values(mat)) if (v instanceof THREE.Texture) v.dispose();
        mat.dispose();
      }
    });
    this.scene.environment?.dispose();
    this.renderer.dispose();
  }
}
