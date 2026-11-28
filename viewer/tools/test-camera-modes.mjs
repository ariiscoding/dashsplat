import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { rolldown } from "rolldown";

// Bundle the real controller and its extensionless TS imports entirely in
// memory. This also handles TS parameter properties without browser or DOM use.
const bundle = await rolldown({
  input: fileURLToPath(new URL("../src/camera/controller.ts", import.meta.url)),
  platform: "browser",
});
let code;
try {
  const { output } = await bundle.generate({ format: "esm" });
  const chunks = output.filter((entry) => entry.type === "chunk");
  assert.equal(chunks.length, 1);
  code = chunks[0].code;
} finally {
  await bundle.close();
}
const { CameraController } = await import(`data:text/javascript;base64,${Buffer.from(code).toString("base64")}`);

const previousWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
const previousElement = Object.getOwnPropertyDescriptor(globalThis, "HTMLElement");
class Element extends EventTarget {
  tagName = "DIV";
  setPointerCapture() {}
}
globalThis.HTMLElement = Element;
after(() => {
  if (previousWindow) Object.defineProperty(globalThis, "window", previousWindow);
  else delete globalThis.window;
  if (previousElement) Object.defineProperty(globalThis, "HTMLElement", previousElement);
  else delete globalThis.HTMLElement;
});

function controller() {
  globalThis.window = Object.assign(new EventTarget(), { innerWidth: 960, innerHeight: 540 });
  return new CameraController(new Element());
}

const state = { t: 1, x: 12, y: -4, z: 1, yaw: 0.6, speed: 8 };
const chase = { x: 10, y: 20, z: 0.7, heading: -0.48, speed: 5 };
const inspection = { eye: [-3, 7, 4], target: [2, 0, 1], up: [0.3, 0.9, 0.2], fov: 43 };
const fwd = new THREE.Vector3(1, 0.2, -0.1).normalize();
const right = fwd.clone().cross(new THREE.Vector3(0, 0, 1)).normalize();
const down = fwd.clone().cross(right).normalize();
const cameras = [{ name: "synthetic", pos: [0.4, -0.2, 0.8],
  fwd: fwd.toArray(), right: right.toArray(), down: down.toArray(),
  hfovDeg: 85, vfovDeg: 55, aspect: 1.5 }];
const aspect = 16 / 9;
const update = (value) => value.update(0, state, cameras, aspect, chase);

function nearVector(actual, expected) {
  assert.ok(actual.distanceTo(expected) < 1e-9, `vector error ${actual.distanceTo(expected)}`);
}
function sameRotation(actual, expected) {
  assert.ok(1 - Math.abs(actual.dot(expected)) < 1e-10,
    `rotation disagreement ${1 - Math.abs(actual.dot(expected))}`);
}
function fresh(mode) {
  const value = controller();
  value.setMode(mode);
  update(value);
  return value;
}
function enterInspection(value) {
  value.setInspectionCamera(inspection);
  value.setMode("inspect");
  value.setOrbit(27, -11, 0.8);
  update(value);
  nearVector(value.camera.up, new THREE.Vector3().fromArray(inspection.up).normalize());
}
function sameCamera(actual, expected) {
  nearVector(actual.position, expected.position);
  nearVector(actual.up, expected.up);
  sameRotation(actual.quaternion, expected.quaternion);
  assert.equal(actual.fov, expected.fov);
  assert.equal(actual.near, expected.near);
}

test("inspection up does not leak into map, rig-camera or chase orientation", () => {
  for (const mode of ["map", "cams", "chase"]) {
    const value = controller();
    enterInspection(value);
    value.setMode(mode);
    update(value);
    sameCamera(value.camera, fresh(mode).camera);
  }
});

test("entering free mode preserves position and direction while restoring z-up", () => {
  const value = controller();
  enterInspection(value);
  const position = value.camera.position.clone();
  const direction = value.camera.getWorldDirection(new THREE.Vector3());
  const expected = new THREE.PerspectiveCamera();
  expected.position.copy(position);
  expected.up.set(0, 0, 1);
  expected.lookAt(position.clone().add(direction));
  value.setMode("free");
  update(value);
  nearVector(value.camera.position, position);
  nearVector(value.camera.getWorldDirection(new THREE.Vector3()), direction);
  nearVector(value.camera.up, new THREE.Vector3(0, 0, 1));
  sameRotation(value.camera.quaternion, expected.quaternion);
});

test("repeated inspection transitions have no orientation history or accumulated roll", () => {
  const value = controller();
  const expected = new Map(["map", "cams", "chase"].map((mode) => [mode, fresh(mode).camera]));
  for (let pass = 0; pass < 3; pass++) {
    for (const mode of ["map", "cams", "chase"]) {
      enterInspection(value);
      value.setMode(mode);
      update(value);
      sameCamera(value.camera, expected.get(mode));
      value.setMode("free");
      update(value);
      nearVector(value.camera.up, new THREE.Vector3(0, 0, 1));
    }
  }
});

test("inspection requested before metadata keeps chase until explicitly activated later", () => {
  const value = controller();
  const notifications = [];
  value.onModeChange = (mode) => notifications.push(mode);
  value.setMode("inspect");
  assert.equal(value.mode, "chase");
  assert.equal(value.hasInspection, false);
  assert.deepEqual(notifications, []);
  update(value);
  sameCamera(value.camera, fresh("chase").camera);
  value.setInspectionCamera(inspection);
  assert.equal(value.hasInspection, true);
  assert.equal(value.mode, "chase");
  value.setMode("inspect");
  update(value);
  assert.equal(value.mode, "inspect");
  assert.deepEqual(notifications, ["inspect"]);
  nearVector(value.camera.position, new THREE.Vector3().fromArray(inspection.eye));
});

test("absent inspection metadata preserves an existing chase orbit", () => {
  const value = controller();
  value.setOrbit(31, 8, 1.7);
  update(value);
  const orbit = value.orbit;
  const camera = value.camera.clone();
  value.setInspectionCamera(null);
  assert.deepEqual(value.orbit, orbit);
  assert.equal(value.mode, "chase");
  update(value);
  sameCamera(value.camera, camera);
});

test("removing active inspection returns to the ordinary chase pose", () => {
  const value = controller();
  enterInspection(value);
  const notifications = [];
  value.onModeChange = (mode) => notifications.push(mode);
  value.setInspectionCamera(null);
  assert.equal(value.mode, "chase");
  assert.equal(value.hasInspection, false);
  assert.deepEqual(value.orbit, { az: 0, el: 0, zoom: 1 });
  assert.deepEqual(notifications, ["chase"]);
  update(value);
  sameCamera(value.camera, fresh("chase").camera);
});
