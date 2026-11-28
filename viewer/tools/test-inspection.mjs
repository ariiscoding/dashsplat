import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { applyInspectionProjection, inspectionViewport, placeInspection, validateInspectionCamera } from "../src/camera/inspection.ts";

const metadata = () => ({ eye: [4, -8, 3], target: [1, 2, 1], up: [0, 0, 1], fov: 47 });
const vec = (values) => new THREE.Vector3().fromArray(values);
function nearVector(actual, expected, tolerance = 1e-9) {
  assert.ok(actual.distanceTo(expected) < tolerance,
    `vector error ${actual.distanceTo(expected)} exceeded ${tolerance}`);
}
function looksAt(camera, target, tolerance = 1e-9) {
  const expected = vec(target).sub(camera.position).normalize();
  nearVector(camera.getWorldDirection(new THREE.Vector3()), expected, tolerance);
}

test("absent inspection metadata stays absent; malformed metadata has no fallback", () => {
  assert.equal(validateInspectionCamera(null), null);
  assert.equal(validateInspectionCamera(undefined), null);
  for (const value of [false, 0, "inspect", [], {},
    { ...metadata(), eye: [1, 2] }, { ...metadata(), target: [1, 2, 3, 4] },
    { ...metadata(), up: undefined }, { ...metadata(), eye: [NaN, 0, 0] },
    { ...metadata(), target: [0, Infinity, 0] }, { ...metadata(), up: [0, 0, 0] },
    { ...metadata(), eye: [1, 2, 1] },
    { ...metadata(), eye: [1, 2, 3], up: [0, 0, 1] },
    { ...metadata(), fov: 0 }, { ...metadata(), fov: 180 },
    { ...metadata(), fov: "47" }, { ...metadata(), fov: NaN }]) {
    assert.throws(() => validateInspectionCamera(value));
  }
});

test("initial inspection pose matches metadata eye, target, up and vertical field of view", () => {
  const spec = validateInspectionCamera(metadata());
  const camera = new THREE.PerspectiveCamera(20, 1.5, 0.01, 1000);
  placeInspection(camera, spec, 0, 0, 1);
  nearVector(camera.position, vec(spec.eye));
  nearVector(camera.up, vec(spec.up).normalize());
  looksAt(camera, spec.target);
  assert.equal(camera.fov, 47);
  assert.equal(camera.aspect, 1.5);
});

test("arbitrary up vectors orient the view without mutating input metadata", () => {
  const raw = { eye: [4, 3, 2], target: [-1, 0, 0], up: [1, 2, 3], fov: 58 };
  const before = JSON.stringify(raw);
  for (const key of ["eye", "target", "up"]) Object.freeze(raw[key]);
  Object.freeze(raw);
  const spec = validateInspectionCamera(raw);
  const validatedBefore = JSON.stringify(spec);
  const camera = new THREE.PerspectiveCamera();
  placeInspection(camera, spec, 0, 0, 1);
  nearVector(camera.position, vec(raw.eye));
  nearVector(camera.up, vec(raw.up).normalize());
  looksAt(camera, raw.target);
  placeInspection(camera, spec, 0.8, -0.3, 0.75);
  looksAt(camera, raw.target);
  assert.equal(JSON.stringify(raw), before);
  assert.equal(JSON.stringify(spec), validatedBefore);
});

test("inspection orbit holds the pivot and radius while zoom scales radius", () => {
  const spec = validateInspectionCamera(metadata());
  const target = vec(spec.target);
  const radius = vec(spec.eye).distanceTo(target);
  const camera = new THREE.PerspectiveCamera();
  for (const [azimuth, elevation, zoom] of [[0.7, 0, 1], [-1.3, 0.4, 1], [2.1, -0.3, 0.5], [0, 0, 2]]) {
    placeInspection(camera, spec, azimuth, elevation, zoom);
    assert.ok(Math.abs(camera.position.distanceTo(target) - radius * zoom) < 1e-9);
    looksAt(camera, spec.target);
    const recoveredPivot = camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(radius * zoom).add(camera.position);
    nearVector(recoveredPivot, target);
  }
});

test("extreme elevation stays finite and away from the orbit poles", () => {
  const spec = validateInspectionCamera(metadata());
  const radius = vec(spec.eye).distanceTo(vec(spec.target));
  const camera = new THREE.PerspectiveCamera();
  for (const elevation of [-1e6, 1e6]) {
    placeInspection(camera, spec, 0.2, elevation, 1);
    assert.ok([...camera.position.toArray(), ...camera.quaternion.toArray()].every(Number.isFinite));
    assert.ok(Math.abs(camera.position.distanceTo(vec(spec.target)) - radius) < 1e-9);
    const direction = camera.getWorldDirection(new THREE.Vector3());
    assert.ok(Math.abs(direction.dot(camera.up)) < 1 - 1e-8);
    looksAt(camera, spec.target);
  }
});

test("nonfinite orbit offsets and nonpositive zoom are rejected", () => {
  const spec = validateInspectionCamera(metadata());
  const camera = new THREE.PerspectiveCamera();
  for (const [azimuth, elevation, zoom] of [[NaN, 0, 1], [Infinity, 0, 1], [0, NaN, 1],
    [0, -Infinity, 1], [0, 0, NaN], [0, 0, Infinity], [0, 0, 0], [0, 0, -1]]) {
    assert.throws(() => placeInspection(camera, spec, azimuth, elevation, zoom));
  }
});

test("positive extreme zoom is bounded without moving the orbit pivot", () => {
  const spec = validateInspectionCamera(metadata());
  const radius = vec(spec.eye).distanceTo(vec(spec.target));
  const camera = new THREE.PerspectiveCamera();
  for (const [zoom, bounded] of [[1e-300, 0.1], [1e300, 4]]) {
    placeInspection(camera, spec, 0.3, 0.2, zoom);
    assert.ok(Math.abs(camera.position.distanceTo(vec(spec.target)) - radius * bounded) < 1e-9);
    looksAt(camera, spec.target);
  }
});

const projection = () => ({ width: 640, height: 400, fx: 510, fy: 530, cx: 231, cy: 187, near: 0.07, far: 300 });

test("optional pinhole metadata rejects invalid values without a centered fallback", () => {
  for (const p of [null, {}, { ...projection(), width: 0 }, { ...projection(), height: 2.5 },
    { ...projection(), fx: 0 }, { ...projection(), fy: -1 }, { ...projection(), cx: NaN },
    { ...projection(), cy: Infinity }, { ...projection(), near: 0 },
    { ...projection(), far: 0.07 }, { ...projection(), fx: Number.MIN_VALUE }]) {
    assert.throws(() => validateInspectionCamera({ ...metadata(), projection: p }));
  }
  for (const q of [null, [0, 0, 0], [0, 0, 0, 0], [0, NaN, 0, 1], [1e308, 1e308, 1e308, 1e308]]) {
    assert.throws(() => validateInspectionCamera({ ...metadata(), cameraQuaternion: q }));
  }
});

test("off-axis non-square pinhole projects to the declared image-edge coordinates", () => {
  const spec = validateInspectionCamera({ ...metadata(), projection: projection() });
  const camera = new THREE.PerspectiveCamera();
  placeInspection(camera, spec, 0, 0, 1);
  assert.equal(applyInspectionProjection(camera, spec), true);
  camera.updateMatrixWorld();
  const p = spec.projection;
  for (const [x, y, z] of [[0, 0, 1], [0.2, -0.1, 1.3], [-0.3, 0.4, 2.1]]) {
    const point = new THREE.Vector3(x, -y, -z).applyMatrix4(camera.matrixWorld).project(camera);
    assert.ok(Math.abs((point.x + 1) * p.width / 2 - (p.fx * x / z + p.cx)) < 1e-9);
    assert.ok(Math.abs((1 - point.y) * p.height / 2 - (p.fy * y / z + p.cy)) < 1e-9);
  }
  const identity = camera.projectionMatrix.clone().multiply(camera.projectionMatrixInverse);
  identity.elements.forEach((value, i) => assert.ok(Math.abs(value - (i % 5 === 0 ? 1 : 0)) < 1e-9));
  for (const [depth, expected] of [[p.near, -1], [p.far, 1]]) {
    const point = new THREE.Vector3(0, 0, -depth).applyMatrix4(camera.matrixWorld).project(camera);
    assert.ok(Math.abs(point.z - expected) < 1e-9);
  }
});

test("a huge finite quaternion normalizes without squared-length overflow", () => {
  const spec = validateInspectionCamera({ ...metadata(), cameraQuaternion: [1e300, 0, 0, 0] });
  assert.deepEqual(spec.cameraQuaternion, [1, 0, 0, 0]);
  const camera = new THREE.PerspectiveCamera();
  placeInspection(camera, spec, 0, 0, 1);
  assert.ok(Math.abs(camera.quaternion.length() - 1) < 1e-12);
  assert.ok(1 - Math.abs(camera.quaternion.x) < 1e-12);
});

test("declared optical orientation survives zero pose, horizontal orbit and zoom", () => {
  const raw = metadata(), look = new THREE.Matrix4().lookAt(vec(raw.eye), vec(raw.target), vec(raw.up));
  const quaternion = new THREE.Quaternion().setFromRotationMatrix(look)
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.02, -0.04, 0.03)));
  raw.cameraQuaternion = quaternion.toArray(); raw.projection = projection();
  const before = JSON.stringify(raw), spec = validateInspectionCamera(raw), camera = new THREE.PerspectiveCamera();
  for (const [angle, zoom] of [[0, 1], [0.09, 1], [0, 0.7], [-0.2, 1.4]]) {
    placeInspection(camera, spec, angle, 0, zoom);
    applyInspectionProjection(camera, spec);
    const rotation = new THREE.Quaternion().setFromAxisAngle(vec(raw.up).normalize(), angle);
    const expected = rotation.clone().multiply(quaternion);
    assert.ok(1 - Math.abs(expected.dot(camera.quaternion)) < 1e-12);
    const position = vec(raw.eye).sub(vec(raw.target)).applyQuaternion(rotation).multiplyScalar(zoom).add(vec(raw.target));
    nearVector(camera.position, position);
    assert.equal(camera.near, raw.projection.near);
    assert.equal(camera.far, raw.projection.far);
  }
  assert.equal(JSON.stringify(raw), before);
});

test("letterboxing retains the full source aspect on portrait and wide viewports", () => {
  const aspect = 640 / 400;
  for (const [width, height] of [[640, 400], [390, 844], [1400, 700]]) {
    const box = inspectionViewport(width, height, aspect);
    assert.ok(Math.abs(box.width / box.height - aspect) < 1e-12);
    assert.ok(box.width <= width && box.height <= height);
    assert.ok(box.left >= 0 && box.top >= 0);
    assert.ok(Math.abs(box.left * 2 + box.width - width) < 1e-9);
    assert.ok(Math.abs(box.top * 2 + box.height - height) < 1e-9);
  }
  assert.deepEqual(inspectionViewport(390, 844, null), { width: 390, height: 844, left: 0, top: 0 });
  for (const args of [[0, 400, aspect], [640, -1, aspect], [640, 400, NaN], [640, 400, 0]]) {
    assert.throws(() => inspectionViewport(...args));
  }
});
