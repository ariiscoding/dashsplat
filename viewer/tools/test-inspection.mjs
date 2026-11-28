import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { placeInspection, validateInspectionCamera } from "../src/camera/inspection.ts";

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
