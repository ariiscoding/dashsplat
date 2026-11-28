import * as THREE from "three";

/** Display-world coordinates. fov is the vertical field of view in degrees. */
export type InspectionCameraSpec = { eye: number[]; target: number[]; up: number[]; fov: number };

export function validateInspectionCamera(value: unknown): InspectionCameraSpec | null {
  if (value == null) return null;
  const spec = value as InspectionCameraSpec;
  const vector = (v: unknown): v is number[] => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (!vector(spec.eye) || !vector(spec.target) || !vector(spec.up) ||
      !Number.isFinite(spec.fov) || spec.fov <= 1 || spec.fov >= 175) {
    throw new Error("Inspection camera needs finite eye, target, up vectors and a vertical fov between 1 and 175 degrees");
  }
  const offset = new THREE.Vector3().fromArray(spec.eye).sub(new THREE.Vector3().fromArray(spec.target));
  const up = new THREE.Vector3().fromArray(spec.up);
  if (offset.length() < 1e-8 || up.length() < 1e-8 ||
      Math.abs(offset.clone().normalize().dot(up.clone().normalize())) > 0.9999) {
    throw new Error("Inspection camera needs distinct eye/target and an up vector independent of its viewing direction");
  }
  return { eye: [...spec.eye], target: [...spec.target], up: up.normalize().toArray(), fov: spec.fov };
}

/** Orbit about the metadata target using its up axis, independent of the drive. */
export function placeInspection(camera: THREE.PerspectiveCamera, spec: InspectionCameraSpec,
    azimuth: number, elevation: number, zoom: number) {
  if (![azimuth, elevation, zoom].every(Number.isFinite) || zoom <= 0) throw new Error("Inspection orbit must be finite with positive zoom");
  const target = new THREE.Vector3().fromArray(spec.target), up = new THREE.Vector3().fromArray(spec.up).normalize();
  const offset = new THREE.Vector3().fromArray(spec.eye).sub(target);
  const distance = offset.length(), vertical = offset.dot(up);
  const horizontal = offset.clone().addScaledVector(up, -vertical).normalize();
  const angle = THREE.MathUtils.clamp(Math.asin(vertical / distance) + elevation, -Math.PI / 2 + 0.01, Math.PI / 2 - 0.01);
  horizontal.applyAxisAngle(up, azimuth);
  const radius = distance * THREE.MathUtils.clamp(zoom, 0.1, 4);
  camera.position.copy(target).addScaledVector(horizontal, Math.cos(angle) * radius).addScaledVector(up, Math.sin(angle) * radius);
  camera.up.copy(up);
  camera.lookAt(target);
  camera.fov = spec.fov;
  return target;
}
