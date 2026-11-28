import * as THREE from "three";

/** Image-edge coordinates: the first pixel center is (0.5, 0.5). */
export type InspectionProjection = {
  width: number; height: number; fx: number; fy: number; cx: number; cy: number;
  near: number; far: number;
};
/** Display-world coordinates. Optional quaternion is camera-to-world [x,y,z,w]. */
export type InspectionCameraSpec = {
  eye: number[]; target: number[]; up: number[]; fov: number;
  cameraQuaternion?: number[];
  projection?: InspectionProjection;
};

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
  const result: InspectionCameraSpec = {
    eye: [...spec.eye], target: [...spec.target], up: up.normalize().toArray(), fov: spec.fov,
  };
  if (spec.cameraQuaternion !== undefined) {
    const q = spec.cameraQuaternion;
    if (!Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite) ||
        !Number.isFinite(Math.hypot(...q)) || Math.hypot(...q) < 1e-8) {
      throw new Error("Inspection camera quaternion needs four finite nonzero components");
    }
    // Math.hypot scales its inputs; Quaternion.normalize() squares them and
    // would overflow for an otherwise finite large quaternion.
    const length = Math.hypot(...q);
    result.cameraQuaternion = q.map((component) => component / length);
  }
  if (spec.projection !== undefined) {
    const p = spec.projection;
    if (!p || ![p.width, p.height, p.fx, p.fy, p.cx, p.cy, p.near, p.far].every(Number.isFinite) ||
        !Number.isSafeInteger(p.width) || !Number.isSafeInteger(p.height) ||
        p.width <= 0 || p.height <= 0 || p.fx <= 0 || p.fy <= 0 || p.near <= 0 || p.far <= p.near) {
      throw new Error("Inspection projection needs positive image dimensions, focal lengths and ordered clipping planes");
    }
    result.projection = { width: p.width, height: p.height, fx: p.fx, fy: p.fy,
      cx: p.cx, cy: p.cy, near: p.near, far: p.far };
    const camera = new THREE.PerspectiveCamera();
    applyInspectionProjection(camera, result);
    if (!camera.projectionMatrix.elements.every(Number.isFinite) ||
        !camera.projectionMatrixInverse.elements.every(Number.isFinite) ||
        !Number.isFinite(camera.projectionMatrix.determinant()) || camera.projectionMatrix.determinant() === 0) {
      throw new Error("Inspection projection must be finite and invertible");
    }
  }
  return result;
}

/** Preserve the complete source frame instead of cropping or stretching it on resize. */
export function inspectionViewport(width: number, height: number, aspect: number | null) {
  if (![width, height].every(Number.isFinite) || width <= 0 || height <= 0 ||
      (aspect !== null && (!Number.isFinite(aspect) || aspect <= 0))) {
    throw new Error("Inspection viewport needs positive finite dimensions");
  }
  if (aspect === null) return { width, height, left: 0, top: 0 };
  const w = Math.min(width, height * aspect), h = w / aspect;
  return { width: w, height: h, left: (width - w) / 2, top: (height - h) / 2 };
}

/** Apply the declared pinhole frustum after any ordinary camera projection update. */
export function applyInspectionProjection(camera: THREE.PerspectiveCamera, spec: InspectionCameraSpec | null) {
  const p = spec?.projection;
  if (!p) return false;
  camera.aspect = p.width / p.height;
  camera.near = p.near;
  camera.far = p.far;
  camera.projectionMatrix.makePerspective(-p.cx * p.near / p.fx, (p.width - p.cx) * p.near / p.fx,
    p.cy * p.near / p.fy, -(p.height - p.cy) * p.near / p.fy, p.near, p.far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  return true;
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
  if (spec.cameraQuaternion) {
    // Keep the declared optical axis relative to the pivot-facing camera. This
    // retains an off-axis source view while orbiting the same target and up axis.
    const baseLook = new THREE.Matrix4().lookAt(new THREE.Vector3().fromArray(spec.eye), target, up);
    const offset = new THREE.Quaternion().setFromRotationMatrix(baseLook).invert()
      .multiply(new THREE.Quaternion().fromArray(spec.cameraQuaternion));
    camera.quaternion.multiply(offset);
  }
  camera.fov = spec.fov;
  return target;
}
