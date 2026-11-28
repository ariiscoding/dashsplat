import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

/** An estimated observed surface, in the same display coordinates as drive.json. */
export type SurfaceSpec = { file: string; format: "ply"; colorSpace: "srgb" };

export function surfaceUrl(spec: SurfaceSpec, base: string, page: string): string {
  if (spec.format !== "ply" || spec.colorSpace !== "srgb") {
    throw new Error("Surface requires PLY triangles with sRGB vertex colors");
  }
  const scene = new URL(base, page);
  const url = new URL(spec.file, scene);
  // A surface is a local scene asset. Reject remote URLs, path escapes and
  // redirects instead of letting a scene manifest send a private browser out.
  if (!spec.file || /^[\\/]|^[a-z][a-z0-9+.-]*:/i.test(spec.file) ||
      url.origin !== new URL(page).origin || url.origin !== scene.origin ||
      !url.pathname.startsWith(scene.pathname) || url.search || url.hash ||
      /(?:^|\/)\.\.(?:\/|$)|\\|%2f|%5c/i.test(spec.file)) {
    throw new Error("Surface file must be a relative asset inside the local scene");
  }
  return url.href;
}

export function parseSurface(data: ArrayBuffer): THREE.BufferGeometry {
  const head = new TextDecoder().decode(new Uint8Array(data, 0, Math.min(data.byteLength, 65536)));
  const end = head.indexOf("end_header");
  const faces = end >= 0 ? head.slice(0, end).match(/^element face (\d+)\s*$/m) : null;
  if (!faces || Number(faces[1]) <= 0) throw new Error("Surface PLY has no triangle faces");
  const geometry = new PLYLoader().parse(data);
  try {
    const positions = geometry.getAttribute("position"), colors = geometry.getAttribute("color");
    const indices = geometry.getIndex();
    const corners = indices?.count ?? positions?.count ?? 0;
    if (!positions || positions.count < 3 || !colors || colors.count !== positions.count ||
        corners < 3 || corners % 3 !== 0) throw new Error("Surface PLY needs colored triangles");
    for (let i = 0; i < positions.count; i++) {
      if (![positions.getX(i), positions.getY(i), positions.getZ(i), colors.getX(i), colors.getY(i), colors.getZ(i)].every(Number.isFinite)) {
        throw new Error("Surface PLY contains non-finite vertices or colors");
      }
    }
    if (indices) for (let i = 0; i < indices.count; i++) {
      const value = indices.getX(i);
      if (!Number.isInteger(value) || value < 0 || value >= positions.count) throw new Error("Surface PLY face index is out of bounds");
    }
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return geometry;
  } catch (error) {
    geometry.dispose();
    throw error;
  }
}

export class ObservedSurface {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  readonly triangles: number;
  readonly vertices: number;
  renderedFrames = 0;

  constructor(geometry: THREE.BufferGeometry) {
    // PLYLoader already converts the sRGB vertex colors to Three's linear
    // working space. Disable tone mapping so the final sRGB output preserves
    // source appearance; do not convert the vertex colors a second time.
    const material = new THREE.MeshBasicMaterial({ vertexColors: true,
      side: THREE.DoubleSide, toneMapped: false, fog: false });
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.name = "estimated-observed-surface";
    this.vertices = geometry.getAttribute("position").count;
    this.triangles = (geometry.getIndex()?.count ?? this.vertices) / 3;
    this.mesh.onAfterRender = () => this.renderedFrames++;
  }

  static async load(spec: SurfaceSpec, base: string, page = location.href): Promise<ObservedSurface> {
    const response = await fetch(surfaceUrl(spec, base, page), { mode: "same-origin", redirect: "error" });
    if (!response.ok) throw new Error(`Surface request failed (${response.status})`);
    return new ObservedSurface(parseSurface(await response.arrayBuffer()));
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
