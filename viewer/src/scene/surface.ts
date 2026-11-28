import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/** An estimated observed surface, in the same display coordinates as drive.json. */
export type SurfaceSpec = { file: string; format: "ply" | "glb"; colorSpace: "srgb" };

export function surfaceUrl(spec: SurfaceSpec, base: string, page: string): string {
  if (!["ply", "glb"].includes(spec.format) || spec.colorSpace !== "srgb") {
    throw new Error("Surface requires PLY triangles or embedded GLB with sRGB appearance");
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
    // Scientific mesh writers commonly store PLY positions/normals as doubles.
    // PLYLoader preserves that type, but WebGL cannot upload Float64 attributes.
    // Convert before the first draw so real meshes behave like float fixtures.
    for (const [name, attribute] of Object.entries(geometry.attributes)) {
      if (attribute.array instanceof Float64Array) {
        geometry.setAttribute(name, new THREE.Float32BufferAttribute(
          attribute.array, attribute.itemSize, attribute.normalized));
      }
    }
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

type GlbDocument = {
  asset?: { version?: string };
  buffers?: { byteLength: number }[];
  bufferViews?: { buffer: number; byteOffset?: number; byteLength: number }[];
  images?: { bufferView: number; mimeType: string }[];
  materials?: { alphaMode?: string; pbrMetallicRoughness?: { baseColorTexture?: unknown } }[];
  meshes?: { primitives: { mode?: number; targets?: unknown; attributes: { POSITION?: number }; material?: number }[] }[];
  nodes?: { skin?: number; matrix?: number[]; translation?: number[]; rotation?: number[]; scale?: number[] }[];
  animations?: unknown[];
  skins?: unknown[];
};

/** Validate before GLTFLoader can resolve a buffer, image or extension resource. */
export function validateEmbeddedGlb(data: ArrayBuffer): GlbDocument {
  if (data.byteLength < 20) throw new Error("Surface requires a complete binary GLB");
  const view = new DataView(data);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 ||
      view.getUint32(8, true) !== data.byteLength) throw new Error("Surface requires a valid GLB 2 header and length");
  let document: GlbDocument | undefined, binaryLength = -1;
  for (let offset = 12; offset < data.byteLength;) {
    if (offset + 8 > data.byteLength) throw new Error("Truncated GLB chunk");
    const length = view.getUint32(offset, true), kind = view.getUint32(offset + 4, true);
    if (length % 4 || offset + 8 + length > data.byteLength) throw new Error("Invalid GLB chunk length");
    if (offset === 12 && kind === 0x4e4f534a) {
      document = JSON.parse(new TextDecoder().decode(new Uint8Array(data, offset + 8, length)));
    } else if (kind === 0x004e4942 && binaryLength < 0) binaryLength = length;
    else throw new Error("Surface GLB must contain one JSON chunk and one embedded binary chunk");
    offset += 8 + length;
  }
  if (!document || document.asset?.version !== "2.0" || binaryLength < 0) throw new Error("Surface requires GLB 2 with embedded binary data");
  const allowed = new Set(["KHR_materials_unlit", "KHR_texture_transform"]);
  const inspect = (value: unknown) => {
    if (!value || typeof value !== "object") return;
    for (const [key, child] of Object.entries(value)) {
      if (key === "uri") throw new Error("Surface GLB resources must be embedded buffer views, without URIs");
      if (key === "extensions") for (const extension of Object.keys(child ?? {})) {
        if (!allowed.has(extension)) throw new Error(`Unsupported surface GLB extension: ${extension}`);
      }
      if (key === "extensionsUsed" || key === "extensionsRequired") {
        if (!Array.isArray(child) || child.some((extension) => !allowed.has(extension))) throw new Error("Unsupported surface GLB extension");
      }
      inspect(child);
    }
  };
  inspect(document);
  if (document.buffers?.length !== 1 || !Number.isInteger(document.buffers[0].byteLength) ||
      document.buffers[0].byteLength <= 0 || document.buffers[0].byteLength > binaryLength ||
      binaryLength - document.buffers[0].byteLength > 3) throw new Error("Surface GLB requires one embedded buffer");
  for (const b of document.bufferViews ?? []) {
    if (b.buffer !== 0 || !Number.isInteger(b.byteOffset ?? 0) || (b.byteOffset ?? 0) < 0 ||
        !Number.isInteger(b.byteLength) || b.byteLength <= 0 ||
        (b.byteOffset ?? 0) + b.byteLength > document.buffers[0].byteLength) throw new Error("Invalid embedded GLB buffer view");
  }
  for (const image of document.images ?? []) {
    if (!["image/png", "image/jpeg"].includes(image.mimeType) || !Number.isInteger(image.bufferView) ||
        !document.bufferViews?.[image.bufferView]) throw new Error("Surface GLB images must be embedded PNG or JPEG buffer views");
  }
  if (document.animations?.length || document.skins?.length) throw new Error("Surface GLB must be static triangle geometry");
  for (const node of document.nodes ?? []) {
    if (node.skin !== undefined || [node.matrix, node.translation, node.rotation, node.scale].some((a) => a && !a.every(Number.isFinite))) {
      throw new Error("Surface GLB needs finite static node transforms");
    }
  }
  if (!document.meshes?.length) throw new Error("Surface GLB has no triangle meshes");
  for (const mesh of document.meshes) for (const primitive of mesh.primitives) {
    if ((primitive.mode ?? 4) !== 4 || primitive.targets || primitive.attributes.POSITION === undefined) throw new Error("Surface GLB requires static triangle primitives");
  }
  for (const material of document.materials ?? []) {
    if ((material.alphaMode ?? "OPAQUE") !== "OPAQUE") throw new Error("Surface GLB materials must be opaque");
  }
  return document;
}

function materialTextures(materials: Iterable<THREE.Material>) {
  const textures = new Set<THREE.Texture>();
  for (const material of materials) for (const value of Object.values(material)) {
    if (value instanceof THREE.Texture) textures.add(value);
  }
  return textures;
}

function disposeTextures(textures: Iterable<THREE.Texture>, retained: Set<THREE.Texture> = new Set()) {
  const keepImages = new Set([...retained].map((texture) => texture.image));
  const closed = new Set<unknown>();
  for (const texture of textures) {
    if (retained.has(texture)) continue;
    const image = texture.image as { close?: () => void } | null;
    texture.dispose();
    if (image && typeof image.close === "function" && !closed.has(image) && !keepImages.has(image)) {
      image.close();
      closed.add(image);
    }
  }
}

function disposeTree(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>(), materials = new Set<THREE.Material>();
  root.traverse((object) => {
    if (object instanceof THREE.Mesh) {
      geometries.add(object.geometry);
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) materials.add(material);
    }
  });
  disposeTextures(materialTextures(materials));
  geometries.forEach((geometry) => geometry.dispose());
  materials.forEach((material) => material.dispose());
}

export class ObservedSurface {
  /** Root object: a single mesh for PLY, or the retained node hierarchy for GLB. */
  readonly mesh: THREE.Object3D;
  readonly triangles: number;
  readonly vertices: number;
  readonly nodes: number;
  renderedFrames = 0;
  private drawnNodes = new Set<THREE.Object3D>();
  private disposed = false;
  get renderedNodes() { return this.drawnNodes.size; }

  constructor(source: THREE.BufferGeometry | THREE.Object3D) {
    // PLYLoader converts sRGB vertex colors to linear. GLTFLoader applies the
    // glTF contract (linear factors/colors, sRGB base-color maps). Retain maps
    // including their UV transforms and disable tone mapping; do not convert twice.
    this.mesh = source instanceof THREE.BufferGeometry ? new THREE.Mesh(source,
      new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, toneMapped: false, fog: false })) : source;
    this.mesh.name = "estimated-observed-surface";
    let triangles = 0, vertices = 0, nodes = 0;
    const originals = new Set<THREE.Material>(), replacements = new Map<THREE.Material, THREE.MeshBasicMaterial>();
    try {
      this.mesh.traverse((object) => {
        if (!(object instanceof THREE.Mesh)) return;
        const geometry = object.geometry, position = geometry.getAttribute("position"), index = geometry.getIndex();
        const corners = index?.count ?? position?.count ?? 0;
        if (!position || position.count < 3 || corners < 3 || corners % 3) throw new Error("Surface GLB has no valid triangles");
        for (let i = 0; i < position.count; i++) {
          if (![position.getX(i), position.getY(i), position.getZ(i)].every(Number.isFinite)) throw new Error("Surface has non-finite vertices");
        }
        if (index) for (let i = 0; i < index.count; i++) {
          const value = index.getX(i);
          if (!Number.isInteger(value) || value < 0 || value >= position.count) throw new Error("Surface face index is out of bounds");
        }
        const convert = (original: THREE.Material) => {
          let material = replacements.get(original);
          if (!material) {
            const appearance = original as THREE.MeshBasicMaterial;
            material = new THREE.MeshBasicMaterial({ color: appearance.color ?? 0xffffff,
              map: appearance.map ?? null, vertexColors: !!appearance.vertexColors,
              side: THREE.DoubleSide, toneMapped: false, fog: false });
            replacements.set(original, material);
            originals.add(original);
          }
          return material;
        };
        object.material = Array.isArray(object.material) ? object.material.map(convert) : convert(object.material);
        geometry.computeBoundingBox();
        geometry.computeBoundingSphere();
        triangles += corners / 3;
        vertices += position.count;
        nodes++;
        object.onAfterRender = () => { this.renderedFrames++; this.drawnNodes.add(object); };
      });
      if (!nodes) throw new Error("Surface GLB has no triangle meshes in its default scene");
      this.mesh.updateMatrixWorld(true);
    } catch (error) {
      disposeTree(this.mesh);
      throw error;
    } finally {
      disposeTextures(materialTextures(originals), materialTextures(replacements.values()));
      originals.forEach((material) => material.dispose());
    }
    this.triangles = triangles;
    this.vertices = vertices;
    this.nodes = nodes;
  }

  static async fromGlb(data: ArrayBuffer): Promise<ObservedSurface> {
    const document = validateEmbeddedGlb(data);
    const manager = new THREE.LoadingManager();
    const blobs = new Set<string>();
    let imageFailed = false;
    manager.onError = () => { imageFailed = true; };
    manager.setURLModifier((url) => {
      if (!url.startsWith("blob:")) throw new Error("Surface GLB attempted a non-embedded resource request");
      blobs.add(url);
      return url;
    });
    const loader = new GLTFLoader(manager);
    try {
      const result = await loader.parseAsync(data, "");
      try {
        // GLTFLoader swallows image decoding failures. Refuse a deceptively
        // untextured preview when the selected mesh declares a base-color map.
        let missingMap = imageFailed;
        result.scene.traverse((object) => {
          if (!(object instanceof THREE.Mesh)) return;
          for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
            const index = result.parser.associations.get(material)?.materials;
            if (index !== undefined && document.materials?.[index]?.pbrMetallicRoughness?.baseColorTexture &&
                !(material as THREE.MeshBasicMaterial).map) missingMap = true;
          }
        });
        if (missingMap) throw new Error("Surface GLB embedded texture could not be decoded");
      } catch (error) {
        disposeTree(result.scene);
        throw error;
      }
      return new ObservedSurface(result.scene);
    } finally {
      // GLTFLoader revokes successful image blob URLs, but not failed ones.
      blobs.forEach((url) => URL.revokeObjectURL(url));
    }
  }

  static async load(spec: SurfaceSpec, base: string, page = location.href): Promise<ObservedSurface> {
    const response = await fetch(surfaceUrl(spec, base, page), { mode: "same-origin", redirect: "error" });
    if (!response.ok) throw new Error(`Surface request failed (${response.status})`);
    const data = await response.arrayBuffer();
    return spec.format === "glb" ? ObservedSurface.fromGlb(data) : new ObservedSurface(parseSurface(data));
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    disposeTree(this.mesh);
    this.drawnNodes.clear();
  }
}
