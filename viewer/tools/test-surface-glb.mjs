import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { ObservedSurface, surfaceUrl, validateEmbeddedGlb } from "../src/scene/surface.ts";

// An inline synthetic quad with linear COLOR_0 data and two translated instances.
// No files, images, browser, or network resources are needed by this fixture.
function document() {
  return {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0, 1] }],
    nodes: [{ mesh: 0, translation: [2, 0, 0] }, { mesh: 0, translation: [0, 3, 0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, COLOR_0: 1 }, indices: 2, material: 0, mode: 4 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.5, 0.75, 1, 1], metallicFactor: 0, roughnessFactor: 1 } }],
    buffers: [{ byteLength: 108 }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 48 },
      { buffer: 0, byteOffset: 48, byteLength: 48 }, { buffer: 0, byteOffset: 96, byteLength: 12 }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
      { bufferView: 2, componentType: 5123, count: 6, type: "SCALAR" }],
  };
}

function binaryGlb(change = () => {}) {
  const doc = document();
  change(doc);
  const encoded = new TextEncoder().encode(JSON.stringify(doc));
  const jsonLength = Math.ceil(encoded.length / 4) * 4;
  const result = new ArrayBuffer(12 + 8 + jsonLength + 8 + 108);
  const view = new DataView(result);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, result.byteLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  new Uint8Array(result, 20, jsonLength).fill(0x20);
  new Uint8Array(result, 20, encoded.length).set(encoded);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, 108, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  const offset = binHeader + 8;
  new Float32Array(result, offset, 12).set([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
  new Float32Array(result, offset + 48, 12).fill(0.5);
  new Uint16Array(result, offset + 96, 6).set([0, 1, 2, 0, 2, 3]);
  return result;
}

function meshes(root) {
  const result = [];
  root.traverse((node) => { if (node.isMesh) result.push(node); });
  return result;
}

test("embedded GLB preserves both nodes, transforms and linear vertex/material colors", async () => {
  assert.equal(validateEmbeddedGlb(binaryGlb()).asset.version, "2.0");
  assert.equal(surfaceUrl({ file: "surface.glb", format: "glb", colorSpace: "srgb" },
    "/data/synthetic/", "http://127.0.0.1:8090/"), "http://127.0.0.1:8090/data/synthetic/surface.glb");
  const surface = await ObservedSurface.fromGlb(binaryGlb());
  try {
    const children = meshes(surface.mesh);
    assert.equal(children.length, 2);
    assert.equal(surface.nodes, 2);
    assert.equal(surface.vertices, 8);
    assert.equal(surface.triangles, 4);
    assert.equal(children[0].geometry, children[1].geometry);
    surface.mesh.updateMatrixWorld(true);
    const origins = children.map((node) => new THREE.Vector3().applyMatrix4(node.matrixWorld).toArray());
    assert.deepEqual(origins, [[2, 0, 0], [0, 3, 0]]);
    for (const child of children) {
      assert.equal(child.material.isMeshBasicMaterial, true);
      assert.equal(child.material.transparent, false);
      assert.equal(child.material.opacity, 1);
      assert.equal(child.material.toneMapped, false);
      assert.equal(child.material.side, THREE.DoubleSide);
      assert.equal(child.material.vertexColors, true);
      assert.deepEqual(child.material.color.toArray(), [0.5, 0.75, 1]);
      assert.equal(child.geometry.getAttribute("color").getX(0), 0.5);
    }
    assert.equal(surface.renderedNodes, 0);
    children[0].onAfterRender();
    children[0].onAfterRender();
    assert.equal(surface.renderedNodes, 1);
    children[1].onAfterRender();
    assert.equal(surface.renderedNodes, 2);
    assert.equal(surface.renderedFrames, 3);
  } finally {
    surface.dispose();
  }
});

test("GLB preflight rejects every URI, including embedded URI syntax", () => {
  for (const uri of ["other.bin", "../other.bin", "https://example.invalid/other.bin",
    "//example.invalid/other.bin", "data:application/octet-stream;base64,AA==", "blob:synthetic"]) {
    assert.throws(() => validateEmbeddedGlb(binaryGlb((doc) => { doc.buffers[0].uri = uri; })), undefined, uri);
    assert.throws(() => validateEmbeddedGlb(binaryGlb((doc) => { doc.images = [{ uri, mimeType: "image/png" }]; })), undefined, uri);
  }
});

test("GLB preflight rejects truncated, mismatched and nonbinary containers", () => {
  for (const length of [0, 4, 11, 12, 19]) {
    assert.throws(() => validateEmbeddedGlb(binaryGlb().slice(0, length)), undefined, `length ${length}`);
  }
  assert.throws(() => validateEmbeddedGlb(new TextEncoder().encode(JSON.stringify(document())).buffer));
  for (const [offset, value] of [[0, 0], [4, 1], [8, 20], [12, 0xffffffff]]) {
    const data = binaryGlb();
    new DataView(data).setUint32(offset, value, true);
    assert.throws(() => validateEmbeddedGlb(data), undefined, `header field ${offset}`);
  }
});

test("GLB preflight rejects decoder extensions and transparent materials", () => {
  for (const name of ["KHR_draco_mesh_compression", "KHR_texture_basisu",
    "EXT_meshopt_compression", "KHR_meshopt_compression", "EXT_unknown_required"]) {
    assert.throws(() => validateEmbeddedGlb(binaryGlb((doc) => {
      doc.extensionsUsed = [name]; doc.extensionsRequired = [name];
    })), undefined, name);
  }
  for (const alphaMode of ["BLEND", "MASK"]) {
    assert.throws(() => validateEmbeddedGlb(binaryGlb((doc) => { doc.materials[0].alphaMode = alphaMode; })));
  }
});

test("GLB loading rejects empty scenes and nontriangle primitives", async () => {
  await assert.rejects(ObservedSurface.fromGlb(binaryGlb((doc) => {
    doc.scenes = [{ nodes: [] }]; doc.nodes = []; doc.meshes = [];
  })));
  for (const mode of [0, 1]) {
    await assert.rejects(ObservedSurface.fromGlb(binaryGlb((doc) => { doc.meshes[0].primitives[0].mode = mode; })));
  }
  await assert.rejects(ObservedSurface.fromGlb(binaryGlb((doc) => { doc.accessors[2].count = 0; })));
});

test("unlit conversion preserves texture state and disposes shared resources once", () => {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(Array(9).fill(1), 3));
  let bitmapCloses = 0;
  const texture = new THREE.Texture({ width: 1, height: 1, close() { bitmapCloses++; } });
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.flipY = false;
  texture.channel = 1;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.offset.set(0.1, 0.2);
  texture.repeat.set(2, 3);
  texture.rotation = 0.3;
  texture.matrixAutoUpdate = false;
  texture.matrix.set(2, 0.3, 0.1, -0.2, 3, 0.2, 0, 0, 1);
  const matrix = texture.matrix.clone();
  const original = new THREE.MeshStandardMaterial({ map: texture, vertexColors: true });
  original.color.setRGB(0.2, 0.3, 0.4, THREE.LinearSRGBColorSpace);
  const root = new THREE.Group();
  root.add(new THREE.Mesh(geometry, original), new THREE.Mesh(geometry, original));
  const surface = new ObservedSurface(root);
  const children = meshes(surface.mesh);
  for (const child of children) {
    assert.equal(child.material.map, texture);
    assert.deepEqual(child.material.color.toArray(), [0.2, 0.3, 0.4]);
  }
  assert.equal(texture.colorSpace, THREE.SRGBColorSpace);
  assert.equal(texture.flipY, false);
  assert.equal(texture.channel, 1);
  assert.equal(texture.wrapS, THREE.ClampToEdgeWrapping);
  assert.equal(texture.matrixAutoUpdate, false);
  assert.deepEqual(texture.matrix.toArray(), matrix.toArray());
  let geometryDisposals = 0, textureDisposals = 0;
  geometry.addEventListener("dispose", () => geometryDisposals++);
  texture.addEventListener("dispose", () => textureDisposals++);
  const materialDisposals = new Map();
  for (const material of new Set(children.map((child) => child.material))) {
    materialDisposals.set(material, 0);
    material.addEventListener("dispose", () => materialDisposals.set(material, materialDisposals.get(material) + 1));
  }
  surface.dispose();
  assert.equal(geometryDisposals, 1);
  assert.equal(textureDisposals, 1);
  assert.equal(bitmapCloses, 1);
  for (const count of materialDisposals.values()) assert.equal(count, 1);
});
