import assert from "node:assert/strict";
import { createServer } from "node:http";
import test from "node:test";
import * as THREE from "three";
import { ObservedSurface, parseSurface, surfaceUrl } from "../src/scene/surface.ts";

const PAGE = "http://127.0.0.1:8090/?scene=synthetic";
const BASE = "/data/synthetic/";
const spec = (file = "surface.ply") => ({ file, format: "ply", colorSpace: "srgb" });

function trianglePly({ faces = ["3 0 1 2", "3 0 2 3"], colors = true } = {}) {
  const vertices = ["0 0 0", "1 0 0", "1 1 0", "0 1 0"];
  return ["ply", "format ascii 1.0", "element vertex 4",
    "property float x", "property float y", "property float z",
    ...(colors ? ["property uchar red", "property uchar green", "property uchar blue"] : []),
    `element face ${faces.length}`, "property list uchar int vertex_indices", "end_header",
    ...vertices.map((vertex) => vertex + (colors ? " 128 128 128" : "")),
    ...faces, ""].join("\n");
}

const buffer = (text) => new TextEncoder().encode(text).buffer;

test("surface asset URLs stay inside the scene and page origin", () => {
  assert.equal(surfaceUrl(spec(), BASE, PAGE), "http://127.0.0.1:8090/data/synthetic/surface.ply");
  assert.equal(surfaceUrl(spec("meshes/surface.ply"), BASE, PAGE),
    "http://127.0.0.1:8090/data/synthetic/meshes/surface.ply");
  for (const file of ["", "../surface.ply", "%2e%2e/surface.ply", "/surface.ply",
    "//example.invalid/surface.ply", "https://example.invalid/surface.ply",
    "data:application/octet-stream,ply", "meshes/../../surface.ply",
    "meshes\\surface.ply", "meshes%2fsurface.ply", "meshes%5csurface.ply",
    "surface.ply?download=1", "surface.ply#fragment"]) {
    assert.throws(() => surfaceUrl(spec(file), BASE, PAGE), /relative asset/, file);
  }
  assert.throws(() => surfaceUrl(spec(), "https://example.invalid/data/", PAGE), /relative asset/);
  assert.throws(() => surfaceUrl({ ...spec(), format: "obj" }, BASE, PAGE), /PLY triangles/);
  assert.throws(() => surfaceUrl({ ...spec(), colorSpace: "linear" }, BASE, PAGE), /sRGB/);
});

test("two colored triangles undergo exactly one sRGB to linear conversion", () => {
  const geometry = parseSurface(buffer(trianglePly()));
  try {
    assert.equal(geometry.getAttribute("position").count, 4);
    assert.equal(geometry.getIndex().count, 6);
    assert.deepEqual(Array.from(geometry.getIndex().array), [0, 1, 2, 0, 2, 3]);
    const colors = geometry.getAttribute("color");
    // sRGB 128/255 is approximately .216 in linear space. The loader may
    // quantize its output to normalized uint8; a second conversion is ~.038.
    for (let i = 0; i < colors.count; i++) {
      for (const channel of [colors.getX(i), colors.getY(i), colors.getZ(i)]) {
        assert.ok(Math.abs(channel - 0.21586) < 0.005, `linear midpoint was ${channel}`);
      }
    }
    assert.deepEqual(geometry.boundingBox.min.toArray(), [0, 0, 0]);
    assert.deepEqual(geometry.boundingBox.max.toArray(), [1, 1, 0]);
    assert.ok(Number.isFinite(geometry.boundingSphere.radius));
  } finally {
    geometry.dispose();
  }
});

test("point clouds, missing colors and out-of-range face indices are rejected", () => {
  assert.throws(() => parseSurface(buffer(trianglePly({ faces: [] }))), /no triangle faces/);
  assert.throws(() => parseSurface(buffer(trianglePly({ colors: false }))), /colored triangles/);
  for (const index of [-1, 4]) {
    assert.throws(() => parseSurface(buffer(trianglePly({ faces: [`3 0 1 ${index}`] }))), /out of bounds/);
  }
});

test("observed surfaces are opaque, double-sided, untone-mapped and disposable", () => {
  const geometry = parseSurface(buffer(trianglePly()));
  const surface = new ObservedSurface(geometry);
  const material = surface.mesh.material;
  assert.equal(surface.vertices, 4);
  assert.equal(surface.triangles, 2);
  assert.equal(material.vertexColors, true);
  assert.equal(material.side, THREE.DoubleSide);
  assert.equal(material.toneMapped, false);
  assert.equal(material.fog, false);
  assert.equal(material.transparent, false);
  assert.equal(material.opacity, 1);
  assert.equal(material.depthTest, true);
  assert.equal(material.depthWrite, true);
  assert.equal(surface.renderedFrames, 0);
  surface.mesh.onAfterRender();
  assert.equal(surface.renderedFrames, 1);
  let geometryDisposals = 0, materialDisposals = 0;
  geometry.addEventListener("dispose", () => geometryDisposals++);
  material.addEventListener("dispose", () => materialDisposals++);
  surface.dispose();
  assert.equal(geometryDisposals, 1);
  assert.equal(materialDisposals, 1);
});

test("load uses local assets, reports HTTP failures and refuses redirects", async (t) => {
  const requests = [];
  const server = createServer((request, response) => {
    requests.push(request.url);
    if (request.url === "/scene/surface.ply") {
      response.writeHead(200, { "Content-Type": "application/octet-stream" });
      response.end(trianglePly());
    } else if (request.url === "/scene/redirect.ply") {
      response.writeHead(302, { Location: "/redirect-target" });
      response.end();
    } else {
      response.writeHead(404);
      response.end();
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const page = `http://127.0.0.1:${server.address().port}/`;
  const surface = await ObservedSurface.load(spec(), "/scene/", page);
  assert.equal(surface.triangles, 2);
  surface.dispose();
  await assert.rejects(ObservedSurface.load(spec("missing.ply"), "/scene/", page), /404/);
  await assert.rejects(ObservedSurface.load(spec("redirect.ply"), "/scene/", page), /fetch failed/);
  assert.deepEqual(requests, ["/scene/surface.ply", "/scene/missing.ply", "/scene/redirect.ply"]);
});


test("double precision PLY attributes are converted for WebGL upload", () => {
  const geometry = parseSurface(buffer(trianglePly().replaceAll("property float", "property double")));
  assert.ok(geometry.getAttribute("position").array instanceof Float32Array);
  assert.equal(geometry.getAttribute("position").getX(1), 1);
  geometry.dispose();
});
