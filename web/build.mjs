import { mkdir, cp, copyFile } from "node:fs/promises";
const ort = "node_modules/onnxruntime-web/dist/";
await mkdir("dist/vendor", { recursive: true });
await cp("src", "dist", { recursive: true });
for (const file of ["ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.wasm", "ort-wasm-simd-threaded.asyncify.mjs"]) {
  await copyFile(ort + file, "dist/vendor/" + file);
}
await copyFile("LICENSE-ORT", "dist/vendor/LICENSE-ORT");
