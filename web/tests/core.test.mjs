import assert from "node:assert/strict";
import {createHash, webcrypto} from "node:crypto";
import {readFile} from "node:fs/promises";
import {join} from "node:path";
import {test} from "node:test";

import {EOS, openPack, sample, splitText, tokenizer, wavPCM} from "../src/core.mjs";

globalThis.crypto ??= webcrypto;

test("BPE uses UTF-8 bytes, NFC and a distinct leading-space token", () => {
  const encode = tokenizer({"Ð°": 256, "ĠÐ°": 257, "Ã©": 258, "!": 0},
    "Ð °\r\nĠ Ð°\r\nÃ ©\r\n");
  const ids = encode("а а!é");
  assert.ok(ids instanceof Int32Array);
  assert.deepEqual([...ids], [256, 257, 0, 258]);
  ids.fill(3);
  assert.deepEqual([...encode("а а!e\u0301")], [256, 257, 0, 258]);
  assert.equal(encode("").length, 0);
});

test("Qwen treats NEXT LINE as whitespace and an embedded BOM as an ordinary character", () => {
  const encode = tokenizer({"Âħ": 1, "Âħ!": 2, "!": 3, "Ġ": 4, "ï»¿": 5, "Ġï»¿": 6},
    "Â ħ\nÂħ !\nï »\nï» ¿\nĠ ï»¿");
  assert.deepEqual([...encode("\u0085!")], [1, 3]);
  assert.deepEqual([...encode(" \ufeff!")], [6, 3]);
});

test("BPE respects merge priority, repeated pairs and Qwen's single digits", () => {
  const encode = tokenizer({a: 1, bc: 2, ab: 3, aa: 4, aaaa: 5, "1": 6, "2": 7,
    "12": 8, a1: 9}, "b c\na b\na a\naa aa\n1 2\na 1");
  assert.deepEqual([...encode("abc")], [1, 2]);
  assert.deepEqual([...encode("aaaaa")], [5, 1]);
  assert.deepEqual([...encode("a12")], [1, 6, 7]);
});

test("BPE rejects missing tokens, invalid IDs and reserved IDs", () => {
  for (const id of [undefined, -1, 1.5, "0", 151643, NaN]) {
    assert.throws(() => tokenizer({a: id}, "")("a"));
  }
});

// Optional offline comparison against Qwen2Tokenizer test vectors. Only reads the vocabulary.
test("Qwen BPE matches reference IDs for Russian, stress marks, emoji and numbers",
  {skip: !process.env.QWEN_TOKENIZER_DIR}, async () => {
    const read = name => readFile(join(process.env.QWEN_TOKENIZER_DIR, name), "utf8");
    const encode = tokenizer(JSON.parse(await read("vocab.json")), await read("merges.txt"));
    assert.deepEqual([...encode("Сегодня хорошая погода!")],
      [19311, 127247, 126825, 35397, 5063, 14497, 86778, 0]);
    assert.deepEqual([...encode("Ёжик, ска́жи, это 3.14? 👨‍🍳")],
      [144323, 16964, 37722, 11, 131682, 53839, 126282, 11, 67879,
        220, 18, 13, 16, 19, 30, 61804, 101, 378, 235, 146297]);
    assert.deepEqual([...encode("The\u00a0код удивляет!  123…")],
      [785, 4102, 4793, 9516, 127189, 26991, 127951, 0, 220, 220, 16, 17, 18, 1940]);
  });

test("phrase boundaries preserve punctuation, decimals and whole words", () => {
  assert.deepEqual(splitText("  Пи\tравно 3.14.  Верно? \r\nДа!\n\n Дальше…  "),
    ["Пи равно 3.14.", "Верно?", "Да!", "Дальше…"]);
  assert.deepEqual(splitText("два три четыре пять", 7), ["два три", "четыре", "пять"]);
  assert.throws(() => splitText("длинное", 6));
  assert.throws(() => splitText(" \r\n\t"));
});

function scores(entries) {
  const logits = new Float32Array(3072).fill(-1000);
  for (const [id, value] of entries) logits[id] = value;
  return logits;
}

test("sampling excludes control codes and suppresses EOS for three frames", () => {
  assert.equal(EOS, 2150);
  const logits = scores([[2047, 0], [2048, 999], [3071, 999], [EOS, 100]]);
  for (const t of [0, 1, 2]) assert.equal(sample(logits, new Set(), t, () => .5), 2047);
  assert.equal(sample(logits, new Set(), 3, () => .5), EOS);
  assert.throws(() => sample(scores([[14, NaN]]), new Set(), 0));
  assert.throws(() => sample(scores([[EOS, Infinity]]), new Set(), 3));
});

test("repetition penalty decreases both positive and negative scores", () => {
  for (const [a, b] of [[10, 9.9], [-9.9, -10]]) {
    const logits = scores([[5, a], [8, b]]);
    assert.equal(sample(logits, new Set(), 1, () => 0), 5);
    assert.equal(sample(logits, new Set([5]), 1, () => 0), 8);
  }
});

test("sampling uses temperature 0.76, top 50, then a 98 percent nucleus", () => {
  const logits = scores([[3, 0], [4, -.76 * Math.log(3)], [5, -9]]);
  const choose = u => sample(logits, new Set(), 1, () => u);
  assert.equal(choose(.74), 3);
  assert.equal(choose(.76), 4);
  assert.equal(choose(.999999), 4);
  // 49 equiprobable tokens make up 98% of the top 50.
  assert.equal(sample(new Float32Array(3072), new Set(), 0, () => .999999), 48);
});

test("WAV header and signed little-endian PCM include every chunk, in order", () => {
  const wav = Buffer.from(wavPCM([Float32Array.of(-2, -.5, 0), Float32Array.of(.5, 1.5)]));
  assert.equal(wav.length, 54);
  assert.equal(wav.toString("ascii", 0, 4), "RIFF");
  assert.equal(wav.readUInt32LE(4), wav.length - 8);
  assert.equal(wav.toString("ascii", 8, 16), "WAVEfmt ");
  assert.equal(wav.readUInt32LE(16), 16);
  assert.equal(wav.readUInt16LE(20), 1);
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt32LE(24), 24000);
  assert.equal(wav.readUInt32LE(28), 48000);
  assert.equal(wav.readUInt16LE(32), 2);
  assert.equal(wav.readUInt16LE(34), 16);
  assert.equal(wav.toString("ascii", 36, 40), "data");
  assert.equal(wav.readUInt32LE(40), wav.length - 44);
  assert.deepEqual(Array.from({length: 5}, (_, i) => wav.readInt16LE(44 + 2 * i)),
    [-32768, -16384, 0, 16384, 32767]);
});

test("WAV rejects empty, silent and non-finite audio", () => {
  for (const values of [[], [0, 0], [1, NaN], [Infinity], [-Infinity]]) {
    assert.throws(() => wavPCM([Float32Array.from(values)]));
  }
});

const names = ["prefix.onnx", "talker0.onnx", "talker1.onnx", "talker2.onnx",
  "talker3.onnx", "residual.onnx", "decoder.onnx", "merges.txt", "vocab.json"];

function fixture() {
  const files = names.map(name => ({
    name, size: name.length,
    async arrayBuffer() { return new TextEncoder().encode(name).buffer; }
  }));
  const meta = {
    format: "qwen3-tts-onnx-v1", sample_rate: 24000,
    files: files.map(({name, size}) => ({
      name, size, sha256: createHash("sha256").update(name).digest("hex")
    }))
  };
  const manifest = {name: "manifest.json", size: JSON.stringify(meta).length,
    async text() { return JSON.stringify(meta); }};
  return {files, manifest, meta, open: () => openPack([manifest, ...files])};
}

test("package reads are lazy and verify each SHA-256 before returning bytes", async () => {
  const {files, open} = fixture();
  let reads = 0;
  files[0].arrayBuffer = async () => {
    reads++;
    return new ArrayBuffer(files[0].size);
  };
  const pack = await open();
  assert.equal(reads, 0);
  assert.equal(pack.total, names.join("").length);
  assert.deepEqual(await pack.read("merges.txt"), new TextEncoder().encode("merges.txt"));
  await assert.rejects(pack.read("prefix.onnx"), /prefix\.onnx/);
  assert.equal(reads, 1);
});

test("package rejects ambiguous selection, missing or oversized files and bad metadata", async () => {
  await assert.rejects(openPack([]));
  for (const invalidate of [
    ({files}) => files.push(files[0]),
    ({files}) => files.pop(),
    ({files}) => { files[3].size++; },
    ({files, meta}) => { files[1].size = meta.files[1].size = 0; },
    ({files, meta}) => { files[1].size = meta.files[1].size = 512 * 1024 ** 2 + 1; },
    ({manifest}) => { manifest.size = 65537; },
    ({meta}) => { meta.format = "different"; },
    ({meta}) => { meta.sample_rate = 44100; },
    ({meta}) => { meta.files.push({...meta.files[0]}); },
    ({meta}) => { meta.files[2] = {...meta.files[1]}; },
    ({meta}) => { meta.files.push({...meta.files[0], name: "extra.onnx"}); },
    ({meta}) => { meta.files.pop(); }
  ]) {
    const pack = fixture();
    invalidate(pack);
    await assert.rejects(pack.open());
  }
});
