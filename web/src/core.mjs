// Byte-level BPE. Only ordinary text is encoded. The graph supplies control tokens.
const pattern = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\p{White_Space}\p{L}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/giu;
const encoder = new TextEncoder();
let next = 256;
const alphabet = Array.from({length:256}, (_, b) =>
  String.fromCodePoint(b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174 ? b : next++));

export function tokenizer(vocab, merges) {
  const ranks = new Map(merges.split(/\r?\n/).map((pair, i) => [pair, i]));
  const cache = new Map();
  function encode(word) {
    if (cache.has(word)) return cache.get(word);
    let chars = Array.from(encoder.encode(word), b => alphabet[b]);
    while (chars.length > 1) {
      let best = Infinity, at;
      for (let i=0; i+1<chars.length; i++) {
        const rank = ranks.get(chars[i]+" "+chars[i+1]);
        if (rank < best) { best = rank; at = i; }
      }
      if (!Number.isFinite(best)) break;
      const left = chars[at], right = chars[at+1], result = [];
      for (let i=0; i<chars.length; i++) {
        if (chars[i] === left && chars[i+1] === right) {
          result.push(left + right); i++;
        } else result.push(chars[i]);
      }
      chars = result;
    }
    const ids = chars.map(ch => vocab[ch]);
    if (ids.some(id => !Number.isInteger(id) || id<0 || id>=151643))
      throw Error("Словарь не соответствует модели.");
    cache.set(word, ids);
    return ids;
  }
  return text => Int32Array.from((text.normalize("NFC").match(pattern) ?? []).flatMap(encode));
}

export function splitText(text, limit=116) {
  const parts = [];
  for (const sentence of text.trim().split(/(?<=[.!?…])\s+|\r?\n+/u)) {
    let line = "";
    for (const word of sentence.trim().split(/\s+/u)) {
      if (word.length>limit) throw Error("Слишком длинное слово. Проверьте текст или разделите ссылку.");
      if (line && line.length + word.length + 1 > limit) { parts.push(line); line = ""; }
      line += (line ? " " : "") + word;
    }
    if (line) parts.push(line);
  }
  if (!parts.length) throw Error("Введите текст.");
  return parts;
}

export const EOS = 2150;
export function sample(logits, seen, frames, random=Math.random) {
  const items = [];
  for (let id=0; id<2048; id++) {
    let score = logits[id];
    if (seen.has(id)) score *= score < 0 ? 1.05 : 1/1.05;
    items.push({id, score});
  }
  if (frames>=3) items.push({id:EOS, score:logits[EOS]});
  if (!items.every(x => Number.isFinite(x.score))) throw Error("Ошибка вычислений. Попробуйте режим CPU.");
  items.sort((a,b) => b.score - a.score);
  items.length = 50;
  const probs = items.map(x => Math.exp((x.score-items[0].score)/.76));
  const sum = probs.reduce((a,b) => a+b,0);
  let stop=0, mass=0;
  while (mass < sum*.98) mass += probs[stop++];
  let u = random()*mass;
  for (let i=0; i<stop; i++) if ((u-=probs[i])<=0) return items[i].id;
  return items[stop-1].id;
}

export function wavPCM(parts, rate=24000) {
  const n = parts.reduce((s,p) => s+p.length,0);
  if (!n) throw Error("Пустая аудиодорожка.");
  const output = new ArrayBuffer(44 + 2*n);
  const v = new DataView(output);
  const label = (at, s) => new Uint8Array(output,at,s.length).set(encoder.encode(s));
  const i16 = (at,n) => v.setUint16(at,n,true);
  const i32 = (at,n) => v.setUint32(at,n,true);
  label(0,"RIFF"); i32(4,36+2*n); label(8,"WAVEfmt "); i32(16,16);
  i16(20,1); i16(22,1); i32(24,rate); i32(28,rate*2); i16(32,2); i16(34,16);
  label(36,"data"); i32(40,n*2);
  let at=44, peak=0;
  for (const p of parts) for (const f of p) {
    if (!Number.isFinite(f)) throw Error("Ошибка декодирования. Попробуйте режим CPU.");
    peak = Math.max(peak,Math.abs(f));
    v.setInt16(at, Math.round(Math.max(-32768, Math.min(32767, f*32768))), true);
    at+=2;
  }
  if (peak<1e-5) throw Error("Модель вернула тишину.");
  return output;
}
export async function openPack(files) {
  const names=["prefix.onnx", "talker0.onnx", "talker1.onnx", "talker2.onnx", "talker3.onnx", "residual.onnx", "decoder.onnx", "merges.txt", "vocab.json"];
  const lookup = new Map();
  for (const f of files) {
    if (!names.includes(f.name) && f.name!=="manifest.json") continue;
    if (lookup.has(f.name)) throw Error("Выберите одну папку с моделью.");
    lookup.set(f.name,f);
  }
  const meta = lookup.get("manifest.json");
  if (!meta || meta.size>65536) throw Error("Выберите папку с manifest.json и графами ONNX.");
  const manifest = JSON.parse(await meta.text());
  if (manifest.format!=="qwen3-tts-onnx-v1" || manifest.sample_rate!==24000 || !Array.isArray(manifest.files))
    throw Error("Нужен комплект Qwen3-TTS ONNX v1.");
  const specs = new Map(manifest.files.map(f=>[f.name,f]));
  if (manifest.files.length!==names.length || specs.size!==names.length)
    throw Error("Лишние или повторяющиеся файлы в manifest.json.");
  let total=0;
  for (const name of names) {
    const file = lookup.get(name);
    if (!file || file.size!==specs.get(name)?.size || !file.size || file.size>512*1024**2)
      throw Error("Отсутствует или повреждён файл "+name);
    total+=file.size;
  }
  return {total, async read(name) {
    const bytes = await lookup.get(name).arrayBuffer();
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
    const hex = Array.from(hash,b=>b.toString(16).padStart(2,"0")).join("");
    if (hex!==specs.get(name).sha256) throw Error("Не совпала контрольная сумма "+name);
    return new Uint8Array(bytes);
  }};
}
