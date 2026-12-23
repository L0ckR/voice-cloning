import * as ort from "./vendor/ort.webgpu.min.mjs";
import { tokenizer, sample, EOS, openPack, splitText, wavPCM } from "./core.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/",import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4,navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = "error";
const tensor = (data, shape, type="float32") => new ort.Tensor(type, data, shape);
const message = (status, percent) => postMessage({status,percent});

async function generate(x, talkers, residual, notify) {
  const past = talkers.map(()=>tensor(new Float32Array(0),[7,2,8,0,128]));
  const frames=[], seen=new Set();
  const maxFrames=Math.min(375,Math.max(100, (x.dims[0]-11)*9+64));
  for (let t=0;t<maxFrames;t++) {
    notify(t);
    let logits;
    for (let i=0;i<talkers.length;i++) {
      const out = await talkers[i].run({x, past:past[i]});
      past[i].dispose(); x.dispose();
      past[i] = out.present;
      x = out.y;
      logits = out.logits;
    }
    const first = sample(logits.data,seen,t);
    logits.dispose();
    if (first===EOS) {
      x.dispose(); past.forEach(p=>p.dispose());
      return Int32Array.from(frames);
    }
    seen.add(first);
    const group=await residual.run({
      hidden:tensor(x.data.slice(-2048),[2048]),
      first:tensor(Int32Array.of(first),[1],"int32"),
      noise:tensor(Float32Array.from({length:15},()=>Math.random()),[15])
    });
    x.dispose(); x=group.x;
    frames.push(...group.codes.data); group.codes.dispose();
  }
  throw Error("Нет конца реплики. Разбейте текст на короткие предложения и повторите.");
}

async function run({files, mode, text}) {
  const pack=await openPack(files);
  const phrases=splitText(text);
  let gpu=false;
  if (mode!=="cpu") {
    message("Проверяю WebGPU",1);
    gpu=!!(await navigator.gpu?.requestAdapter());
    if (!gpu) throw Error("Браузер не предоставил WebGPU. Выберите CPU или откройте в другом браузере.");
  }
  const label=gpu ? "WebGPU + WASM" : "CPU · WASM";
  message("Читаю словарь",2);
  const string=async name=>new TextDecoder().decode(await pack.read(name));
  const encode=tokenizer(JSON.parse(await string("vocab.json")),await string("merges.txt"));
  async function load(name,accelerate=false) {
    const data=await pack.read(name+".onnx");
    return ort.InferenceSession.create(data,{
      executionProviders: accelerate ? ["webgpu","wasm"] : ["wasm"],
      enableCpuMemArena:false, enableMemPattern:false, graphOptimizationLevel:"basic"
    });
  }
  // Separate memory peaks. Only the four talker graphs run on WebGPU.
  message("Подготавливаю фразы",4);
  const prefix=await load("prefix"), inputs=[];
  for (const phrase of phrases) {
    const ids=encode(phrase);
    const {x}=await prefix.run({ids:tensor(ids,[ids.length],"int32")});
    inputs.push(x);
  }
  await prefix.release();
  const talkers=[];
  for (let i=0;i<4;i++) {
    message(label+" · Загружаю часть "+(i+1)+" из 4",7+3*i);
    talkers.push(await load("talker"+i,gpu));
  }
  message("Подключаю генератор аудиокодов",19);
  const residual=await load("residual");
  const sequences=[];
  for (let i=0;i<inputs.length;i++) {
    const notify = t => message(label+" · Фраза "+(i+1)+" из "+inputs.length+" · "+(t*.08).toFixed(1)+" с",
      21+64*(i+t/(t+48))/inputs.length);
    sequences.push(await generate(inputs[i],talkers,residual,notify));
  }
  await residual.release();
  for (const talker of talkers) await talker.release();
  message("Загружаю декодер",85);
  const decoder=await load("decoder"), parts=[];
  for (let i=0;i<sequences.length;i++) {
    message("Собираю звук · "+(i+1)+" из "+sequences.length,87+12*i/sequences.length);
    if (i) parts.push(new Float32Array(4320));
    const sequence=sequences[i];
    for (let offset=0;offset<sequence.length/16;offset+=64) {
      const start=Math.max(offset-25,0);
      const slice=sequence.subarray(start*16,(offset+64)*16);
      const {audio}=await decoder.run({codes:tensor(slice,[slice.length/16,16],"int32")});
      parts.push(audio.data.slice((offset-start)*1920));
      audio.dispose();
    }
  }
  await decoder.release();
  const wav=wavPCM(parts);
  postMessage({wav,label},[wav]);
}
self.onmessage = async ({data})=>{
  try { await run(data); }
  catch (error) {
    const reason=String(error?.message ?? error);
    postMessage({failure:reason.slice(0,320),retry:data.mode==="auto"});
  }
};
