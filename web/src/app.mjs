import { openPack, splitText } from "./core.mjs";

const el=id=>document.getElementById(id);
const input=el("text"), player=document.querySelector("audio");
let files=[], worker=null, url;
function status(msg="",error=false) {
  el("status").classList.toggle("error",error);
  el("status").textContent=msg;
}
function count() {
  el("count").textContent=input.value.length+" / 4 000";
  el("sample").hidden=!!input.value;
  el("run").disabled=!!worker;
}
input.oninput=count;
el("sample").onclick=()=>{
  input.value="Сегодня отличная погода. Пойдём гулять?";
  count(); input.focus();
};
el("file").onchange=async e=>{
  const file=e.target.files[0];
  e.target.value="";
  if (!file) return;
  try {
    if (file.size>20000) throw Error();
    const text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    if (text.includes("\0") || text.length>4000 || !text.trim()) throw Error();
    input.value=text; count(); status();
  } catch {
    status("Нужен непустой текстовый файл в UTF-8 до 4 000 символов.",true);
  }
};
el("separate").onchange=el("model").onchange=async e=>{
  const selected=Array.from(e.target.files);
  if(!selected.length) return;
  files=[];
  el("folder").textContent="Выбрать папку модели";
  try {
    const pack=await openPack(selected);
    files=selected;
    el("folder").textContent="Голос v1 · "+(pack.total/1e9).toFixed(2).replace(".",",")+" ГБ";
    status();
  } catch (e) { status(e instanceof SyntaxError ? "Повреждён manifest.json." : e.message,true); }
};
function busy(running) {
  el("run").hidden=running;
  el("stop").hidden=el("progress").hidden=!running;
  for (const id of ["model","separate","file","mode","text","sample"]) el(id).disabled=running;
  count();
}
function end() {
  worker?.terminate(); worker=null; busy(false);
}
function start(mode, text) {
  const task=worker=new Worker("./infer.mjs",{type:"module"});
  busy(true);
  el("progress").value=0;
  let last="";
  const fail=reason=>{
    if (worker!==task) return;
    end();
    if(mode==="auto" && !reason.includes("контрольная сумма")) {
      status("WebGPU недоступен. Перезапускаю на CPU…");
      start("cpu",text);
    } else {
      status("Не удалось озвучить. "+reason+(mode==="gpu" ? " Попробуйте CPU." : ""),true);
    }
  };
  task.onmessage=({data})=>{
    if (worker!==task) return;
    if(data.failure) return fail(data.failure);
    if(data.wav) {
      end();
      if(url)URL.revokeObjectURL(url);
      url=URL.createObjectURL(new Blob([data.wav],{type:"audio/wav"}));
      player.src=el("save").href=url;
      el("player").hidden=false;
      status("Запись готова · "+data.label);
    } else if(data.status!==last) {
      last=data.status;
      status(last); el("progress").value=data.percent;
    }
  };
  task.onerror=()=>fail("Браузер прервал вычисления. Проверьте свободную память.");
  task.postMessage({mode,text,files});
}
el("run").onclick=()=>{
  if (!files.length) return status("Сначала выберите папку mobile_v1.",true);
  try {
    splitText(input.value);
    player.pause(); el("player").hidden=true;
    status("Проверяю модель…");
    start(el("mode").value,input.value);
  } catch(e) { end(); status(e.message,true); }
};
el("stop").onclick=()=>{end();status("Озвучка остановлена.");};
count();
