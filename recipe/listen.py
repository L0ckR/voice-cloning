"""Create a self-contained, private A/B player for time-matched renders."""

import argparse
import base64
import csv
import html
import re
from pathlib import Path

PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src data:">
<title>Слог · Сравнение интонации</title>
<style>
*{box-sizing:border-box}body{max-width:815px;margin:auto;padding:0 20px 2em;background:#faf9f5;color:#182f39;font:16px/1.5 system-ui,sans-serif}
header{background:#faf9f5;position:sticky;top:0;padding:16px 0 12px;border-bottom:1px solid #d5dad6}
h1{font-size:clamp(23px,5vw,32px);line-height:1.15;letter-spacing:-.7px;margin:6px 0 14px}
button{color:inherit;font:inherit;cursor:pointer;background:transparent;border:none;border-radius:6px;padding:0}
button:hover{background:#dbeae7}button[data-start]{line-height:1.6}
nav{display:flex;gap:8px}nav button{padding:9px 14px;background:#e8ebe8;font-size:15px;flex:1}
nav button[aria-pressed=true]{background:#005e50;color:white}
audio{width:100%;margin:12px 0 5px}
#note{min-height:44px;color:#234e48;font-weight:550;font-size:14px}
p{font-size:clamp(18px,3vw,23px);line-height:1.68;margin:19px 0}
small,footer{font-size:14px;color:#536571}
.uncertain{border-bottom:2px dotted #b87725;border-radius:0}
[data-start].chosen{background:#ffdfa8;border-radius:5px}
[data-start].active{background:#b4eddb;border-radius:5px}
footer{padding-top:15px;border-top:1px solid #d5dad6}
audio[hidden]{display:none}
</style>
<header><h1>Сравнение интонации</h1>
<nav><button aria-pressed="true">С коррекцией</button><button aria-pressed="false">Без коррекции</button></nav>
<audio controls preload="auto" src="data:audio/mpeg;base64,@B@"></audio>
<audio hidden controls preload="auto" src="data:audio/mpeg;base64,@A@"></audio>
<div id="note">Нажмите на слово, чтобы услышать его в контексте. Переключите версию, чтобы повторить фрагмент.</div></header>
<main>@SCRIPT@</main>
<footer>Пунктир отмечает слова, где ударение стоит проверить на слух. Знаки над гласными и транскрипция показывают желаемое произношение. Границы слов приблизительные. Обе записи синтетические и воспроизводятся локально.</footer>
<script>
const audio=document.querySelectorAll("audio"), modes=document.querySelectorAll("nav button");
const words=Array.from(document.querySelectorAll("[data-start]"));
let active=0, selected=null, until=Infinity;
const note=document.getElementById("note");
function playWord(word){
 selected?.classList.remove("chosen");
 selected=word;
 selected.classList.add("chosen");
 const {start,end,ipa,check}=word.dataset;
 note.textContent=word.textContent+"   /"+ipa+"/   ·   "+Number(start).toFixed(2)+"–"+Number(end).toFixed(2)+" с"+(check?"   ·   "+check:"");
 until=Number(end)+.56;
 audio[active].currentTime=Math.max(0,Number(start)-.46);
 audio[active].play();
}
words.forEach(w=>w.onclick=()=>playWord(w));
modes.forEach((b,i)=>b.onclick=()=>{
 const a=audio[active], t=a.currentTime, running=!a.paused;
 a.pause();
 active=i;
 modes.forEach((c,j)=>c.setAttribute("aria-pressed",i===j));
 audio.forEach((c,j)=>c.hidden=i!==j);
 if(selected){playWord(selected);return;}
 audio[i].currentTime=t;
 if(running)audio[i].play();
});
function mark(){
 const a=audio[active], t=a.currentTime;
 if(t>=until){a.pause();until=Infinity;}
 words.forEach(w=>w.classList.toggle("active",!a.paused && t>=+w.dataset.start && t<+w.dataset.end));
 if(!a.paused)requestAnimationFrame(mark);
}
audio.forEach(a=>{
 a.onplay=mark;a.onpause=mark;
 a.onpointerdown=()=>{selected?.classList.remove("chosen");selected=null;until=Infinity;};
});
</script></html>"""


def render(text, table, dry, guided):
    def data(path):
        return base64.b64encode(path.read_bytes()).decode("ascii")

    with table.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        next(reader)
        rows = iter(list(reader))

    def word(match):
        _, a, b, label, ipa, _, _, status = next(rows)
        if label != match[0]:
            raise ValueError("Script and timing grid differ")
        style = "uncertain" if status in {"неясно", "проверить"} else ""
        check = {
            "неясно": "проверить на слух",
            "совпало": "выделенный слог совпал",
        }.get(status, status)
        return (
            f'<button class="{style}" data-start="{float(a)}" data-end="{float(b)}" '
            f'data-ipa="{html.escape(ipa)}" data-check="{html.escape(check)}">{label}</button>'
        )

    parts = []
    for line in text.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            marked = re.sub(
                r"[а-яё][а-яё\u0301]*", word, html.escape(line), flags=re.IGNORECASE
            )
            parts.append(f"<p>{marked}</p>")
    if next(rows, None) is not None:
        raise ValueError("Extra rows in timing table")
    return (
        PAGE.replace("@A@", data(dry))
        .replace("@B@", data(guided))
        .replace("@SCRIPT@", "".join(parts))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("text", "table", "dry", "guided", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    content = render(args.text, args.table, args.dry, args.guided)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(content)
