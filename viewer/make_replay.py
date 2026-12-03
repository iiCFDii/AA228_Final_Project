"""Turn one game log (JSON lines) into a single self contained HTML replay."""
import argparse
import html
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detective.map import ROOMS, EDGES, CAMERA_ROOMS

# box centers on a 800 x 520 canvas, roughly The Skeld (order follows ROOMS)
POS = [(495, 90), (715, 110), (355, 100), (135, 110), (75, 260),
       (275, 260), (135, 410), (275, 450), (455, 430), (585, 300)]

# raw string: the JavaScript below uses "\n", which a normal Python string would turn into a
# real line break inside a JS string literal, a syntax error that stops the whole script
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:sans-serif;margin:12px;background:#fff;color:#222}
#main{display:flex;flex-wrap:wrap;gap:16px}
svg{width:640px;max-width:100%;background:#f3f3f3;border:1px solid #ccc}
.room{fill:#fff;stroke:#555;stroke-width:1.5}.cam{stroke:#27a;stroke-dasharray:4 3}
.edge{stroke:#999;stroke-width:2}.lbl{font-size:12px;fill:#333;text-anchor:middle}
.tok{font-size:10px;fill:#fff;text-anchor:middle;font-weight:bold}
#side{min-width:260px;flex:1}.row{display:flex;align-items:center;gap:6px;margin:3px 0}
.bar{flex:1;height:12px;background:#ddd}.bar div{height:100%;background:#c33}
#events{min-height:7em;white-space:pre-wrap;background:#fafafa;border:1px solid #ddd;padding:6px}
#ctl{margin-top:10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
#slider{width:320px;max-width:100%}
</style></head><body>
<h2>__TITLE__</h2>
<div id="main"><svg id="map" viewBox="0 0 800 520"></svg>
<div id="side"><div id="tick"></div>
<div class="row">Tasks <div class="bar"><div id="taskbar" style="background:#2a2"></div></div><span id="taskn"></span></div>
<h4>Suspicion</h4><div id="susp"></div><h4>Events</h4><div id="events"></div></div></div>
<div id="ctl"><button id="play">Play</button><button id="back">&lt;</button>
<button id="fwd">&gt;</button><input id="slider" type="range" min="0" value="0">
<select id="speed"><option value="800">slow</option><option value="300" selected>normal</option>
<option value="80">fast</option></select>
<label><input type="checkbox" id="reveal"> reveal impostor</label></div>
<script id="log" type="application/json">__LOG__</script>
<script>
const ROOMS = __ROOMS__, EDGES = __EDGES__, CAMS = __CAMS__, POS = __POS__;
const COLORS = ["#222","#d33","#36c","#2a2","#e8c","#e90","#0bb"];
const recs = JSON.parse(document.getElementById("log").textContent);
const head = recs[0], end = recs.filter(r => r.type == "end").pop();
const barSteps = head.config.bar_steps;
const room = r => ROOMS[r];
// frames: one per tick, plus a meeting frame right after the tick it happens on
const frames = [];
let last = null;
for (const r of recs) {
  if (r.type == "tick") { last = r; frames.push({rec: r, pos: r.pos, alive: r.alive, bodies: r.bodies}); }
  if (r.type == "meeting") {
    const alive = last.alive.slice();
    if (r.ejected !== null) alive[r.ejected] = false;
    frames.push({rec: last, meeting: r, pos: last.pos.map(() => 0), alive: alive, bodies: []});
  }
}
const svg = document.getElementById("map");
let shapes = "";   // svg markup built as a string (innerHTML needs no namespace url)
function el(tag, attrs, text) {
  let s = "<" + tag;
  for (const k in attrs) s += " " + k + '="' + attrs[k] + '"';
  shapes += s + ">" + (text === undefined ? "" : text) + "</" + tag + ">";
}
function draw(f) {
  shapes = "";
  for (const [a, b] of EDGES) el("line", {class: "edge", x1: POS[a][0], y1: POS[a][1], x2: POS[b][0], y2: POS[b][1]});
  ROOMS.forEach((n, i) => {
    el("rect", {class: "room" + (CAMS.includes(i) ? " cam" : ""), x: POS[i][0] - 65, y: POS[i][1] - 35, width: 130, height: 70, rx: 6});
    el("text", {class: "lbl", x: POS[i][0], y: POS[i][1] - 20}, n + (CAMS.includes(i) ? " (cam)" : ""));
  });
  const reveal = document.getElementById("reveal").checked;
  const slot = ROOMS.map(() => 0);
  const place = r => { const k = slot[r]++; return [POS[r][0] - 54 + 18 * k, POS[r][1] + 8]; };
  f.bodies.forEach(([r, v]) => { const [x, y] = place(r);
    el("text", {x: x, y: y + 6, "text-anchor": "middle", "font-size": 20, "font-weight": "bold", fill: COLORS[v]}, "X"); });
  f.pos.forEach((r, p) => {
    if (!f.alive[p]) return;
    const [x, y] = place(r);
    el("circle", {cx: x, cy: y, r: 9, fill: COLORS[p], stroke: reveal && p == head.impostor ? "#f00" : "#fff", "stroke-width": reveal && p == head.impostor ? 3 : 1});
    el("text", {class: "tok", x: x, y: y + 3}, p);
    if (reveal && p == head.impostor) el("text", {x: x, y: y - 12, "text-anchor": "middle", "font-size": 11, fill: "#f00"}, "IMP");
  });
  svg.innerHTML = shapes;
}
function claimsText(m) {
  return Object.keys(m.claims).map(p => "  player " + p + ": " + room(m.claims[p])).join("\n");
}
function eventText(f, i) {
  const r = f.rec, reveal = document.getElementById("reveal").checked, out = [];
  if (f.meeting) {
    const m = f.meeting;
    out.push("MEETING called by player " + m.caller + (m.button ? " (button)" : " (report)"));
    if (m.body_room !== null) out.push("body in " + room(m.body_room) + ", victims " + JSON.stringify(m.reported));
    out.push("claims:\n" + claimsText(m));
    out.push("decision: " + m.decision + (m.ejected !== null ? " (player " + m.ejected + " ejected)" : ""));
  } else {
    const a = r.det_action;
    out.push("detective: " + (a ? a.map((x, j) => j == 1 && a[0] == "move" ? room(x) : x).join(" ") : "dead"));
    for (const e of r.events) {
      if ("kill" in e && reveal) out.push("KILL: player " + e.kill + " in " + room(e.room));
      if ("report" in e) out.push("player " + e.report + " reports a body in " + room(e.room));
      if ("button" in e) out.push("player " + e.button + " presses the button");
    }
  }
  if (i == frames.length - 1 && end) out.push("\nGAME OVER: " + end.result + " win (" + end.reason + ") at tick " + end.ticks);
  return out.join("\n");
}
function show(i) {
  const f = frames[i], r = f.rec;
  draw(f);
  document.getElementById("slider").value = i;
  document.getElementById("tick").textContent = "tick " + r.t + (f.meeting ? " (meeting)" : "") + "   frame " + (i + 1) + "/" + frames.length;
  document.getElementById("taskbar").style.width = (100 * Math.min(r.bar / barSteps, 1)) + "%";
  document.getElementById("taskn").textContent = r.bar + "/" + barSteps;
  const s = document.getElementById("susp");
  s.innerHTML = "";
  for (let p = 1; p < 7; p++) {
    const b = r.belief ? r.belief[p] : null;
    const d = document.createElement("div"); d.className = "row";
    d.innerHTML = "<span style='width:5em'>player " + p + "</span><div class='bar'><div style='width:" + (b === null ? 0 : 100 * b) + "%'></div></div><span style='width:5em'>" + (b === null ? "" : (100 * b).toFixed(1) + "%") + "</span>";
    s.appendChild(d);
  }
  if (!r.belief) s.appendChild(document.createTextNode("no belief logged"));
  document.getElementById("events").textContent = eventText(f, i);
}
let cur = 0, timer = null;
const go = i => { cur = Math.max(0, Math.min(frames.length - 1, i)); show(cur); };
function stop() { clearInterval(timer); timer = null; document.getElementById("play").textContent = "Play"; }
function start() {
  document.getElementById("play").textContent = "Pause";
  timer = setInterval(() => { if (cur >= frames.length - 1) stop(); else go(cur + 1); }, +document.getElementById("speed").value);
}
document.getElementById("slider").max = frames.length - 1;
document.getElementById("play").onclick = () => { if (timer) stop(); else { if (cur >= frames.length - 1) go(0); start(); } };
document.getElementById("back").onclick = () => go(cur - 1);
document.getElementById("fwd").onclick = () => go(cur + 1);
document.getElementById("slider").oninput = e => go(+e.target.value);
document.getElementById("speed").onchange = () => { if (timer) { stop(); start(); } };
document.getElementById("reveal").onchange = () => show(cur);
go(0);
</script></body></html>
"""


def make_replay(log_records, title="Replay"):
    log = json.dumps(list(log_records)).replace("</", "<\\/")
    page = PAGE.replace("__TITLE__", html.escape(title))
    for key, val in [("__ROOMS__", ROOMS), ("__EDGES__", EDGES), ("__CAMS__", list(CAMERA_ROOMS)),
                     ("__POS__", POS)]:
        page = page.replace(key, json.dumps(val))
    return page.replace("__LOG__", log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("out")
    ap.add_argument("--title", default="AA228 detective replay")
    args = ap.parse_args()
    with open(args.log) as f:
        records = [json.loads(line) for line in f if line.strip()]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(make_replay(records, args.title))


if __name__ == "__main__":
    main()
