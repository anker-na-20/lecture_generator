"use strict";

const $ = id => document.getElementById(id);
const pad = $("pad");
const ctx = pad.getContext("2d");
let menus;
let profile;
let engine = recall("engine", "vector");
let jobId;
const profileKey = () => engine === "vector" ? "profile" : "neural-profile";
const names = () => engine === "vector" ? menus.profiles : menus.neural ?? [];
const profileRoute = name => "profile/" + encodeURIComponent(name) +
  (engine === "diffusion" ? "?collection=diffusion" : "");
let token;
let mode = recall("mode", "quick");
let strokes = [];
let active = null;
let rewriteId = null;
let busy = false;

function recall(key, fallback) {
  try { return JSON.parse(localStorage.getItem("handwriter:" + key)) ?? fallback; }
  catch { return fallback; }
}

function remember(key, value) {
  try {
    localStorage.setItem("handwriter:" + key, JSON.stringify(value));
  } catch {
    status("Браузер не сохранил черновик. Сохраните готовый образец на сервере.", true);
  }
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

async function api(path, data) {
  const response = await fetch("/api/" + path, data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

async function task(action) {
  if (busy || active !== null) return;
  busy = true;
  try { await action(); }
  catch (error) { status(error.message, true); }
  finally { busy = false; controls(); }
}

function options(select, values, placeholder) {
  select.replaceChildren();
  if (placeholder) select.append(new Option(placeholder, ""));
  for (const [value, label] of values) select.append(new Option(label, value));
}

function draftKey() {
  return `${engine === "vector" ? "draft" : "neural-draft"}:${profile.name}:${token}`;
}

function draft() {
  if (profile && token) remember(draftKey(), {strokes, rewriteId});
}

function draw() {
  ctx.clearRect(0, 0, 640, 280);
  ctx.lineWidth = 1;
  for (const y of [72, 120, 184, 224]) {
    ctx.strokeStyle = y === 184 ? "#80968e" : "#cbd9d1";
    ctx.setLineDash(y === 184 ? [] : [6, 5]);
    ctx.beginPath(); ctx.moveTo(16, y); ctx.lineTo(624, y); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = "#223b78";
  ctx.fillStyle = "#223b78";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 3;
  for (const stroke of strokes) {
    const [x, y] = stroke[0];
    if (stroke.length === 1) {
      ctx.beginPath(); ctx.arc(x, y, 1.5, 0, 2 * Math.PI); ctx.fill();
    } else {
      ctx.beginPath(); ctx.moveTo(x, y);
      for (let i = 1; i < stroke.length; i++) ctx.lineTo(stroke[i][0], stroke[i][1]);
      ctx.stroke();
    }
  }
}

const variants = () => profile?.samples[token] ?? [];
const count = item => profile.samples[item]?.length ?? 0;
const goal = () => ({quick: 1, full: 3, pairs: 3, words: 2})[mode];
const queue = () => menus[mode];
const allTokens = () => [...new Set([...queue(), ...Object.keys(profile.samples), token].filter(Boolean))];

function controls() {
  $("export").disabled = !profile;
  $("undo").disabled = !strokes.length || busy;
  $("clear").disabled = !strokes.length || busy;
  $("save").disabled = !strokes.length || busy || active !== null;
  $("rewrite").disabled = variants().length === 0 || busy;
  if (!profile) return;
  const complete = queue().filter(item => count(item) >= goal()).length;
  $("progress").max = queue().length;
  $("progress").value = complete;
  $("progress-label").textContent = `${complete} из ${queue().length} · у «${token}» ${count(token)} обр.`;
  options($("tokens"), allTokens().map(item => [item, `${item} · ${count(item)}`]));
  $("tokens").value = token;
  options($("variants"), variants().map((sample, index) => [sample.id, `Вариант ${index + 1}`]));
}

function openToken(item) {
  draft();
  token = item;
  const saved = recall(draftKey(), {});
  strokes = saved.strokes ?? [];
  rewriteId = saved.rewriteId ?? null;
  remember(`${engine === "vector" ? "last" : "neural-last"}:${profile.name}:${mode}`, item);
  $("token").textContent = token;
  $("capture-hint").textContent = ["words", "pairs"].includes(mode)
    ? "Пишите образец одним естественным движением, сохраняя привычные соединения букв. Используйте тёмную линию как строку."
    : "Пишите от левого края, опираясь на тёмную линию. Верхняя пунктирная линия отмечает высоту прописных, нижняя пунктирная — строчных.";
  controls();
  draw();
}

function advance() {
  const items = queue();
  const start = items.indexOf(token) + 1;
  const ordered = [...items.slice(start), ...items.slice(0, start)];
  openToken(ordered.find(item => count(item) < goal()) ?? ordered[0]);
}

function activate(data) {
  draft();
  data.samples = Object.assign(Object.create(null), data.samples);
  profile = data;
  token = null;
  strokes = [];
  rewriteId = null;
  $("profile").value = profile.name;
  remember(profileKey(), profile.name);
  $("welcome").hidden = true;
  $("capture-controls").hidden = false;
  for (const [key, value] of Object.entries(profile.style)) $("style").elements[key].value = value;
  openToken(recall(`${engine === "vector" ? "last" : "neural-last"}:${profile.name}:${mode}`, null) ??
    queue().find(item => count(item) < goal()) ?? queue()[0]);
}

async function refreshProfiles() {
  menus = await api("profiles");
  options($("profile"), names().map(item => [item, item]), engine === "diffusion" ? "Готовая русская скоропись" : "Выберите профиль");
}

function position(event, rect, previous) {
  const clamp = (value, max) => Math.max(0, Math.min(max, value));
  return [
    clamp((event.clientX - rect.left) / rect.width * 640, 640),
    clamp((event.clientY - rect.top) / rect.height * 280, 280),
    Math.max(previous, event.timeStamp),
    event.pointerType === "pen" ? event.pressure : null,
  ];
}

pad.addEventListener("pointerdown", event => {
  if (!profile || busy || active !== null || event.button !== 0) return;
  if (strokes.length >= 64 || strokes.reduce((total, stroke) => total + stroke.length, 0) >= 12000) {
    status("Достигнут лимит образца. Сохраните запись или отмените штрих.", true);
    return;
  }
  event.preventDefault();
  pad.setPointerCapture(event.pointerId);
  active = event.pointerId;
  strokes.push([position(event, pad.getBoundingClientRect(), 0)]);
  draw();
});

pad.addEventListener("pointermove", event => {
  if (event.pointerId !== active) return;
  const stroke = strokes[strokes.length - 1];
  const rect = pad.getBoundingClientRect();
  const coalesced = event.getCoalescedEvents?.();
  let remaining = 12000 - strokes.reduce((total, item) => total + item.length, 0);
  for (const point of coalesced?.length ? coalesced : [event]) {
    if (remaining-- <= 0) break;
    stroke.push(position(point, rect, stroke[stroke.length - 1][2]));
  }
  draw();
});

function finish(event) {
  if (event.pointerId !== active) return;
  if (event.type === "pointerup") {
    const stroke = strokes[strokes.length - 1];
    const previous = stroke[stroke.length - 1];
    const last = position(event, pad.getBoundingClientRect(), previous[2]);
    const count = strokes.reduce((total, item) => total + item.length, 0);
    if (count < 12000 && (last[0] !== previous[0] || last[1] !== previous[1])) {
      stroke.push(last);
      draw();
    }
  }
  active = null;
  draft();
  controls();
}

for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(name, finish);

$("profile").addEventListener("change", () => task(async () => {
  const name = $("profile").value;
  if (name) activate(await api(profileRoute(name)));
  else {
    draft();
    profile = null;
    remember(profileKey(), null);
    $("welcome").hidden = false;
    $("capture-controls").hidden = true;
  }
}));

$("create").addEventListener("submit", event => {
  event.preventDefault();
  task(async () => {
    const data = await api("create", {name: $("name").value.trim(), collection: engine});
    await refreshProfiles();
    activate(data);
    $("name").value = "";
    status("Профиль создан.");
  });
});

$("mode").value = mode;
$("mode").addEventListener("change", () => {
  if (busy || active !== null || engine === "diffusion") { $("mode").value = mode; return; }
  mode = $("mode").value;
  remember("mode", mode === "words" ? "quick" : mode);
  if (profile) advance();
});
$("tokens").addEventListener("change", () => task(() => openToken($("tokens").value)));
$("skip").onclick = () => task(advance);
$("add-custom").onclick = () => task(() => {
  const custom = $("custom").value.trim().normalize("NFC");
  if (!custom || /\s|\p{C}/u.test(custom)) throw new Error("Введите символ или сочетание без пробелов.");
  openToken(custom);
});
$("undo").onclick = () => task(() => { strokes.pop(); draft(); draw(); });
$("clear").onclick = () => task(() => { strokes = []; draft(); draw(); });
$("rewrite").onclick = () => task(() => {
  rewriteId = $("variants").value;
  strokes = [];
  draft();
  draw();
  status("Запишите вариант заново и сохраните его.");
});

$("save").onclick = () => task(async () => {
  if (!strokes.length) return;
  // randomUUID is unavailable on some tablets over local HTTP.
  const id = rewriteId ?? Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, "0")).join("");
  rewriteId = id;
  draft();
  const sample = {id, strokes};
  await api("sample", {name: profile.name, token, sample, collection: engine});
  const list = profile.samples[token] ??= [];
  const index = list.findIndex(previous => previous.id === id);
  if (index === -1) list.push(sample); else list[index] = sample;
  strokes = [];
  rewriteId = null;
  draft();
  status(`Образец «${token}» сохранён.`);
  if (count(token) >= goal() && queue().includes(token)) advance();
  else draw();
});

$("style").addEventListener("submit", event => {
  event.preventDefault();
  task(async () => {
    const style = Object.fromEntries([...new FormData(event.target)].map(([key, val]) => [key, Number(val)]));
    await api("style", {name: profile.name, style, collection: engine});
    profile.style = style;
    status("Настройки почерка сохранены.");
  });
});

$("export").onclick = () => task(async () => {
  const current = await api(profileRoute(profile.name));
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([JSON.stringify(current)], {type: "application/json"}));
  link.href = url;
  link.download = profile.name + ".handwriter.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
});

$("import").onclick = () => $("file").click();
$("file").addEventListener("change", () => task(async () => {
  const file = $("file").files[0];
  if (!file) return;
  $("file").value = "";
  if (file.size > 32 * 1024 * 1024) throw new Error("Файл превышает 32 МиБ.");
  const payload = JSON.parse(await file.text());
  if (names().includes(payload.name)) {
    const alias = window.prompt("Профиль уже существует. Введите новое имя для копии.", payload.name + "-copy");
    if (!alias) return;
    payload.import_as = alias.trim();
  }
  const imported = await api("import", {...payload, collection: engine});
  await refreshProfiles();
  activate(imported);
  status("Профиль импортирован.");
}));

function clearResult() {
  $("preview-image").hidden = true;
  $("download-pdf").hidden = true;
  $("missing").textContent = "";
  $("missing-actions").replaceChildren();
}

async function selectEngine() {
  mode = engine === "diffusion" ? "words" : recall("mode", "quick");
  $("mode").value = mode;
  $("mode").disabled = engine === "diffusion";
  $("variation").hidden = engine === "diffusion";
  $("variation").disabled = engine === "diffusion";
  $("engine").value = engine;
  $("engine-help").textContent = engine === "diffusion"
    ? "Готовая русская скоропись доступна сразу. Для дообучения можно создать отдельный профиль и записать целые слова."
    : "Текст собирается из штрихов выбранного профиля. Чем больше вариантов букв и сочетаний, тем естественнее результат.";
  $("welcome").textContent = engine === "diffusion"
    ? "Создайте нейросетевой профиль, если хотите записывать слова для будущего дообучения."
    : "Создайте профиль, чтобы начать запись.";
  $("welcome").hidden = false;
  $("capture-controls").hidden = true;
  await refreshProfiles();
  const previous = recall(profileKey(), null);
  if (names().includes(previous)) activate(await api(profileRoute(previous)));
}

$("engine").addEventListener("change", () => {
  if (busy || active !== null || jobId) { $("engine").value = engine; return; }
  task(async () => {
    draft();
    profile = null;
    token = null;
    strokes = [];
    rewriteId = null;
    engine = $("engine").value;
    remember("engine", engine);
    clearResult();
    $("render-status").textContent = "";
    await selectEngine();
  });
});

function showMissing(result) {
  const entries = Object.entries(result.missing);
  const actions = $("missing-actions");
  actions.replaceChildren();
  const vector = result.backend === "vector";
  const label = vector ? "Нет образцов" : "Нет в словаре модели";
  $("missing").textContent = entries.length
    ? label + " — " + entries.map(([symbol, count]) => `${symbol} × ${count}`).join(", ")
    : "";
  if (!vector || !result.profile) return;
  for (const [symbol] of entries) {
    if ([...symbol].length > 15 || /[\s\p{C}]/u.test(symbol)) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `Записать «${symbol}»`;
    button.onclick = () => task(async () => {
      if (engine !== "vector") return;
      if (profile?.name !== result.profile) activate(await api(profileRoute(result.profile)));
      openToken(symbol);
      $("capture").scrollIntoView({block: "start"});
      status("Запишите и сохраните образец, затем повторите генерацию.");
    });
    actions.append(button);
  }
}

$("markdown-file").addEventListener("change", event => {
  const input = event.target;
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  task(async () => {
    if (!/\.(md|markdown)$/i.test(file.name)) throw new Error("Выберите файл .md или .markdown.");
    const limit = $("preview-text").maxLength;
    if (file.size > limit * 4 + 3) throw new Error(`Файл превышает лимит в ${limit} символов.`);
    const content = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
    if (content.length > limit) throw new Error(`Файл превышает лимит в ${limit} символов.`);
    $("preview-text").value = content;
    status(`Загружен «${file.name}». Текст можно отредактировать перед генерацией.`);
  });
});

async function trackJob(id) {
  jobId = id;
  $("generate").disabled = true;
  $("cancel-render").hidden = false;
  try {
    while (jobId === id) {
      const result = await api("jobs/" + id);
      if (result.status === "error") throw new Error(result.error);
      if (result.status === "done") {
        const root = "/api/jobs/" + id;
        $("preview-image").src = root + "/preview.svg";
        $("preview-image").hidden = false;
        $("download-pdf").href = root + "/handwriting.pdf";
        $("download-pdf").hidden = false;
        $("render-status").textContent = `Готово · ${result.pages} стр.` +
          (result.backend === "diffusion"
            ? (result.style === "personalized" ? " · дообученный стиль" : " · готовый стиль модели") +
              (result.device ? " · " + result.device.toUpperCase() : "") : "");
        showMissing(result);
        return;
      }
      await new Promise(resolve => setTimeout(resolve, 1200));
    }
  } catch (error) {
    $("render-status").textContent = error.message;
  } finally {
    jobId = null;
    $("generate").disabled = false;
    $("cancel-render").hidden = true;
    remember("render-job", null);
  }
}

$("cancel-render").onclick = () => task(async () => {
  if (jobId) await api("cancel", {id: jobId});
});

$("preview-form").addEventListener("submit", event => {
  event.preventDefault();
  task(async () => {
    if (jobId) return;
    if (engine === "vector" && !profile) throw new Error("Выберите векторный профиль.");
    const form = new FormData(event.target);
    const margin = Number(form.get("margin"));
    const settings = {
      paper: form.get("paper"), paper_color: form.get("paper_color") ?? "#ffffff",
      width_variation: Number(form.get("width_variation") ?? 0),
      height_variation: Number(form.get("height_variation") ?? 0),
      line_variation: Number(form.get("line_variation") ?? 0),
      rule_color: form.get("rule_color") ?? "#cdd9e9", color: form.get("color"), size: Number(form.get("size")),
      leading: Number(form.get("leading")), margin: [margin, margin, margin, margin],
    };
    const result = await api("generate", {
      text: $("preview-text").value, name: profile?.name ?? "", backend: engine,
      seed: Number(form.get("seed")), settings,
    });
    clearResult();
    remember("render-job", result.id);
    $("render-status").textContent = engine === "diffusion"
      ? "Нейросеть генерирует слова. Для нового текста это может занять несколько минут."
      : "Создаём PDF…";
    trackJob(result.id);
  });
});

task(async () => {
  await selectEngine();
  const pending = recall("render-job", null);
  if (pending) trackJob(pending);
});
