const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const code = fs.readFileSync(path.join(__dirname, "../handwriter/capture.js"), "utf8");

function mount(storage, api) {
  const elements = new Map();
  const canvasContext = new Proxy({}, {get: () => () => {}});
  const element = id => {
    if (!elements.has(id)) elements.set(id, {
      value: "",
      listeners: {},
      classList: {toggle() {}},
      elements: {letter_gap: {}, word_gap: {}, slant: {}},
      addEventListener(name, callback) { this.listeners[name] = callback; },
      replaceChildren() {},
      append() {},
      click() { return this.onclick(); },
      getContext() { return canvasContext; },
      getBoundingClientRect() { return {left: 0, top: 0, width: 640, height: 280}; },
      setPointerCapture() {},
    });
    return elements.get(id);
  };
  vm.runInNewContext(code, {
    document: {getElementById: element},
    localStorage: {getItem: key => storage.get(key), setItem: (key, val) => storage.set(key, val)},
    fetch: api,
    Option: function Option() {},
    FormData: function FormData(form) { return form; },
    crypto: require("node:crypto").webcrypto,
  });
  return element;
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test("stylus capture restores the draft, undoes a stroke and advances after saving", async () => {
  const storage = new Map([["handwriter:profile", '"me"']]);
  const profile = {name: "me", style: {letter_gap: .1, word_gap: .55, slant: 0}, samples: {}};
  const saves = [];
  const api = async (route, request) => {
    if (route === "/api/profiles") return {ok: true, json: async () => ({
      profiles: ["me"], quick: ["а", "б"], full: ["а", "б", "ст"],
    })};
    if (route === "/api/profile/me") return {ok: true, json: async () => structuredClone(profile)};
    assert.equal(route, "/api/sample");
    saves.push(JSON.parse(request.body));
    return {ok: true, json: async () => ({count: 1})};
  };
  const draw = (element, y) => {
    const listeners = element("pad").listeners;
    const pen = {pointerType: "pen", pointerId: 1, button: 0, clientY: y, preventDefault() {}};
    listeners.pointerdown({...pen, clientX: 30, timeStamp: 2, pressure: .2});
    listeners.pointermove({...pen, clientX: 40, timeStamp: 3, pressure: .6});
    listeners.pointerup({...pen, type: "pointerup", clientX: 44, timeStamp: 4, pressure: 0});
  };

  let element = mount(storage, api);
  await tick();
  assert.equal(element("token").textContent, "а");
  draw(element, 120);
  draw(element, 180);
  element = mount(storage, api);
  await tick();
  assert.equal(element("save").disabled, false);
  await element("undo").click();
  await element("save").click();

  assert.equal(saves.length, 1);
  assert.equal(saves[0].token, "а");
  assert.deepEqual(saves[0].sample.strokes, [[[30, 120, 2, .2], [40, 120, 3, .6], [44, 120, 4, 0]]]);
  assert.equal(element("token").textContent, "б");
});

test("neural mode generates with the built-in profile and exposes the PDF", async () => {
  const submissions = [];
  const api = async (route, request) => {
    if (route === "/api/profiles") return {ok: true, json: async () => ({
      profiles: ["letters"], neural: ["words"], quick: ["а"], words: ["рукопись"],
    })};
    if (route === "/api/generate") {
      submissions.push(JSON.parse(request.body));
      return {ok: true, json: async () => ({id: "test-job"})};
    }
    assert.equal(route, "/api/jobs/test-job");
    return {ok: true, json: async () => ({
      status: "done", pages: 1, missing: {}, backend: "diffusion", style: "pretrained", device: "cpu",
    })};
  };
  const element = mount(new Map(), api);
  await tick();
  element("engine").value = "diffusion";
  element("engine").listeners.change();
  await tick();
  assert.equal(element("mode").value, "words");
  element("preview-text").value = "рукопись";
  const settings = new Map(Object.entries({
    paper: "grid", color: "#223b78", size: "3.1", leading: "8", margin: "18", seed: "42",
  }));
  element("preview-form").listeners.submit({preventDefault() {}, target: settings});
  await tick();
  assert.equal(submissions[0].backend, "diffusion");
  assert.equal(submissions[0].name, "");
  assert.equal(element("download-pdf").href, "/api/jobs/test-job/handwriting.pdf");
  assert.match(element("render-status").textContent, /готовый стиль модели.*CPU/);
});
