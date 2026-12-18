"use strict";

// "browser" mode (static hosting, set by scripts/build_static.py): the model runs in this page with
// onnxruntime-web and photos never leave the device. Otherwise the page talks to python -m udr.app.
const BROWSER_MODE = document.documentElement.dataset.mode === "browser";
const MODEL_URL = document.documentElement.dataset.model || "udr.onnx";
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/ort.min.js";

const STRINGS = {
  en: {
    "skip": "Skip to content",
    "nav.sections": "Sections",
    "nav.how": "How it works",
    "nav.dishes": "Dishes",
    "hero.title": "What's on your plate?",
    "hero.lead": "Upload a photo of an Uzbek or Central Asian dish. You'll see its name in Uzbek, Russian and English, typical calories, main ingredients and how it's cooked.",
    "hero.choose": "Choose a photo",
    "hero.browse": "See all {n} dishes",
    "plate.drop": "Drop a photo here",
    "plate.hint": "or click to choose one. Pasting with {key} works too.",
    "plate.busy": "Looking at your photo…",
    "plate.loading": "Loading the model (first time only)…",
    "result.sure": "{p}% confident",
    "result.unsure.title": "Not sure about this photo",
    "result.unsure.body": "It may show a dish the app doesn't know, or several dishes at once. The closest match is below.",
    "result.notfood.title": "This doesn't look like a dish",
    "result.notfood.body": "Try a photo where the food fills most of the frame.",
    "result.showAnyway": "Show the closest match anyway",
    "result.zeroShot": "There are no training photos of this dish yet, so the app recognizes it from its description only.",
    "result.matches": "Top matches",
    "result.again": "Try another photo",
    "facts.kcal": "kcal per 100 g",
    "facts.portion": "typical portion",
    "facts.portionKcal": "kcal per portion",
    "label.ingredients": "Main ingredients",
    "label.how": "How it's made",
    "label.disclaimer": "Calories are typical values for a standard recipe, not a measurement of your plate.",
    "error.badType.title": "This file can't be read as a photo",
    "error.badType.body": "Use a JPG, PNG or WebP image.",
    "error.tooBig.title": "This photo is too large",
    "error.tooBig.body": "Use a photo smaller than 15 MB.",
    "error.server.title": "The recognizer couldn't process this photo",
    "error.server.body": "Try again, or use another photo.",
    "error.offline.title": "Can't reach the recognizer",
    "error.offline.body": BROWSER_MODE ? "Check your internet connection, then reload this page." : "Check that python -m udr.app is still running, then reload this page.",
    "how.title": "How it works",
    "how.1.title": "You add a photo",
    "how.1.body": "It's resized in your browser and sent only to the computer running this app. Nothing is saved.",
    "how.2.title": "The model compares it with all {n} dishes",
    "how.2.body": "It learned {trained} of them from photos and knows the rest from a written description.",
    "how.3.title": "You get an answer, or an honest \"not sure\"",
    "how.3.body": "If the model is less than {threshold}% confident, it says so and shows the closest matches instead of guessing.",
    "dishes.title": "The {n} dishes it knows",
    "dishes.lead": "Open a dish to see its ingredients and how it's made. Calories are per 100 g.",
    "dishes.searchLabel": "Search dishes",
    "dishes.search": "Search in Uzbek, Russian or English",
    "dishes.empty": "No dish matches \u201c{q}\u201d.",
    "dishes.descOnly": "description only",
    "dishes.kcal": "{n} kcal",
    "close": "Close",
    "footer.about": "A coursework project for the Deep Learning and Computer Vision courses. The model is trained on the Central Asian Food Dataset (Karabay et al., Nutrients, 2023, CC BY-NC 4.0), so it is for non-commercial use only.",
    "footer.source": "Source code on GitHub",
  },
  uz: {
    "skip": "Asosiy qismga o'tish",
    "nav.sections": "Bo'limlar",
    "nav.how": "Qanday ishlaydi",
    "nav.dishes": "Taomlar",
    "hero.title": "Likopchangizda qanday taom?",
    "hero.lead": "O'zbek yoki Markaziy Osiyo taomining rasmini yuklang. Uning o'zbekcha, ruscha va inglizcha nomi, taxminiy kaloriyasi, asosiy tarkibi va qanday tayyorlanishini ko'rasiz.",
    "hero.choose": "Rasm tanlash",
    "hero.browse": "Barcha {n} ta taomni ko'rish",
    "plate.drop": "Rasmni shu yerga tashlang",
    "plate.hint": "yoki bosib tanlang. {key} bilan qo'yish ham mumkin.",
    "plate.busy": "Rasm tekshirilmoqda…",
    "plate.loading": "Model yuklanmoqda (faqat bir marta)…",
    "result.sure": "{p}% ishonch",
    "result.unsure.title": "Bu rasmga ishonchim komil emas",
    "result.unsure.body": "Rasmda ro'yxatda yo'q taom yoki bir nechta taom bo'lishi mumkin. Eng yaqin variant quyida.",
    "result.notfood.title": "Bu taomga o'xshamaydi",
    "result.notfood.body": "Taom kadrning katta qismini egallagan rasm yuklang.",
    "result.showAnyway": "Baribir eng yaqin taomni ko'rsatish",
    "result.zeroShot": "Bu taom uchun hali o'quv rasmlari yo'q, shuning uchun u faqat tavsifi bo'yicha aniqlanadi.",
    "result.matches": "Eng yaqin variantlar",
    "result.again": "Boshqa rasm yuklash",
    "facts.kcal": "kkal, 100 g da",
    "facts.portion": "odatiy porsiya",
    "facts.portionKcal": "kkal, bir porsiyada",
    "label.ingredients": "Asosiy tarkibi",
    "label.how": "Tayyorlanishi",
    "label.disclaimer": "Kaloriya standart retsept bo'yicha o'rtacha qiymat, aynan shu likopcha o'lchovi emas.",
    "error.badType.title": "Bu faylni rasm sifatida o'qib bo'lmadi",
    "error.badType.body": "JPG, PNG yoki WebP rasm yuklang.",
    "error.tooBig.title": "Rasm juda katta",
    "error.tooBig.body": "15 MB dan kichik rasm yuklang.",
    "error.server.title": "Bu rasmni qayta ishlab bo'lmadi",
    "error.server.body": "Qayta urinib ko'ring yoki boshqa rasm yuklang.",
    "error.offline.title": "Aniqlovchi bilan aloqa yo'q",
    "error.offline.body": BROWSER_MODE ? "Internet aloqasini tekshiring va sahifani yangilang." : "python -m udr.app ishlab turganini tekshiring va sahifani yangilang.",
    "how.title": "Qanday ishlaydi",
    "how.1.title": "Siz rasm yuklaysiz",
    "how.1.body": "Rasm brauzeringizda kichraytiriladi va faqat ilova ishlayotgan kompyuterga yuboriladi. Hech narsa saqlanmaydi.",
    "how.2.title": "Model uni {n} ta taomning har biri bilan solishtiradi",
    "how.2.body": "Ulardan {trained} tasini rasmlar orqali o'rgangan, qolganlarini esa yozma tavsifi bo'yicha taniydi.",
    "how.3.title": "Javob yoki halol \u00abbilmayman\u00bb",
    "how.3.body": "Model {threshold}% dan kam ishonsa, taxmin qilish o'rniga buni aytadi va eng yaqin variantlarni ko'rsatadi.",
    "dishes.title": "U taniydigan {n} ta taom",
    "dishes.lead": "Tarkibi va tayyorlanishini ko'rish uchun taomni oching. Kaloriya 100 g uchun.",
    "dishes.searchLabel": "Taomlarni qidirish",
    "dishes.search": "O'zbek, rus yoki ingliz tilida qidiring",
    "dishes.empty": "\u00ab{q}\u00bb bo'yicha taom topilmadi.",
    "dishes.descOnly": "faqat tavsif",
    "dishes.kcal": "{n} kkal",
    "close": "Yopish",
    "footer.about": "Deep Learning va Computer Vision kurslari uchun o'quv loyihasi. Model Central Asian Food Dataset (Karabay va boshq., Nutrients, 2023, CC BY-NC 4.0) asosida o'qitilgan, shuning uchun faqat notijorat maqsadlarda foydalanish mumkin.",
    "footer.source": "GitHub'dagi manba kodi",
  },
};

const MAX_SIDE = 1280; // longest side of the photo sent to the server; the model looks at 224 px
const PASTE_KEY = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent) ? "\u2318V" : "Ctrl+V";

const state = {
  lang: "en",
  catalog: null,
  byId: new Map(),
  result: null, // {verdict, food_probability, top: [{id, p}]}
  error: null, // key under error.*
  selected: null,
  showAnyway: false,
  run: 0,
  photoUrl: null,
  sheetDish: null, // dish shown in the dish sheet
};

const $ = (sel) => document.querySelector(sel);
const plate = $("#plate");
const photo = $("#photo");
const fileInput = $("#file");
const resultBox = $("#result");
const sheet = $("#sheet");
const search = $("#search");

function t(key, vars = {}) {
  const text = STRINGS[state.lang][key] ?? STRINGS.en[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (_, name) => String(vars[name] ?? globals()[name] ?? ""));
}

function globals() {
  const model = state.catalog?.model;
  return {
    n: state.catalog?.dishes.length ?? "",
    trained: model?.trained ?? "",
    threshold: model ? Math.round(model.threshold * 100) : "",
    key: PASTE_KEY,
  };
}

/* Small DOM builder: h("p", {class: "x"}, "text", child). Falsy children are skipped. */
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    el.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

const percent = (p) => (p < 0.01 ? "<1" : String(Math.round(p * 100)));
const formatNumber = (n) => new Intl.NumberFormat(state.lang === "uz" ? "uz-Latn" : "en").format(n);
const normalize = (s) => s.toLowerCase().replace(/[\u02bb\u02bc\u2018\u2019`]/g, "'").trim();

/* Plate rim: a ring of almond (bodom) petals as on Rishtan ceramics. */
function buildRim() {
  const svg = $("#rim");
  const ns = "http://www.w3.org/2000/svg";
  const add = (tag, attrs) => {
    const el = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    svg.append(el);
  };
  add("circle", { class: "rim__base", cx: 200, cy: 200, r: 199 });
  add("circle", { class: "rim__lip", cx: 200, cy: 200, r: 193 });
  for (let i = 0; i < 20; i++) {
    const turn = `rotate(${i * 18} 200 200)`;
    add("path", { class: "rim__petal", d: "M200 13C215 25 216 40 200 49C184 40 185 25 200 13Z", transform: turn });
    add("circle", { class: "rim__seed", cx: 200, cy: 35, r: 4.5, transform: turn });
    add("circle", { class: "rim__dot", cx: 200, cy: 26, r: 3, transform: `rotate(${i * 18 + 9} 200 200)` });
  }
  add("circle", { class: "rim__band", cx: 200, cy: 200, r: 150 });
}

function applyStatic() {
  document.documentElement.lang = state.lang;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-placeholder]")) el.placeholder = t(el.dataset.i18nPlaceholder);
  for (const el of document.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", t(el.dataset.i18nAria));
  for (const btn of document.querySelectorAll("[data-lang]")) btn.setAttribute("aria-pressed", String(btn.dataset.lang === state.lang));
}

function setLang(lang) {
  state.lang = lang;
  localStorage.setItem("udr-lang", lang);
  if (!state.catalog) return;
  applyStatic();
  renderMenu();
  if (!resultBox.hidden) renderResult();
  if (sheet.open) openSheet(state.sheetDish);
}

/* Dish label: used for the recognized dish and in the dish sheet. p = null leaves out the confidence. */
function labelEl(dish, p, headingId) {
  return h("article", { class: "label" },
    p !== null && h("p", { class: "label__meter" },
      h("span", { class: "meter", style: `--p:${p}` }, h("span")),
      t("result.sure", { p: percent(p) })),
    h("h2", { class: "label__name", id: headingId, tabindex: "-1", lang: "uz" }, dish.uz),
    h("p", { class: "label__alt" }, h("span", { lang: "ru" }, dish.ru), h("span", { lang: "en" }, dish.en)),
    !dish.trained && h("p", { class: "label__note" }, t("result.zeroShot")),
    h("dl", { class: "facts" },
      h("div", null, h("dt", null, t("facts.kcal")), h("dd", null, formatNumber(dish.kcal))),
      h("div", null, h("dt", null, t("facts.portion")), h("dd", null, `${formatNumber(dish.serving_g)} g`)),
      h("div", null, h("dt", null, t("facts.portionKcal")), h("dd", null, `\u2248${formatNumber(dish.kcal_serving)}`))),
    h("h3", null, t("label.ingredients")),
    h("p", { class: "label__text", lang: "uz" }, capitalize(dish.ingredients.join(", "))),
    h("h3", null, t("label.how")),
    state.lang === "uz"
      ? h("p", { class: "label__text", lang: "uz" }, dish.how_uz)
      : h("p", { class: "label__text" }, dish.how),
    h("p", { class: "label__fine" }, t("label.disclaimer")));
}

const capitalize = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function verdictEl(kind, key, extra) {
  return h("div", { class: `verdict verdict--${kind}`, role: kind === "error" ? "alert" : "status", tabindex: "-1" },
    h("strong", null, t(`${key}.title`)),
    h("p", null, t(`${key}.body`)),
    extra);
}

const againButton = () => h("button", { class: "btn btn--primary", type: "button", "data-action": "choose" }, t("result.again"));

function matchesEl(top) {
  return h("section", { class: "matches", "aria-labelledby": "matches-title" },
    h("h3", { id: "matches-title" }, t("result.matches")),
    h("ol", null, top.map(({ id, p }) => {
      const dish = state.byId.get(id);
      return h("li", null, h("button", {
        class: "match", type: "button", "data-match": id, "aria-pressed": String(id === state.selected),
      },
        h("span", null, h("span", { class: "match__name", lang: "uz" }, dish.uz),
          h("span", { class: "match__sub" }, state.lang === "uz" ? dish.ru : dish.en)),
        h("span", { class: "match__pct" }, `${percent(p)}%`),
        h("span", { class: "match__bar", "aria-hidden": "true" }, h("span", { style: `--p:${p}` }))));
    })));
}

function renderResult(focus) {
  const { result, error } = state;
  const parts = [];
  if (error) {
    parts.push(verdictEl("error", `error.${error}`), h("div", null, againButton()));
  } else if (result.verdict === "not_food" && !state.showAnyway) {
    parts.push(
      verdictEl("notfood", "result.notfood",
        h("button", { class: "link", type: "button", "data-action": "show-anyway" }, t("result.showAnyway"))),
      h("div", null, againButton()));
  } else {
    if (result.verdict === "unsure") parts.push(verdictEl("unsure", "result.unsure"));
    if (result.verdict === "not_food") parts.push(verdictEl("notfood", "result.notfood"));
    const pick = result.top.find((m) => m.id === state.selected);
    parts.push(labelEl(state.byId.get(pick.id), pick.p, "result-title"), matchesEl(result.top), h("div", null, againButton()));
  }
  resultBox.replaceChildren(...parts);
  $("#top").dataset.mode = "result";
  $(".intro").hidden = true;
  resultBox.hidden = false;

  if (focus === "heading") {
    ($("#result-title") || resultBox.querySelector(".verdict"))?.focus?.({ preventScroll: true });
    if (matchMedia("(max-width: 900px)").matches) $("#top").scrollIntoView({ block: "start" });
  } else if (focus) {
    resultBox.querySelector(`[data-match="${CSS.escape(focus)}"]`)?.focus();
  }
}

function setPhoto(blob) {
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photoUrl = URL.createObjectURL(blob);
  photo.onerror = clearPhoto; // a format the browser can't show; the server may still read it
  photo.src = state.photoUrl;
  photo.hidden = false;
  plate.dataset.photo = "";
}

function clearPhoto() {
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photoUrl = null;
  photo.hidden = true;
  photo.removeAttribute("src");
  delete plate.dataset.photo;
}

function setPlate(mode) {
  plate.dataset.state = mode;
  plate.querySelector(".plate__well").setAttribute("aria-busy", String(mode === "busy"));
}

/* Shrinks the photo and applies its EXIF rotation in the browser. Falls back to the original file. */
async function prepare(file) {
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff"; // transparent PNGs get a white background, not black
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return await new Promise((resolve, reject) =>
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("encode"))), "image/jpeg", 0.9));
  } catch {
    return file;
  }
}

async function recognize(file) {
  if (!state.catalog) return;
  if (sheet.open) sheet.close();
  const run = ++state.run;
  if (file.type && !file.type.startsWith("image/")) return fail("badType");
  setPlate("busy");
  const blob = await prepare(file);
  if (run !== state.run) return;
  setPhoto(blob);
  if (BROWSER_MODE) {
    let result;
    try {
      result = await predictInBrowser(blob, run);
    } catch (err) {
      console.error(err);
      if (run === state.run) fail(err && err.code === "offline" ? "offline" : "server");
      return;
    }
    if (run !== state.run) return;
    Object.assign(state, { result, error: null, selected: result.top[0].id, showAnyway: false });
    setPlate("done");
    renderResult("heading");
    return;
  }
  let response;
  try {
    response = await fetch("/api/predict", {
      method: "POST",
      body: blob,
      headers: { "Content-Type": blob.type || "application/octet-stream" },
    });
  } catch {
    if (run === state.run) fail("offline");
    return;
  }
  if (run !== state.run) return;
  if (!response.ok) {
    const code = (await response.json().catch(() => ({}))).detail;
    if (run === state.run) fail(code === "too_large" ? "tooBig" : code === "not_image" ? "badType" : "server");
    return;
  }
  const result = await response.json();
  if (run !== state.run) return;
  Object.assign(state, { result, error: null, selected: result.top[0].id, showAnyway: false });
  setPlate("done");
  renderResult("heading");
}

/* ---------- in-browser inference (static hosting) ---------- */
let sessionPromise = null;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(Object.assign(new Error("script"), { code: "offline" }));
    document.head.append(s);
  });
}

function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      if (!window.ort) await loadScript(ORT_URL);
      ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
      // keep the 170 MB model in the Cache API so later visits start at once, even offline
      const cache = "caches" in window ? await caches.open("udr-model").catch(() => null) : null;
      if (cache) {  // drop older models (their URLs carry another ?v= fingerprint) and old cache names
        const current = new URL(MODEL_URL, location.href).href;
        for (const req of await cache.keys().catch(() => [])) if (req.url !== current) cache.delete(req);
        ["udr-model-v1", "udr-model-v2"].forEach((name) => caches.delete(name).catch(() => {}));
      }
      let response = cache && (await cache.match(MODEL_URL));
      if (!response) {
        response = await fetch(MODEL_URL).catch(() => null);
        if (!response || !response.ok) throw Object.assign(new Error("model"), { code: "offline" });
        if (cache) await cache.put(MODEL_URL, response.clone()).catch(() => {});
      }
      const bytes = new Uint8Array(await response.arrayBuffer());
      return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    })();
    sessionPromise.catch(() => { sessionPromise = null; });
  }
  return sessionPromise;
}

/* Same steps as open_clip's preprocessing: center square crop, 224 px, CLIP mean/std, CHW float32. */
async function toTensor(blob) {
  const { input: size, mean, std } = state.catalog.model;
  const bitmap = await createImageBitmap(blob);
  const side = Math.min(bitmap.width, bitmap.height);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2, side, side, 0, 0, size, size);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[c * plane + i] = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];
  }
  return new ort.Tensor("float32", out, [1, 3, size, size]);
}

async function predictInBrowser(blob, run) {
  const busy = plate.querySelector(".plate__busy");
  if (!sessionPromise && busy) busy.textContent = t("plate.loading");
  let session;
  try {
    session = await getSession();
  } finally {
    if (busy) busy.textContent = t("plate.busy");
  }
  if (run !== state.run) return null;
  const output = await session.run({ pixels: await toTensor(blob) });
  const probs = output.probs.data;
  const food = output.food.data[0];
  const { threshold, food_threshold: foodThreshold } = state.catalog.model;
  const top = Array.from(probs, (p, i) => ({ id: state.catalog.dishes[i].id, p }))
    .sort((a, b) => b.p - a.p).slice(0, 5);
  const verdict = food < foodThreshold ? "not_food" : top[0].p < threshold ? "unsure" : "ok";
  return { verdict, food_probability: food, top };
}

function fail(code) {
  if (code === "badType" || code === "tooBig") clearPhoto();
  Object.assign(state, { error: code, result: null });
  setPlate(plate.dataset.photo === undefined ? "empty" : "done");
  renderResult("heading");
}

function renderMenu() {
  const raw = search.value.trim();
  const q = normalize(raw);
  const dishes = state.catalog.dishes
    .filter((d) => !q || d.search.includes(q))
    .sort((a, b) => a.uz.localeCompare(b.uz, state.lang === "uz" ? "uz" : "en"));
  $("#menu").replaceChildren(...dishes.map((d) => h("li", null,
    h("button", { class: "dish-row", type: "button", "data-dish": d.id },
      h("span", { class: "dish-row__line" },
        h("span", { class: "dish-row__name", lang: "uz" }, d.uz),
        !d.trained && h("span", { class: "tag" }, t("dishes.descOnly")),
        h("span", { class: "dish-row__leader", "aria-hidden": "true" }),
        h("span", { class: "dish-row__kcal" }, t("dishes.kcal", { n: formatNumber(d.kcal) }))),
      h("span", { class: "dish-row__sub", lang: state.lang === "uz" ? "ru" : "en" }, state.lang === "uz" ? d.ru : d.en)))));
  const empty = $("#menu-empty");
  empty.hidden = dishes.length > 0;
  empty.textContent = dishes.length ? "" : t("dishes.empty", { q: raw });
}

function openSheet(id) {
  state.sheetDish = id;
  $("#sheet-body").replaceChildren(labelEl(state.byId.get(id), null, "sheet-title"));
  if (!sheet.open) sheet.showModal();
}

function bindEvents() {
  document.addEventListener("click", (event) => {
    const target = event.target.closest("[data-action], [data-match], [data-dish], [data-lang]");
    if (!target) return;
    const { action, match, dish, lang } = target.dataset;
    if (action === "choose") fileInput.click();
    else if (action === "close-sheet") sheet.close();
    else if (action === "show-anyway") {
      state.showAnyway = true;
      renderResult("heading");
    } else if (match) {
      state.selected = match;
      renderResult(match);
    } else if (dish) openSheet(dish);
    else if (lang && lang !== state.lang) setLang(lang);
  });

  // a click on the backdrop lands on the <dialog> itself, a click on its content does not
  sheet.addEventListener("click", (event) => { if (event.target === sheet) sheet.close(); });

  fileInput.addEventListener("change", () => {
    const [file] = fileInput.files;
    fileInput.value = "";
    if (file) recognize(file);
  });

  const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
  let dragDepth = 0;
  document.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    dragDepth += 1;
    plate.classList.add("is-drag");
  });
  document.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) plate.classList.remove("is-drag");
  });
  document.addEventListener("dragover", (event) => { if (hasFiles(event)) event.preventDefault(); });
  document.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dragDepth = 0;
    plate.classList.remove("is-drag");
    const files = [...event.dataTransfer.files];
    const file = files.find((f) => f.type.startsWith("image/")) || files[0];
    if (file) recognize(file);
  });

  document.addEventListener("paste", (event) => {
    const item = [...(event.clipboardData?.items || [])].find((i) => i.kind === "file" && i.type.startsWith("image/"));
    if (!item) return;
    event.preventDefault();
    recognize(item.getAsFile());
  });

  search.addEventListener("input", renderMenu);
}

async function init() {
  const saved = localStorage.getItem("udr-lang");
  state.lang = saved in STRINGS ? saved : (navigator.language || "").toLowerCase().startsWith("uz") ? "uz" : "en";
  buildRim();
  bindEvents();
  try {
    const response = await fetch(BROWSER_MODE ? "catalog.json" : "/api/catalog");
    if (!response.ok) throw new Error(String(response.status));
    state.catalog = await response.json();
  } catch {
    applyStatic();
    fail("offline");
    return;
  }
  for (const d of state.catalog.dishes) {
    d.search = normalize([d.id, d.uz, d.ru, d.en, ...d.keywords].join(" "));
    state.byId.set(d.id, d);
  }
  applyStatic();
  renderMenu();
}

init();
