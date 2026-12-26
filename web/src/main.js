import * as ort from "onnxruntime-web/wasm";
import { fitWithin, IMG_SIZE, imageToTensor, loadImage } from "./image.js";
import {
  closestSimilarities,
  GRID,
  highlightAlpha,
  highlightStrength,
  hottestPatch,
  MAX_REFS,
  MIN_REFS,
  PATCHES,
  patchDistances,
} from "./patches.js";

// More threads need cross-origin isolation headers
ort.env.wasm.numThreads = 1;

const PHOTO_SIDE = 896;
const THUMB_SIDE = 240;
const HINT = "Drag or hover across the photo to inspect patch distances (32x32 grid).";

const byId = (id) => document.getElementById(id);
const photoCanvas = byId("photo-canvas");
const overlayCanvas = byId("overlay-canvas");
const photoCtx = photoCanvas.getContext("2d");
const overlayCtx = overlayCanvas.getContext("2d");
const stage = byId("stage-wrap");
const patchCaption = byId("patch-caption");
const statusLine = byId("status-line");
const exampleSets = byId("example-sets");
const testChoices = byId("test-choices");
const refTitle = byId("ref-title");
const refStrip = byId("ref-strip");
const testFileInput = byId("test-file-input");
const refFileInput = byId("ref-file-input");
const clearRefsBtn = byId("clear-refs-btn");
const toggleMapBtn = byId("toggle-map-btn");

let session = null;
let examples = [];
let activeExample = null;
let activeTestIdx = 0;
let refs = []; // { id, thumb, feats, dim }
let nextRefId = 1;
let currentTest = null; // { feats, dim, ms, similarities: Map of ref id to Float32Array }
let currentDists = null;
let showHighlight = true;
let hoverPatch = -1;
let busy = true;

if (import.meta.env.DEV) {
  window.__multaDebug = {
    getLastDistances: () => (currentDists ? Array.from(currentDists) : null),
    getRefCount: () => refs.length,
  };
}

const nextFrame = () => new Promise((resolve) => setTimeout(resolve));

function updateControls() {
  for (const el of document.querySelectorAll("button, input")) {
    if (el !== toggleMapBtn) el.disabled = busy;
  }
}

// One task at a time, controls are disabled meanwhile
async function runTask(task, errorPrefix) {
  if (busy) return;
  busy = true;
  updateControls();
  try {
    await task();
  } catch (err) {
    statusLine.textContent = `${errorPrefix}: ${err.message}.`;
  } finally {
    busy = false;
    updateControls();
  }
}

async function extractFeatures(image) {
  const input = new ort.Tensor("float32", imageToTensor(image), [1, 3, IMG_SIZE, IMG_SIZE]);
  const t0 = performance.now();
  const { patches } = await session.run({ image: input });
  return { feats: new Float32Array(patches.data), dim: patches.dims[2], ms: performance.now() - t0 };
}

function setStageSize(width, height) {
  for (const canvas of [photoCanvas, overlayCanvas]) {
    canvas.width = width;
    canvas.height = height;
  }
  stage.style.aspectRatio = `${width} / ${height}`;
}

async function setTestPhoto(image) {
  const features = await extractFeatures(image);
  const photo = fitWithin(image, PHOTO_SIDE);
  image.close?.();
  setStageSize(photo.width, photo.height);
  photoCtx.drawImage(photo, 0, 0);
  currentTest = { ...features, similarities: new Map() };
  currentDists = null;
}

async function addRef(image) {
  const { feats, dim } = await extractFeatures(image);
  const thumb = fitWithin(image, THUMB_SIDE);
  image.close?.();
  thumb.setAttribute("role", "img");
  thumb.setAttribute("aria-label", "Intact reference");
  refs.push({ id: nextRefId++, thumb, feats, dim });
  renderRefs();
}

function clearTest() {
  currentTest = null;
  currentDists = null;
  setStageSize(IMG_SIZE, IMG_SIZE);
}

function drawOverlay() {
  const { width, height } = overlayCanvas;
  const cellW = width / GRID;
  const cellH = height / GRID;
  const px = Math.max(width, height) / IMG_SIZE;
  overlayCtx.clearRect(0, 0, width, height);
  if (!currentDists) return;

  if (showHighlight) {
    const small = document.createElement("canvas");
    small.width = GRID;
    small.height = GRID;
    const smallCtx = small.getContext("2d");
    const pixels = smallCtx.createImageData(GRID, GRID);
    for (let p = 0; p < PATCHES; p++) {
      const strength = highlightStrength(currentDists[p]);
      pixels.data[p * 4] = 210;
      pixels.data[p * 4 + 1] = Math.round(45 + 65 * (1 - strength));
      pixels.data[p * 4 + 2] = Math.round(125 * (1 - 0.3 * strength));
      pixels.data[p * 4 + 3] = Math.round(highlightAlpha(currentDists[p]) * 255);
    }
    smallCtx.putImageData(pixels, 0, 0);
    overlayCtx.imageSmoothingEnabled = true;
    overlayCtx.imageSmoothingQuality = "high";
    overlayCtx.drawImage(small, 0, 0, width, height);

    const hot = hottestPatch(currentDists);
    overlayCtx.strokeStyle = `rgba(255, 255, 255, ${0.5 + 0.42 * highlightStrength(currentDists[hot])})`;
    overlayCtx.lineWidth = 2 * px;
    overlayCtx.beginPath();
    overlayCtx.arc(
      ((hot % GRID) + 0.5) * cellW,
      (Math.floor(hot / GRID) + 0.5) * cellH,
      Math.max(cellW, cellH) * 0.9,
      0,
      Math.PI * 2,
    );
    overlayCtx.stroke();
  }

  if (hoverPatch >= 0) {
    overlayCtx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    overlayCtx.lineWidth = 1.5 * px;
    overlayCtx.strokeRect((hoverPatch % GRID) * cellW, Math.floor(hoverPatch / GRID) * cellH, cellW, cellH);
  }
}

function renderResult() {
  drawOverlay();
  if (currentDists && hoverPatch >= 0) {
    const row = Math.floor(hoverPatch / GRID) + 1;
    const col = (hoverPatch % GRID) + 1;
    patchCaption.textContent = `Patch (${row}, ${col}): distance ${currentDists[hoverPatch].toFixed(3)} to the closest intact patch.`;
  } else {
    patchCaption.textContent = HINT;
  }
}

async function compare(note = "") {
  let ms = 0;
  if (currentTest && refs.length >= MIN_REFS) {
    const missing = refs.filter((r) => !currentTest.similarities.has(r.id));
    for (const [i, ref] of missing.entries()) {
      statusLine.textContent = `Comparing with intact photo ${i + 1} of ${missing.length}...`;
      await nextFrame();
      const t0 = performance.now();
      currentTest.similarities.set(ref.id, closestSimilarities(currentTest.feats, ref.feats, ref.dim));
      ms += performance.now() - t0;
    }
  }
  currentDists = currentTest ? patchDistances(refs.map((r) => currentTest.similarities.get(r.id))) : null;
  renderResult();

  if (currentDists) {
    const peak = currentDists[hottestPatch(currentDists)].toFixed(3);
    const time = ms ? ` (${Math.round(currentTest.ms + ms)} ms)` : "";
    statusLine.textContent = `Compared with ${refs.length} intact photos. Peak patch distance: ${peak}${time}.`;
  } else if (refs.length < MIN_REFS) {
    const then = currentTest ? "to compare your test photo" : "first, then a test photo";
    statusLine.textContent = `Add at least ${MIN_REFS} intact photos ${then} (${refs.length} of ${MIN_REFS}).`;
  } else {
    statusLine.textContent = `${refs.length} intact photos ready. Add a test photo to compare.`;
  }
  if (note) statusLine.textContent += ` ${note}`;
}

function actionButton(label, active, onClick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = active ? "action-link active" : "action-link";
  btn.setAttribute("aria-pressed", String(active));
  btn.disabled = busy;
  btn.textContent = label;
  btn.addEventListener("click", onClick);
  return btn;
}

function renderChoices() {
  exampleSets.replaceChildren(
    ...examples.map((ex) => actionButton(ex.label, ex === activeExample, () => loadExample(ex))),
    actionButton("Own object", !activeExample, () =>
      runTask(async () => {
        useOwnObject();
        await compare();
      }, "Could not reset"),
    ),
  );
  testChoices.replaceChildren(
    ...(activeExample?.tests ?? []).map((t, i) =>
      actionButton(t.label, i === activeTestIdx, () => loadExampleTest(i)),
    ),
  );
}

function renderRefs() {
  refTitle.textContent = `Intact reference photos (${refs.length}/${MAX_REFS})`;
  refStrip.replaceChildren(
    ...refs.map((ref) => {
      const wrap = document.createElement("div");
      wrap.className = "thumb-wrap";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thumb-remove";
      btn.disabled = busy;
      btn.title = "Remove photo";
      btn.setAttribute("aria-label", "Remove intact photo");
      btn.textContent = "×";
      btn.addEventListener("click", () =>
        runTask(async () => {
          refs = refs.filter((r) => r !== ref);
          currentTest?.similarities.delete(ref.id);
          renderRefs();
          await compare();
        }, "Could not remove photo"),
      );
      wrap.append(ref.thumb, btn);
      return wrap;
    }),
  );
}

function useOwnObject() {
  activeExample = null;
  refs = [];
  clearTest();
  renderChoices();
  renderRefs();
  renderResult();
}

function loadExampleTest(idx) {
  return runTask(async () => {
    statusLine.textContent = "Running model in browser...";
    await setTestPhoto(await loadImage(activeExample.tests[idx].src));
    activeTestIdx = idx;
    renderChoices();
    await compare();
  }, "Could not load photo");
}

function loadExample(example) {
  return runTask(async () => {
    useOwnObject();
    activeExample = example;
    activeTestIdx = 0;
    renderChoices();
    await setTestPhoto(await loadImage(example.tests[0].src));
    for (const [i, src] of example.intact.entries()) {
      statusLine.textContent = `Reading intact photo ${i + 1} of ${example.intact.length}...`;
      await addRef(await loadImage(src));
    }
    await compare();
  }, "Could not load example");
}

refFileInput.addEventListener("change", () => {
  const files = Array.from(refFileInput.files);
  refFileInput.value = "";
  if (!files.length) return;
  runTask(async () => {
    const failed = [];
    let used = 0;
    for (const file of files) {
      if (!activeExample && refs.length >= MAX_REFS) break;
      used++;
      statusLine.textContent = `Reading intact photo ${used} of ${files.length}...`;
      try {
        const image = await loadImage(file);
        if (activeExample) useOwnObject();
        await addRef(image);
      } catch {
        failed.push(file.name);
      }
    }
    const notes = [];
    if (failed.length) notes.push(`Could not read ${failed.join(", ")}.`);
    if (used < files.length) notes.push(`Only ${MAX_REFS} photos fit, ${files.length - used} left out.`);
    await compare(notes.join(" "));
  }, "Could not add photos");
});

testFileInput.addEventListener("change", () => {
  const file = testFileInput.files[0];
  testFileInput.value = "";
  if (!file) return;
  runTask(async () => {
    statusLine.textContent = "Running model in browser...";
    const image = await loadImage(file);
    if (activeExample) useOwnObject();
    await setTestPhoto(image);
    await compare();
  }, `Could not read ${file.name}`);
});

clearRefsBtn.addEventListener("click", () =>
  runTask(async () => {
    refs = [];
    currentTest?.similarities.clear();
    renderRefs();
    await compare();
  }, "Could not clear photos"),
);

toggleMapBtn.addEventListener("click", () => {
  showHighlight = !showHighlight;
  toggleMapBtn.textContent = showHighlight ? "Hide highlight" : "Show highlight";
  drawOverlay();
});

function inspectPatch(e) {
  const rect = stage.getBoundingClientRect();
  const cell = (pos, size) => Math.max(0, Math.min(GRID - 1, Math.floor((pos / size) * GRID)));
  hoverPatch = cell(e.clientY - rect.top, rect.height) * GRID + cell(e.clientX - rect.left, rect.width);
  renderResult();
}

stage.addEventListener("pointermove", inspectPatch);
stage.addEventListener("pointerdown", inspectPatch);
stage.addEventListener("pointerleave", () => {
  hoverPatch = -1;
  renderResult();
});

async function init() {
  updateControls();
  try {
    const [exampleList, model] = await Promise.all([
      fetch("./examples/index.json").then((r) => {
        if (!r.ok) throw new Error(`the example list returned ${r.status}`);
        return r.json();
      }),
      ort.InferenceSession.create("./model/student.onnx", { executionProviders: ["wasm"] }),
    ]);
    examples = exampleList;
    session = model;
  } catch (err) {
    statusLine.textContent = `Could not load the demo: ${err.message}. Please reload the page.`;
    return;
  }
  busy = false;
  await loadExample(examples[0]);
}

init();
