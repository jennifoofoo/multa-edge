import * as ort from "onnxruntime-web";

ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);

const IMG_SIZE = 448;
const GRID = 32;
const PATCHES = GRID * GRID;
const MIN_REFS = 5;
const MAX_REFS = 10;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const photoCanvas = document.getElementById("photo-canvas");
const photoCtx = photoCanvas.getContext("2d");
const overlayCanvas = document.getElementById("overlay-canvas");
const overlayCtx = overlayCanvas.getContext("2d");
const stageWrap = document.getElementById("stage-wrap");
const patchCaption = document.getElementById("patch-caption");
const statusLine = document.getElementById("status-line");
const exampleSetsEl = document.getElementById("example-sets");
const testChoicesEl = document.getElementById("test-choices");
const refTitleEl = document.getElementById("ref-title");
const refStripEl = document.getElementById("ref-strip");
const testFileInput = document.getElementById("test-file-input");
const refFileInput = document.getElementById("ref-file-input");
const clearRefsBtn = document.getElementById("clear-refs-btn");
const toggleMapBtn = document.getElementById("toggle-map-btn");

let session = null;
let examples = [];
let activeExampleId = null;
let activeTestIdx = 0;

// Each ref: { id, url, feats: Float32Array(1024 * D), dim: number }
let refs = [];
let nextRefId = 1;

// Active test photo: { label, feats: Float32Array(1024 * D), dim: number, ms: number }
let currentTest = null;
let currentDists = null; // Float32Array(1024)
let showHighlight = true;
let hoverPatch = -1;
let busy = false;

window.__multaDebug = {
  getLastDistances: () => (currentDists ? Array.from(currentDists) : null),
  getRefCount: () => refs.length,
};

function imageToTensor(source) {
  const off = document.createElement("canvas");
  off.width = IMG_SIZE;
  off.height = IMG_SIZE;
  const ctx = off.getContext("2d");
  ctx.drawImage(source, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const out = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  const hw = IMG_SIZE * IMG_SIZE;
  for (let i = 0; i < hw; i++) {
    out[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    out[hw + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * hw + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

async function decodeImageSource(input) {
  if (typeof input === "string") {
    const resp = await fetch(input);
    const blob = await resp.blob();
    return decodeBlob(blob);
  }
  return decodeBlob(input);
}

async function decodeBlob(blob) {
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(blob, { imageOrientation: "from-image" });
    } catch {
      // Fall through to HTMLImageElement
    }
  }
  const url = URL.createObjectURL(blob);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (e) => {
      URL.revokeObjectURL(url);
      reject(e);
    };
    img.src = url;
  });
}

async function extractFeatures(source) {
  const tensorData = imageToTensor(source);
  const t0 = performance.now();
  const res = await session.run({
    image: new ort.Tensor("float32", tensorData, [1, 3, IMG_SIZE, IMG_SIZE]),
  });
  const ms = performance.now() - t0;
  const out = res.patches;
  const dim = out.dims[2];
  return { feats: new Float32Array(out.data), dim, ms };
}

function computePatchDistances(testFeats, dim) {
  const dists = new Float32Array(PATCHES);
  if (refs.length === 0) return dists;

  const nBank = refs.length * PATCHES;
  const bank = new Float32Array(nBank * dim);
  for (let r = 0; r < refs.length; r++) {
    bank.set(refs[r].feats, r * PATCHES * dim);
  }

  // Register-blocked 4x1 dot product for fast nearest-patch search
  const nBank4 = nBank - (nBank & 3);
  for (let p = 0; p < PATCHES; p++) {
    const pOff = p * dim;
    let best = -1.0;
    let b = 0;
    for (; b < nBank4; b += 4) {
      const b0 = b * dim;
      const b1 = b0 + dim;
      const b2 = b1 + dim;
      const b3 = b2 + dim;
      let d0 = 0.0;
      let d1 = 0.0;
      let d2 = 0.0;
      let d3 = 0.0;
      for (let d = 0; d < dim; d += 4) {
        const t0 = testFeats[pOff + d];
        const t1 = testFeats[pOff + d + 1];
        const t2 = testFeats[pOff + d + 2];
        const t3 = testFeats[pOff + d + 3];
        d0 += t0 * bank[b0 + d] + t1 * bank[b0 + d + 1] + t2 * bank[b0 + d + 2] + t3 * bank[b0 + d + 3];
        d1 += t0 * bank[b1 + d] + t1 * bank[b1 + d + 1] + t2 * bank[b1 + d + 2] + t3 * bank[b1 + d + 3];
        d2 += t0 * bank[b2 + d] + t1 * bank[b2 + d + 1] + t2 * bank[b2 + d + 2] + t3 * bank[b2 + d + 3];
        d3 += t0 * bank[b3 + d] + t1 * bank[b3 + d + 1] + t2 * bank[b3 + d + 2] + t3 * bank[b3 + d + 3];
      }
      if (d0 > best) best = d0;
      if (d1 > best) best = d1;
      if (d2 > best) best = d2;
      if (d3 > best) best = d3;
    }
    for (; b < nBank; b++) {
      const bOff = b * dim;
      let dot = 0.0;
      for (let d = 0; d < dim; d++) {
        dot += testFeats[pOff + d] * bank[bOff + d];
      }
      if (dot > best) best = dot;
    }
    dists[p] = Math.max(0, 1.0 - best);
  }
  return dists;
}

function drawTestImage(source) {
  photoCtx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
  photoCtx.drawImage(source, 0, 0, IMG_SIZE, IMG_SIZE);
}

function drawOverlay() {
  overlayCtx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
  if (!currentDists || refs.length < MIN_REFS) return;

  let maxVal = 0;
  let hotIdx = 0;
  for (let i = 0; i < PATCHES; i++) {
    if (currentDists[i] > maxVal) {
      maxVal = currentDists[i];
      hotIdx = i;
    }
  }

  if (showHighlight && maxVal > 0.03) {
    // Render 32x32 heatmap to small canvas then upscale smoothly
    const small = document.createElement("canvas");
    small.width = GRID;
    small.height = GRID;
    const sctx = small.getContext("2d");
    const imgData = sctx.createImageData(GRID, GRID);

    // Highlight patches near the top of the distance distribution, gated by absolute distance
    const sorted = Array.from(currentDists).sort((a, b) => a - b);
    const p75 = sorted[Math.floor(PATCHES * 0.75)];
    const floor = Math.max(p75, 0.06);
    const span = Math.max(maxVal - floor, 0.05);

    for (let i = 0; i < PATCHES; i++) {
      const norm = Math.max(0, Math.min(1, (currentDists[i] - floor) / span));
      const alpha = Math.pow(norm, 1.6) * 0.72;
      const o = i * 4;
      // Warm pink-magenta matching site accent (#c2357d -> #ff4d8d)
      imgData.data[o] = 210;
      imgData.data[o + 1] = Math.round(45 + 65 * (1 - norm));
      imgData.data[o + 2] = Math.round(125 * (1 - 0.3 * norm));
      imgData.data[o + 3] = Math.round(alpha * 255);
    }
    sctx.putImageData(imgData, 0, 0);

    overlayCtx.save();
    overlayCtx.imageSmoothingEnabled = true;
    overlayCtx.imageSmoothingQuality = "high";
    overlayCtx.drawImage(small, 0, 0, IMG_SIZE, IMG_SIZE);
    overlayCtx.restore();

    // Subtle circle around hottest patch
    const cell = IMG_SIZE / GRID;
    const hr = Math.floor(hotIdx / GRID);
    const hc = hotIdx % GRID;
    overlayCtx.strokeStyle = "rgba(255, 255, 255, 0.92)";
    overlayCtx.lineWidth = 2;
    overlayCtx.beginPath();
    overlayCtx.arc((hc + 0.5) * cell, (hr + 0.5) * cell, cell * 0.9, 0, Math.PI * 2);
    overlayCtx.stroke();
  }

  if (hoverPatch >= 0) {
    const cell = IMG_SIZE / GRID;
    const r = Math.floor(hoverPatch / GRID);
    const c = hoverPatch % GRID;
    overlayCtx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    overlayCtx.lineWidth = 1.5;
    overlayCtx.strokeRect(c * cell + 0.75, r * cell + 0.75, cell - 1.5, cell - 1.5);
  }
}

function updateCaption() {
  if (!currentDists || refs.length < MIN_REFS) {
    patchCaption.textContent = "Drag or hover across the photo to inspect patch distances (32x32 grid).";
    return;
  }
  if (hoverPatch >= 0) {
    const r = Math.floor(hoverPatch / GRID) + 1;
    const c = (hoverPatch % GRID) + 1;
    patchCaption.textContent = `Patch (${r}, ${c}) — distance ${currentDists[hoverPatch].toFixed(3)} to closest intact patch.`;
  } else {
    patchCaption.textContent = "Drag or hover across the photo to inspect patch distances (32x32 grid).";
  }
}

function recomputeComparison() {
  if (!currentTest) {
    currentDists = null;
    drawOverlay();
    updateCaption();
    if (refs.length < MIN_REFS) {
      statusLine.textContent = `Add at least ${MIN_REFS} intact photos (${refs.length}/${MIN_REFS}), then upload a test photo.`;
    } else {
      statusLine.textContent = `${refs.length} intact photos in memory. Upload a test photo to compare.`;
    }
    return;
  }

  if (refs.length < MIN_REFS) {
    currentDists = null;
    drawOverlay();
    updateCaption();
    statusLine.textContent = `Add at least ${MIN_REFS} intact photos to compare against (currently ${refs.length}).`;
    return;
  }

  const t0 = performance.now();
  currentDists = computePatchDistances(currentTest.feats, currentTest.dim);
  const cmpMs = performance.now() - t0;

  let maxVal = 0;
  for (let i = 0; i < PATCHES; i++) {
    if (currentDists[i] > maxVal) maxVal = currentDists[i];
  }

  drawOverlay();
  updateCaption();
  statusLine.innerHTML =
    `Compared against <strong>${refs.length} intact photos</strong>. ` +
    `Peak patch distance: <strong>${maxVal.toFixed(3)}</strong> ` +
    `<span class="muted">(${Math.round(currentTest.ms + cmpMs)} ms)</span>`;
}

function renderRefs() {
  refTitleEl.textContent = `Intact reference photos (${refs.length}/${MAX_REFS})`;
  refStripEl.innerHTML = "";
  for (const ref of refs) {
    const wrap = document.createElement("div");
    wrap.className = "thumb-wrap";
    const img = document.createElement("img");
    img.src = ref.url;
    img.alt = "Intact reference";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thumb-remove";
    btn.title = "Remove photo";
    btn.setAttribute("aria-label", "Remove intact photo");
    btn.textContent = "×";
    btn.addEventListener("click", () => {
      if (ref.objectUrl) URL.revokeObjectURL(ref.url);
      refs = refs.filter((r) => r.id !== ref.id);
      renderRefs();
      recomputeComparison();
    });
    wrap.append(img, btn);
    refStripEl.appendChild(wrap);
  }
}

function renderExampleBar() {
  exampleSetsEl.innerHTML = "";
  for (const ex of examples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "action-link" + (ex.id === activeExampleId ? " active" : "");
    btn.textContent = ex.label;
    btn.addEventListener("click", () => loadExample(ex.id));
    exampleSetsEl.appendChild(btn);
  }
  const ownBtn = document.createElement("button");
  ownBtn.type = "button";
  ownBtn.className = "action-link" + (activeExampleId === null ? " active" : "");
  ownBtn.textContent = "Own object";
  ownBtn.addEventListener("click", startOwnObject);
  exampleSetsEl.appendChild(ownBtn);
}

function renderTestChoices() {
  testChoicesEl.innerHTML = "";
  const ex = examples.find((e) => e.id === activeExampleId);
  if (!ex) return;
  ex.tests.forEach((t, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "action-link" + (idx === activeTestIdx ? " active" : "");
    btn.textContent = t.label;
    btn.addEventListener("click", () => loadExampleTest(ex, idx));
    testChoicesEl.appendChild(btn);
  });
}

async function loadExampleTest(ex, idx) {
  if (!session || busy) return;
  busy = true;
  activeTestIdx = idx;
  renderTestChoices();
  statusLine.textContent = "Running model in browser...";
  try {
    const src = await decodeImageSource(ex.tests[idx].src);
    drawTestImage(src);
    const res = await extractFeatures(src);
    if (typeof src.close === "function") src.close();
    currentTest = { label: ex.tests[idx].label, ...res };
    recomputeComparison();
  } catch (err) {
    statusLine.textContent = `Could not process photo: ${err.message}`;
  } finally {
    busy = false;
  }
}

async function loadExample(id) {
  if (!session || busy) return;
  const ex = examples.find((e) => e.id === id);
  if (!ex) return;
  busy = true;
  activeExampleId = id;
  activeTestIdx = 0;
  renderExampleBar();
  renderTestChoices();

  // Clear previous refs
  for (const r of refs) {
    if (r.objectUrl) URL.revokeObjectURL(r.url);
  }
  refs = [];
  renderRefs();
  currentDists = null;
  drawOverlay();

  try {
    for (let i = 0; i < ex.intact.length; i++) {
      statusLine.textContent = `Indexing intact photo ${i + 1} of ${ex.intact.length}...`;
      const src = await decodeImageSource(ex.intact[i]);
      const res = await extractFeatures(src);
      if (typeof src.close === "function") src.close();
      refs.push({ id: nextRefId++, url: ex.intact[i], objectUrl: false, feats: res.feats, dim: res.dim });
      renderRefs();
    }
    statusLine.textContent = "Scoring test photo...";
    const testSrc = await decodeImageSource(ex.tests[0].src);
    drawTestImage(testSrc);
    const testRes = await extractFeatures(testSrc);
    if (typeof testSrc.close === "function") testSrc.close();
    currentTest = { label: ex.tests[0].label, ...testRes };
    recomputeComparison();
  } catch (err) {
    statusLine.textContent = `Could not load example: ${err.message}`;
  } finally {
    busy = false;
  }
}

function startOwnObject() {
  if (busy) return;
  activeExampleId = null;
  for (const r of refs) {
    if (r.objectUrl) URL.revokeObjectURL(r.url);
  }
  refs = [];
  currentTest = null;
  currentDists = null;
  photoCtx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
  drawOverlay();
  renderExampleBar();
  renderTestChoices();
  renderRefs();
  recomputeComparison();
}

refFileInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  refFileInput.value = "";
  if (!files.length || !session || busy) return;
  busy = true;
  try {
    for (let i = 0; i < files.length && refs.length < MAX_REFS; i++) {
      statusLine.textContent = `Indexing intact photo ${i + 1} of ${files.length}...`;
      const file = files[i];
      const src = await decodeImageSource(file);
      const res = await extractFeatures(src);
      if (typeof src.close === "function") src.close();
      const url = URL.createObjectURL(file);
      refs.push({ id: nextRefId++, url, objectUrl: true, feats: res.feats, dim: res.dim });
      renderRefs();
    }
    recomputeComparison();
  } catch (err) {
    statusLine.textContent = `Could not read photo: ${err.message}`;
  } finally {
    busy = false;
  }
});

testFileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  testFileInput.value = "";
  if (!file || !session || busy) return;
  busy = true;
  activeTestIdx = -1;
  renderTestChoices();
  statusLine.textContent = "Running model in browser...";
  try {
    const src = await decodeImageSource(file);
    drawTestImage(src);
    const res = await extractFeatures(src);
    if (typeof src.close === "function") src.close();
    currentTest = { label: file.name, ...res };
    recomputeComparison();
  } catch (err) {
    statusLine.textContent = `Could not read photo: ${err.message}`;
  } finally {
    busy = false;
  }
});

clearRefsBtn.addEventListener("click", () => {
  if (busy) return;
  for (const r of refs) {
    if (r.objectUrl) URL.revokeObjectURL(r.url);
  }
  refs = [];
  renderRefs();
  recomputeComparison();
});

toggleMapBtn.addEventListener("click", () => {
  showHighlight = !showHighlight;
  toggleMapBtn.textContent = showHighlight ? "Hide highlight" : "Show highlight";
  drawOverlay();
});

function patchFromPointer(e) {
  const rect = stageWrap.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width - 1, e.clientX - rect.left));
  const y = Math.max(0, Math.min(rect.height - 1, e.clientY - rect.top));
  const c = Math.min(GRID - 1, Math.floor((x / rect.width) * GRID));
  const r = Math.min(GRID - 1, Math.floor((y / rect.height) * GRID));
  return r * GRID + c;
}

stageWrap.addEventListener("pointermove", (e) => {
  hoverPatch = patchFromPointer(e);
  drawOverlay();
  updateCaption();
});

stageWrap.addEventListener("pointerdown", (e) => {
  hoverPatch = patchFromPointer(e);
  drawOverlay();
  updateCaption();
});

stageWrap.addEventListener("pointerleave", () => {
  hoverPatch = -1;
  drawOverlay();
  updateCaption();
});

async function init() {
  try {
    const [exResp, sess] = await Promise.all([
      fetch("./examples/index.json").then((r) => r.json()),
      ort.InferenceSession.create("./model/student.onnx", { executionProviders: ["wasm"] }),
    ]);
    examples = exResp;
    session = sess;
    await loadExample(examples[0].id);
  } catch (err) {
    statusLine.textContent = `Could not load model: ${err.message}`;
  }
}

init();
