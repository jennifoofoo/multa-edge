import * as ort from "onnxruntime-web";

ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
ort.env.wasm.numThreads = 1;

const IMG_SIZE = 224;
const GRID = 7;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const FIELD_LABELS = {
  department: "Department",
  product_type: "Product type",
  brand: "Brand",
  color: "Color",
  voltage: "Voltage",
  height: "Height (cm)",
  width: "Width (cm)",
  depth: "Depth (cm)",
  weight: "Weight (kg)",
  original_value: "Original price (BRL)",
};

const BENCHMARK_ROWS = [
  { key: "dinov2_cls_only", label: "DINOv2 CLS-only" },
  { key: "student_raw", label: "Student (labels only, 4.05 MB)" },
  { key: "dinov2_patch_attn_only", label: "DINOv2 patch-attention" },
  { key: "tabicl_tab_only", label: "TabICLv2 (table only)" },
  { key: "student_distilled", label: "Student distilled (this page, 4.05 MB)", highlight: true },
  { key: "teacher_dinov2_patch_tabicl", label: "Teacher (DINOv2 + TabICLv2)" },
];

const stageWrap = document.getElementById("stage-wrap");
const photoCanvas = document.getElementById("photo-canvas");
const overlayCanvas = document.getElementById("overlay-canvas");
const patchCaption = document.getElementById("patch-caption");
const verdictLine = document.getElementById("verdict-line");
const nextBtn = document.getElementById("next-btn");
const mapBtn = document.getElementById("map-btn");
const specsBtn = document.getElementById("specs-btn");
const fileInput = document.getElementById("file-input");
const samplesStrip = document.getElementById("samples-strip");
const metaForm = document.getElementById("meta-form");
const catFieldsEl = document.getElementById("cat-fields");
const numFieldsEl = document.getElementById("num-fields");
const benchmarkBody = document.getElementById("benchmark-body");

const photoCtx = photoCanvas.getContext("2d");
const ovCtx = overlayCanvas.getContext("2d");
const prepCanvas = document.createElement("canvas");
prepCanvas.width = IMG_SIZE;
prepCanvas.height = IMG_SIZE;
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

let session = null;
let spec = null;
let samples = [];
let activeIdx = 1;
let currentImageTensor = null;
let currentAttn = null;
let currentMeta = {};
let currentTruth = "";
let isCustomPhoto = false;
let showFullMap = false;
let hoverCell = null;
let running = false;
let pendingRun = false;

function encodeTabular(meta, tabSpec) {
  const out = [];
  for (const col of tabSpec.num_cols) {
    const st = tabSpec.num_stats[col];
    const raw =
      meta[col] === null || meta[col] === undefined || Number.isNaN(Number(meta[col]))
        ? st.median
        : Number(meta[col]);
    out.push(Math.max(-5.0, Math.min(5.0, (raw - st.median) / st.std)));
  }
  for (const col of tabSpec.cat_cols) {
    const cats = tabSpec.categories[col];
    const val = String(meta[col] ?? "NA");
    const idx = cats.indexOf(val);
    for (let i = 0; i < cats.length; i++) out.push(i === idx ? 1.0 : 0.0);
    out.push(idx === -1 ? 1.0 : 0.0);
  }
  return new Float32Array(out);
}

function imageToTensor(img) {
  photoCtx.clearRect(0, 0, photoCanvas.width, photoCanvas.height);
  photoCtx.drawImage(img, 0, 0, photoCanvas.width, photoCanvas.height);

  prepCtx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = prepCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const n = IMG_SIZE * IMG_SIZE;
  const arr = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    arr[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
    arr[n + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    arr[2 * n + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return arr;
}

function drawOverlay() {
  const w = overlayCanvas.width;
  const h = overlayCanvas.height;
  ovCtx.clearRect(0, 0, w, h);
  if (!currentAttn) return;

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < currentAttn.length; i++) {
    if (currentAttn[i] < min) min = currentAttn[i];
    if (currentAttn[i] > max) max = currentAttn[i];
  }
  const range = Math.max(max - min, 1e-6);
  const cellW = w / GRID;
  const cellH = h / GRID;

  if (showFullMap) {
    for (let r = 0; r < GRID; r++) {
      for (let c = 0; c < GRID; c++) {
        const val = currentAttn[r * GRID + c];
        const t = (val - min) / range;
        ovCtx.fillStyle = `rgba(194, 53, 125, ${(t * 0.52).toFixed(3)})`;
        ovCtx.fillRect(c * cellW, r * cellH, cellW, cellH);
      }
    }
  }

  if (hoverCell) {
    const { r, c } = hoverCell;
    const val = currentAttn[r * GRID + c];
    const t = (val - min) / range;
    const ratio = val * (GRID * GRID);

    if (!showFullMap) {
      ovCtx.fillStyle = `rgba(194, 53, 125, ${(0.12 + t * 0.45).toFixed(3)})`;
      ovCtx.fillRect(c * cellW, r * cellH, cellW, cellH);
    }
    ovCtx.strokeStyle = "#c2357d";
    ovCtx.lineWidth = 1.5;
    ovCtx.strokeRect(c * cellW + 0.75, r * cellH + 0.75, cellW - 1.5, cellH - 1.5);

    patchCaption.textContent = `Patch (${r + 1}, ${c + 1}) received ${(val * 100).toFixed(1)}% of the attention weight (${ratio.toFixed(1)}x average).`;
  } else {
    patchCaption.textContent = showFullMap
      ? "Stronger pink marks the patches the model weighted more heavily."
      : "Drag or hover across the photo to inspect the 7x7 attention weights.";
  }
}

function pointerToCell(ev) {
  const rect = stageWrap.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width - 1, ev.clientX - rect.left));
  const y = Math.max(0, Math.min(rect.height - 1, ev.clientY - rect.top));
  return {
    r: Math.min(GRID - 1, Math.floor((y / rect.height) * GRID)),
    c: Math.min(GRID - 1, Math.floor((x / rect.width) * GRID)),
  };
}

function applianceName() {
  const brand = currentMeta.brand && currentMeta.brand !== "NA" ? currentMeta.brand : "";
  const type = currentMeta.product_type && currentMeta.product_type !== "Other" ? currentMeta.product_type : "appliance";
  return brand ? `${brand} ${type}` : type;
}

function hasMissingCats() {
  return spec.cat_cols.some((col) => !currentMeta[col]);
}

function resetMetaForUpload() {
  currentMeta = {};
  for (const col of spec.cat_cols) {
    const sel = document.getElementById(`cat-${col}`);
    sel.value = "";
    currentMeta[col] = "";
  }
  for (const col of spec.num_cols) {
    const st = spec.num_stats[col];
    const input = document.getElementById(`num-${col}`);
    input.value = col === "original_value" ? String(Math.round(st.median)) : st.median.toFixed(1);
    currentMeta[col] = st.median;
  }
}

async function runInference() {
  if (!session || !spec || !currentImageTensor) return;
  if (hasMissingCats()) {
    currentAttn = null;
    drawOverlay();
    verdictLine.textContent = "Select the appliance specs below to run the model on your photo.";
    return;
  }
  if (running) {
    pendingRun = true;
    return;
  }
  running = true;
  try {
    const tabArr = encodeTabular(currentMeta, spec);
    const feeds = {
      image: new ort.Tensor("float32", currentImageTensor, [1, 3, IMG_SIZE, IMG_SIZE]),
      tab: new ort.Tensor("float32", tabArr, [1, tabArr.length]),
    };
    const t0 = performance.now();
    const results = await session.run(feeds);
    const ms = Math.round(performance.now() - t0);

    const prob = results.prob.data[0];
    currentAttn = Float32Array.from(results.attn_map.data);
    const pct = Math.round(prob * 100);

    const truthText = currentTruth
      ? `Actual grade: ${currentTruth}, base rate: 26%, `
      : isCustomPhoto
        ? "Base rate: 26%, "
        : "";
    verdictLine.innerHTML =
      `The model gives this <strong>${applianceName()}</strong> a <strong>${pct}%</strong> chance of being graded Excellent. ` +
      `<span class="note">(${truthText}computed locally in ${ms} ms.)</span>`;
    drawOverlay();
  } finally {
    running = false;
    if (pendingRun) {
      pendingRun = false;
      runInference();
    }
  }
}

function buildControls(tabSpec) {
  catFieldsEl.innerHTML = "";
  for (const col of tabSpec.cat_cols) {
    const wrap = document.createElement("div");
    wrap.className = "field";
    const label = document.createElement("label");
    label.htmlFor = `cat-${col}`;
    label.textContent = FIELD_LABELS[col] || col;

    const sel = document.createElement("select");
    sel.id = `cat-${col}`;
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "Select...";
    placeholder.disabled = true;
    sel.appendChild(placeholder);
    const options = col === "product_type" ? [...tabSpec.categories[col], "Other"] : tabSpec.categories[col];
    for (const optVal of options) {
      const opt = document.createElement("option");
      opt.value = optVal;
      opt.textContent = optVal;
      sel.appendChild(opt);
    }
    sel.addEventListener("change", () => {
      currentMeta[col] = sel.value;
      runInference();
    });
    wrap.append(label, sel);
    catFieldsEl.appendChild(wrap);
  }

  numFieldsEl.innerHTML = "";
  for (const col of tabSpec.num_cols) {
    const st = tabSpec.num_stats[col];
    const wrap = document.createElement("div");
    wrap.className = "field";
    const label = document.createElement("label");
    label.htmlFor = `num-${col}`;
    label.textContent = FIELD_LABELS[col] || col;

    const input = document.createElement("input");
    input.type = "number";
    input.id = `num-${col}`;
    input.min = String(Math.floor(st.min));
    input.max = String(Math.ceil(st.max));
    input.step = col === "original_value" ? "50" : "0.5";
    input.addEventListener("input", () => {
      const v = Number(input.value);
      if (!Number.isNaN(v)) {
        currentMeta[col] = v;
        runInference();
      }
    });
    wrap.append(label, input);
    numFieldsEl.appendChild(wrap);
  }
}

function setMetaUI(meta) {
  currentMeta = { ...meta };
  for (const col of spec.cat_cols) {
    const sel = document.getElementById(`cat-${col}`);
    const val = String(meta[col] ?? "NA");
    sel.value = spec.categories[col].includes(val) ? val : col === "product_type" ? "Other" : "";
    currentMeta[col] = sel.value;
  }
  for (const col of spec.num_cols) {
    const st = spec.num_stats[col];
    const v = meta[col] === null || meta[col] === undefined ? st.median : Number(meta[col]);
    const input = document.getElementById(`num-${col}`);
    input.value = col === "original_value" ? String(Math.round(v)) : v.toFixed(1);
    currentMeta[col] = v;
  }
}

function loadImageUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      currentImageTensor = imageToTensor(img);
      resolve();
    };
    img.onerror = reject;
    img.src = url;
  });
}

async function selectSample(idx) {
  activeIdx = idx;
  isCustomPhoto = false;
  const item = samples[idx];
  document.querySelectorAll(".thumb").forEach((b, i) => b.classList.toggle("active", i === idx));
  setMetaUI(item.meta);
  currentTruth = item.grade;
  await loadImageUrl(`./${item.image}`);
  runInference();
}

function renderBenchmark(bench) {
  benchmarkBody.innerHTML = "";
  for (const row of BENCHMARK_ROWS) {
    const m = bench.models[row.key];
    if (!m) continue;
    const tr = document.createElement("tr");
    if (row.highlight) tr.className = "highlight";
    tr.innerHTML = `
      <td>${row.label}</td>
      <td class="num">${m.roc_auc.toFixed(4)}</td>
      <td class="num">${m.pr_auc.toFixed(4)}</td>
      <td class="num">${m.brier.toFixed(4)}</td>
    `;
    benchmarkBody.appendChild(tr);
  }
}

async function init() {
  const [specRes, samplesRes, benchRes] = await Promise.all([
    fetch("./model/tabular_spec.json"),
    fetch("./samples/samples.json"),
    fetch("./model/benchmark.json"),
  ]);
  spec = await specRes.json();
  samples = await samplesRes.json();
  const bench = await benchRes.json();

  buildControls(spec);
  renderBenchmark(bench);

  samplesStrip.innerHTML = "";
  samples.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thumb";
    btn.title = `${item.meta.product_type} (${item.grade})`;
    btn.innerHTML = `<img src="./${item.image}" alt="${item.meta.product_type}" />`;
    btn.addEventListener("click", () => selectSample(idx));
    samplesStrip.appendChild(btn);
  });

  nextBtn.addEventListener("click", () => selectSample((activeIdx + 1) % samples.length));

  mapBtn.addEventListener("click", () => {
    showFullMap = !showFullMap;
    mapBtn.textContent = showFullMap ? "Hide full attention map" : "Show full attention map";
    drawOverlay();
  });

  specsBtn.addEventListener("click", () => {
    metaForm.hidden = !metaForm.hidden;
    specsBtn.textContent = metaForm.hidden ? "Edit specs" : "Hide specs";
  });

  stageWrap.addEventListener("pointermove", (ev) => {
    hoverCell = pointerToCell(ev);
    drawOverlay();
  });
  stageWrap.addEventListener("pointerdown", (ev) => {
    hoverCell = pointerToCell(ev);
    drawOverlay();
  });
  stageWrap.addEventListener("pointerleave", () => {
    hoverCell = null;
    drawOverlay();
  });

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    document.querySelectorAll(".thumb").forEach((b) => b.classList.remove("active"));
    currentTruth = "";
    isCustomPhoto = true;
    currentAttn = null;
    resetMetaForUpload();
    metaForm.hidden = false;
    specsBtn.textContent = "Hide specs";
    const url = URL.createObjectURL(file);
    await loadImageUrl(url);
    URL.revokeObjectURL(url);
    fileInput.value = "";
    runInference();
  });

  await selectSample(1);

  try {
    session = await ort.InferenceSession.create("./model/student.onnx", {
      executionProviders: ["wasm"],
    });
    await runInference();
  } catch (err) {
    verdictLine.textContent = "Could not load the ONNX model in this browser.";
    console.error(err);
  }
}

init();
