// =====================================================
// 蛇類模型訓練小工具
// 1. 從 iNaturalist 下載照片到你選的資料夾
// 2. 用 MobileNet（已經看過上百萬張圖的模型）當底子，
//    只訓練最後「分辨這幾種蛇」的那一小段（遷移學習）
// 3. 匯出成和 Teachable Machine 一樣的三個檔案，網頁可以直接讀
// =====================================================

// ----- 類別設定 -----
// name 要和網頁 app.js 裡 SPECIES 的名字一模一樣
// taxa 是 iNaturalist 的物種編號（id），可以在 iNaturalist 物種頁的網址看到
const CLASSES = [
  { name: "龜殼花", venomous: true, taxa: [{ id: 30996, sci: "Protobothrops mucrosquamatus" }] },
  { name: "赤尾青竹絲", venomous: true, taxa: [{ id: 30953, sci: "Trimeresurus stejnegeri" }] },
  { name: "百步蛇", venomous: true, taxa: [{ id: 30685, sci: "Deinagkistrodon acutus" }] },
  { name: "鎖鏈蛇", venomous: true, taxa: [{ id: 145768, sci: "Daboia siamensis" }] },
  { name: "雨傘節", venomous: true, taxa: [{ id: 30442, sci: "Bungarus multicinctus" }] },
  { name: "眼鏡蛇", venomous: true, taxa: [{ id: 30492, sci: "Naja atra" }] },
  { name: "大頭蛇", venomous: false, taxa: [{ id: 27673, sci: "Boiga kraepelini" }] },
  { name: "青蛇", venomous: false, taxa: [{ id: 797748, sci: "Ptyas major" }] },
  { name: "白梅花蛇", venomous: false, taxa: [{ id: 67713, sci: "Lycodon ruhstrati" }] },
  { name: "南蛇", venomous: false, taxa: [{ id: 28868, sci: "Ptyas mucosa" }] },
  { name: "臭青公", venomous: false, taxa: [{ id: 30217, sci: "Elaphe carinata" }] },
  { name: "紅斑蛇", venomous: false, taxa: [{ id: 539936, sci: "Lycodon rufozonatus" }] },
  {
    // 「不是蛇」：容易被誤認成蛇的東西，平均分配張數
    name: "不是蛇", venomous: null, taxa: [
      { id: 36982, sci: "石龍子（Scincidae）" },
      { id: 31096, sci: "攀蜥（Agamidae）" },
      { id: 33177, sci: "壁虎（Gekkonidae）" },
      { id: 20979, sci: "青蛙（Anura）" },
      { id: 47157, sci: "蝴蝶、毛毛蟲（Lepidoptera）" },
      { id: 152943, sci: "蚯蚓（Crassiclitellata）" },
      { id: 47314, sci: "鰻魚（Anguilliformes）" },
      { id: 47126, sci: "植物（Plantae）" },
    ],
  },
];

const INAT_API = "https://api.inaturalist.org/v1/observations";
const TAIWAN_PLACE_ID = 7887;
// 只用允許再利用的授權：CC0、CC BY、CC BY-NC（學校專題屬於非商業用途）
const LICENSES = ["cc0", "cc-by", "cc-by-nc"];
const IMAGE_SIZE = 224;
const PHOTO_DIR = "照片";
const OUTPUT_DIR = "模型輸出";
const CREDIT_FILE = "來源.csv";
const IMAGE_EXT = /\.(jpe?g|png|webp|bmp|gif)$/i;

// ----- 畫面元素 -----
const $ = (id) => document.getElementById(id);
const ui = {
  unsupported: $("unsupported"),
  pickFolder: $("pick-folder"),
  reuseFolder: $("reuse-folder"),
  folderStatus: $("folder-status"),
  backend: $("backend"),
  target: $("target"),
  rows: $("class-rows"),
  selectAll: $("select-all"),
  selectNone: $("select-none"),
  download: $("download"),
  stopDownload: $("stop-download"),
  downloadStatus: $("download-status"),
  downloadProgress: $("download-progress"),
  downloadLog: $("download-log"),
  base: $("base"),
  mode: $("mode"),
  ftEpochs: $("ft-epochs"),
  ftRange: $("ft-range"),
  aug: $("aug"),
  epochs: $("epochs"),
  val: $("val"),
  train: $("train"),
  stopTrain: $("stop-train"),
  trainStatus: $("train-status"),
  trainProgress: $("train-progress"),
  chart: $("chart"),
  report: $("report"),
  tryFile: $("try-file"),
  tryResult: $("try-result"),
  tryPreview: $("try-preview"),
  exportButton: $("export"),
  exportStatus: $("export-status"),
  workCanvas: $("work-canvas"),
};

// ----- 狀態 -----
let workDir = null;          // 使用者選的工作資料夾
let busy = false;            // 正在下載或訓練
let stopRequested = false;
let trained = null;          // { featureModel, head, labels, baseAlpha, report }

// =====================================================
// 啟動
// =====================================================

const TEST_MODE = new URLSearchParams(location.search).has("test");

init();

async function init() {
  buildClassTable();

  if (!TEST_MODE && !window.showDirectoryPicker) {
    ui.unsupported.hidden = false;
    ui.pickFolder.disabled = true;
  }

  // 優先用顯示卡（WebGL）
  try {
    await tf.setBackend("webgl");
    await tf.ready();
  } catch (e) {
    await tf.ready();
  }
  const backend = tf.getBackend();
  ui.backend.textContent = backend === "webgl"
    ? "有用到顯示卡（WebGL）✔"
    : "沒有用到顯示卡（" + backend + "），訓練會比較慢";

  ui.pickFolder.addEventListener("click", pickFolder);
  ui.reuseFolder.addEventListener("click", reuseFolder);
  ui.selectAll.addEventListener("click", () => setAllChecks(true));
  ui.selectNone.addEventListener("click", () => setAllChecks(false));
  ui.download.addEventListener("click", downloadPhotos);
  ui.stopDownload.addEventListener("click", () => { stopRequested = true; });
  ui.train.addEventListener("click", train);
  ui.stopTrain.addEventListener("click", () => { stopRequested = true; });
  ui.tryFile.addEventListener("change", tryPhoto);
  ui.exportButton.addEventListener("click", exportModel);

  if (TEST_MODE) {
    // 自動測試用：用瀏覽器內建的私有儲存空間代替真的資料夾
    await setWorkDir(await navigator.storage.getDirectory());
    return;
  }

  const saved = await loadSavedHandle();
  if (saved) {
    ui.reuseFolder.hidden = false;
    ui.reuseFolder.textContent = "繼續使用上次的資料夾「" + saved.name + "」";
  }
}

function buildClassTable() {
  ui.rows.innerHTML = "";
  CLASSES.forEach((c, i) => {
    const tr = document.createElement("tr");
    const venom = c.venomous === true ? '<span class="venom">有毒</span>' : "";
    const sci = c.taxa.length === 1 ? c.taxa[0].sci : "蜥蜴、青蛙、毛毛蟲、蚯蚓、鰻魚、植物…";
    tr.innerHTML =
      `<td><input type="checkbox" id="cls-${i}" checked></td>` +
      `<td><label for="cls-${i}">${c.name}</label>${venom}</td>` +
      `<td class="sci">${sci}</td>` +
      `<td class="count" id="count-${i}">–</td>`;
    ui.rows.appendChild(tr);
  });
}

function setAllChecks(value) {
  CLASSES.forEach((_, i) => { $("cls-" + i).checked = value; });
}

function selectedClasses() {
  return CLASSES.filter((_, i) => $("cls-" + i).checked);
}

// =====================================================
// 工作資料夾
// =====================================================

async function pickFolder() {
  try {
    const dir = await window.showDirectoryPicker({ id: "snake-train", mode: "readwrite" });
    await setWorkDir(dir);
    await saveHandle(dir);
  } catch (e) {
    if (e.name !== "AbortError") alert("無法開啟資料夾：" + e.message);
  }
}

async function reuseFolder() {
  const dir = await loadSavedHandle();
  if (!dir) return;
  const ok = (await dir.requestPermission({ mode: "readwrite" })) === "granted";
  if (ok) await setWorkDir(dir);
}

async function setWorkDir(dir) {
  workDir = dir;
  ui.folderStatus.textContent = "目前使用：" + (TEST_MODE ? "（測試用空間）" : dir.name);
  ui.reuseFolder.hidden = true;
  await refreshCounts();
  updateButtons();
}

function updateButtons() {
  ui.download.disabled = !workDir || busy;
  ui.train.disabled = !workDir || busy;
  ui.pickFolder.disabled = busy || (!TEST_MODE && !window.showDirectoryPicker);
  ui.exportButton.disabled = !trained || busy;
  ui.tryFile.disabled = !trained || busy;
}

async function classDir(name, create = true) {
  const photos = await workDir.getDirectoryHandle(PHOTO_DIR, { create });
  return photos.getDirectoryHandle(name, { create });
}

async function listImageFiles(dir) {
  const files = [];
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind === "file" && IMAGE_EXT.test(name)) files.push(handle);
  }
  files.sort((a, b) => a.name.localeCompare(b.name));
  return files;
}

async function refreshCounts() {
  for (let i = 0; i < CLASSES.length; i++) {
    const cell = $("count-" + i);
    try {
      const dir = await classDir(CLASSES[i].name, true);
      const n = (await listImageFiles(dir)).length;
      cell.textContent = n + " 張";
      cell.classList.toggle("low", n < 20);
    } catch (e) {
      cell.textContent = "?";
    }
  }
}

// 記住上次選的資料夾（存在瀏覽器裡，只存「位置」，不存照片）
function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("snake-trainer", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("handles");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function saveHandle(handle) {
  try {
    const db = await openDb();
    db.transaction("handles", "readwrite").objectStore("handles").put(handle, "work");
  } catch (e) { /* 記不住也沒關係 */ }
}
async function loadSavedHandle() {
  try {
    const db = await openDb();
    return await new Promise((resolve) => {
      const req = db.transaction("handles").objectStore("handles").get("work");
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch (e) {
    return null;
  }
}

// =====================================================
// 步驟 1：下載照片
// =====================================================

function log(text) {
  ui.downloadLog.hidden = false;
  ui.downloadLog.textContent += text + "\n";
  ui.downloadLog.scrollTop = ui.downloadLog.scrollHeight;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchJson(url) {
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const res = await fetch(url);
      if (res.status === 429) { await sleep(5000 * attempt); continue; } // 請求太快，等一下
      if (!res.ok) throw new Error("HTTP " + res.status);
      return await res.json();
    } catch (e) {
      if (attempt === 4) throw e;
      await sleep(2000 * attempt);
    }
  }
}

async function writeFile(dir, name, blob) {
  const handle = await dir.getFileHandle(name, { create: true });
  const w = await handle.createWritable();
  await w.write(blob);
  await w.close();
}

async function appendText(dir, name, text) {
  const handle = await dir.getFileHandle(name, { create: true });
  const size = (await handle.getFile()).size;
  const w = await handle.createWritable({ keepExistingData: true });
  if (size === 0) {
    // 加上 BOM，用 Excel 打開中文才不會變亂碼
    await w.write("﻿檔名,作者與授權,授權,觀察紀錄\n");
  } else {
    await w.seek(size);
  }
  await w.write(text);
  await w.close();
}

function csvCell(s) {
  return '"' + String(s ?? "").replace(/"/g, '""') + '"';
}

async function downloadPhotos() {
  const classes = selectedClasses();
  if (classes.length === 0) { alert("請先勾選要下載的類別"); return; }
  const target = Math.max(1, parseInt(ui.target.value, 10) || 200);

  busy = true; stopRequested = false; updateButtons();
  ui.stopDownload.hidden = false;
  ui.downloadProgress.hidden = false;
  ui.downloadLog.textContent = "";

  let done = 0;
  const total = classes.length;
  try {
    for (const c of classes) {
      if (stopRequested) break;
      ui.downloadStatus.textContent = `正在下載「${c.name}」…`;
      ui.downloadProgress.value = done / total;
      await downloadClass(c, target, (frac) => { ui.downloadProgress.value = (done + frac) / total; });
      done++;
      await refreshCounts();
    }
    ui.downloadStatus.textContent = stopRequested ? "已停止。再按一次「開始下載」會從停下的地方繼續。" : "下載完成！";
  } catch (e) {
    console.error(e);
    ui.downloadStatus.textContent = "下載出錯：" + e.message + "（檢查網路後再按一次，已下載的不會重複下載）";
  } finally {
    busy = false;
    ui.stopDownload.hidden = true;
    ui.downloadProgress.value = done / total;
    await refreshCounts();
    updateButtons();
  }
}

async function downloadClass(c, target, onProgress) {
  const dir = await classDir(c.name, true);
  const existing = new Set((await listImageFiles(dir)).map((h) => h.name));
  let have = existing.size;
  if (have >= target) {
    log(`${c.name}：已經有 ${have} 張，跳過`);
    onProgress(1);
    return;
  }
  log(`${c.name}：已有 ${have} 張，目標 ${target} 張`);

  // 每個 taxon 分到的張數（「不是蛇」會平均分給好幾種生物）
  const perTaxon = Math.ceil((target - have) / c.taxa.length);
  const startHave = have;

  for (const taxon of c.taxa) {
    let got = 0;
    // 先找台灣拍的，不夠再找全世界
    for (const place of [TAIWAN_PLACE_ID, null]) {
      if (got >= perTaxon || have >= target || stopRequested) break;
      let page = 1;
      let lastPage = Infinity;
      while (got < perTaxon && have < target && page <= lastPage && !stopRequested) {
        const params = new URLSearchParams({
          taxon_id: taxon.id,
          quality_grade: "research",
          photos: "true",
          photo_license: LICENSES.join(","),
          per_page: "100",
          page: String(page),
          order_by: "votes",
          // 排除被標記為「死亡」的個體（例如被車壓過，花紋常會變形）
          without_term_value_id: "19",
        });
        if (place) params.set("place_id", place);
        const data = await fetchJson(INAT_API + "?" + params);
        lastPage = Math.ceil(Math.min(data.total_results, 10000) / 100);
        await sleep(1100); // iNaturalist 希望每秒不超過 1 次請求

        // 每筆觀察紀錄取第一張授權允許的照片
        const jobs = [];
        for (const obs of data.results) {
          const photo = (obs.photos || []).find((p) => LICENSES.includes(p.license_code));
          if (!photo) continue;
          const fileName = `inat_${photo.id}.jpg`;
          if (existing.has(fileName)) continue;
          existing.add(fileName);
          jobs.push({ obs, photo, fileName });
        }

        // 同時下載 4 張
        for (let i = 0; i < jobs.length; i += 4) {
          if (got >= perTaxon || have >= target || stopRequested) break;
          const batch = jobs.slice(i, i + Math.min(4, perTaxon - got, target - have));
          const results = await Promise.all(batch.map(async (job) => {
            try {
              const url = job.photo.url.replace("/square.", "/medium.");
              const res = await fetch(url);
              if (!res.ok) throw new Error("HTTP " + res.status);
              const blob = await res.blob();
              await writeFile(dir, job.fileName, blob);
              return job;
            } catch (e) {
              log(`  （略過一張下載失敗的照片：${e.message}）`);
              return null;
            }
          }));
          const ok = results.filter(Boolean);
          if (ok.length) {
            const lines = ok.map((j) => [
              csvCell(j.fileName),
              csvCell(j.photo.attribution),
              csvCell(j.photo.license_code),
              csvCell("https://www.inaturalist.org/observations/" + j.obs.id),
            ].join(",") + "\n").join("");
            await appendText(dir, CREDIT_FILE, lines);
          }
          got += ok.length;
          have += ok.length;
          onProgress(Math.min(1, (have - startHave) / Math.max(1, target - startHave)));
        }
        page++;
      }
    }
    if (c.taxa.length > 1) log(`  ${taxon.sci}：${got} 張`);
  }

  if (have < target && !stopRequested) {
    log(`${c.name}：iNaturalist 上可用的照片只找到 ${have} 張（目標 ${target}）。可以自己補一些照片進資料夾。`);
  } else {
    log(`${c.name}：完成，共 ${have} 張`);
  }
}

// =====================================================
// 步驟 2：訓練
// =====================================================

// 深度訓練範圍：從 MobileNet 的哪一層開始一起微調（畫面上可以選）
const FINE_TUNE_RANGES = {
  "block_14_": "標準（最後約 1/5）",
  "block_11_": "加大（最後約 1/3）",
  "block_8_": "最大（最後約一半）",
};
// 網址加上 ?lr=0.0001 可以改學習率（進階）
const FINE_TUNE_LR = parseFloat(new URLSearchParams(location.search).get("lr")) || 0.00003;
// 標籤平滑：不讓模型把答案練到 100%，信心度比較誠實
const LABEL_SMOOTHING = 0.1;
// 兩張照片的特徵相似到這個程度，就當作重複照片
const DUPLICATE_SIMILARITY = 0.985;

// 載入 MobileNet（只有第一次需要網路下載，之後瀏覽器會快取）
// 每次訓練都重新載入，因為深度訓練會改到它
async function loadFeatureModel(alpha) {
  const url = "https://storage.googleapis.com/teachable-machine-models/" +
    `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_${alpha}_${IMAGE_SIZE}_no_top/model.json`;
  const mobilenet = await tf.loadLayersModel(url);
  // MobileNet 最後輸出 7×7 的特徵圖，平均成一排 1280（或 1280×alpha）個數字
  const featureModel = tf.sequential();
  featureModel.add(mobilenet);
  featureModel.add(tf.layers.globalAveragePooling2d({}));
  return featureModel;
}

// 把照片畫成 224×224。augment = true 時稍微裁切、翻轉、旋轉、調亮度，
// 讓模型看到「同一條蛇的不同樣子」，比較不會死背照片。
// 裁切保持溫和（至少留 85%），避免把蛇裁掉。
function drawImage(bitmap, augment) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const w = bitmap.width, h = bitmap.height;
  const side = Math.min(w, h);

  let cropSide = side, cx = w / 2, cy = h / 2;
  if (augment) {
    cropSide = side * (0.85 + Math.random() * 0.15);
    cx = cropSide / 2 + Math.random() * (w - cropSide);
    cy = cropSide / 2 + Math.random() * (h - cropSide);
    const b = 0.8 + Math.random() * 0.4;
    const ct = 0.85 + Math.random() * 0.3;
    const s = 0.85 + Math.random() * 0.3;
    ctx.filter = `brightness(${b}) contrast(${ct}) saturate(${s})`;
  }

  ctx.save();
  ctx.translate(IMAGE_SIZE / 2, IMAGE_SIZE / 2);
  if (augment) {
    ctx.rotate((Math.random() - 0.5) * (Math.PI / 12)); // ±7.5 度
    if (Math.random() < 0.5) ctx.scale(-1, 1);        // 左右翻轉
    ctx.scale(1.12, 1.12);                            // 放大一點，避免旋轉後角落空白
  }
  ctx.drawImage(bitmap, cx - cropSide / 2, cy - cropSide / 2, cropSide, cropSide,
    -IMAGE_SIZE / 2, -IMAGE_SIZE / 2, IMAGE_SIZE, IMAGE_SIZE);
  ctx.restore();
  return canvas;
}

// 把像素轉成模型要的格式：-1 ～ 1
function toInput(canvases) {
  return tf.tidy(() => tf.stack(canvases.map((c) => tf.browser.fromPixels(c)))
    .toFloat().div(127.5).sub(1));
}

async function embed(featureModel, canvases) {
  const input = toInput(canvases);
  const out = featureModel.predict(input);
  const data = await out.data();
  input.dispose(); out.dispose();
  return data;
}

// 讀一批照片，每張畫成 versions 個版本（第 0 個是原圖置中，其餘是變化版本）
async function loadCanvases(items, versionsOf, augmentAll = false) {
  const canvases = [], owners = [];
  let failed = 0;
  await Promise.all(items.map(async (item) => {
    let bitmap;
    try {
      bitmap = await createImageBitmap(await item.file.getFile());
    } catch (e) {
      failed++;
      item.broken = true;
      return;
    }
    const versions = versionsOf(item);
    for (let v = 0; v < versions; v++) {
      canvases.push(drawImage(bitmap, augmentAll || v > 0));
      owners.push(item);
    }
    bitmap.close();
  }));
  return { canvases, owners, failed };
}

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// 帶標籤平滑和類別權重的損失函數
function smoothedLoss(yTrue, yPred, sampleWeight) {
  return tf.tidy(() => {
    const n = yTrue.shape[1];
    const smooth = yTrue.mul(1 - LABEL_SMOOTHING).add(LABEL_SMOOTHING / n);
    const perSample = smooth.mul(yPred.clipByValue(1e-7, 1).log()).sum(1).neg();
    return sampleWeight ? perSample.mul(sampleWeight).mean() : perSample.mean();
  });
}

// 找出重複照片：特徵幾乎一樣的兩張照片
// 同一類重複只留一張；不同類卻重複（同一張照片放在兩類），兩張都不用
function findDuplicates(items, dim) {
  const remove = new Set();
  const pairs = [];
  const N = items.length;
  if (N < 2) return { remove, pairs };
  const all = tf.tidy(() => {
    const m = tf.tensor2d(flatten(items.map((it) => it.center), dim), [N, dim]);
    return m.div(m.norm("euclidean", 1, true).add(1e-8));
  });
  const CHUNK = 256;
  for (let start = 0; start < N; start += CHUNK) {
    const end = Math.min(N, start + CHUNK);
    const sims = tf.tidy(() => all.slice([start, 0], [end - start, dim]).matMul(all, false, true));
    const data = sims.dataSync();
    sims.dispose();
    for (let r = 0; r < end - start; r++) {
      const i = start + r;
      for (let j = i + 1; j < N; j++) {
        if (data[r * N + j] >= DUPLICATE_SIMILARITY) pairs.push([i, j]);
      }
    }
  }
  all.dispose();
  for (const [i, j] of pairs) {
    if (items[i].label === items[j].label) {
      if (!remove.has(i)) remove.add(j);
    } else {
      remove.add(i); remove.add(j);
    }
  }
  return { remove, pairs };
}

async function train() {
  const classes = selectedClasses();
  if (classes.length < 2) { alert("至少要勾選 2 個類別才能訓練"); return; }

  busy = true; stopRequested = false; updateButtons();
  ui.stopTrain.hidden = false;
  ui.trainProgress.hidden = false;
  ui.trainProgress.value = 0;
  ui.report.hidden = true;
  ui.chart.hidden = true;

  const deep = ui.mode.value === "deep";
  const headEpochs = Math.max(1, parseInt(ui.epochs.value, 10) || 40);
  const ftEpochs = deep ? Math.max(1, parseInt(ui.ftEpochs.value, 10) || 12) : 0;
  const totalEpochs = headEpochs + ftEpochs;
  // 進度條：看照片 40%，訓練最後一段 15%（快速模式 60%），深度訓練 45%
  const P = deep ? { embed: 0.4, head: 0.15, ft: 0.45 } : { embed: 0.4, head: 0.6, ft: 0 };
  const setProgress = (v) => { ui.trainProgress.value = Math.min(1, v); };
  let featureModel = null, head = null;

  try {
    // --- 找照片 ---
    const labels = classes.map((c) => c.name);
    const n = labels.length;
    let items = [];
    for (let li = 0; li < n; li++) {
      const files = await listImageFiles(await classDir(labels[li], true));
      if (files.length < 5) throw new Error(`「${labels[li]}」只有 ${files.length} 張照片，至少要 5 張（建議 300 張以上）`);
      files.forEach((f) => items.push({ file: f, label: li }));
    }

    const alpha = ui.base.value;
    ui.trainStatus.textContent = "載入 MobileNet 底子…（第一次需要網路）";
    featureModel = await loadFeatureModel(alpha);
    const dim = featureModel.outputs[0].shape[1];
    const augCount = parseInt(ui.aug.value, 10);
    const BATCH = 16;

    // --- 第 1 輪：每張照片看一次（原圖），用來找重複照片 ---
    let skipped = 0;
    for (let i = 0; i < items.length; i += BATCH) {
      if (stopRequested) throw new Error("已停止");
      const { canvases, owners, failed } = await loadCanvases(items.slice(i, i + BATCH), () => 1);
      skipped += failed;
      if (canvases.length) {
        const data = await embed(featureModel, canvases);
        owners.forEach((item, k) => { item.center = data.slice(k * dim, (k + 1) * dim); });
      }
      setProgress(P.embed * 0.4 * (i + BATCH) / items.length);
      ui.trainStatus.textContent = `看照片中（第 1 輪）… ${Math.min(i + BATCH, items.length)} / ${items.length}`;
      await tf.nextFrame();
    }
    items = items.filter((it) => !it.broken);

    ui.trainStatus.textContent = "找重複照片…";
    await tf.nextFrame();
    const dup = findDuplicates(items, dim);
    const duplicates = [...dup.remove].map((i) => items[i]);
    items = items.filter((_, i) => !dup.remove.has(i));

    // --- 分成「練習用」和「考試用」 ---
    const valRatio = parseFloat(ui.val.value);
    const trainItems = [], valItems = [];
    for (let li = 0; li < n; li++) {
      const own = shuffle(items.filter((it) => it.label === li));
      if (own.length < 3) throw new Error(`「${labels[li]}」去掉重複和壞掉的照片後只剩 ${own.length} 張`);
      const nVal = Math.max(1, Math.round(own.length * valRatio));
      own.forEach((it, i) => (i < nVal ? valItems : trainItems).push(it));
    }

    // --- 第 2 輪：練習照片的變化版本 ---
    const trainFeats = [], trainLabels = [];
    trainItems.forEach((it) => { trainFeats.push(it.center); trainLabels.push(it.label); });
    if (augCount > 0) {
      for (let i = 0; i < trainItems.length; i += BATCH) {
        if (stopRequested) throw new Error("已停止");
        const { canvases, owners } = await loadCanvases(trainItems.slice(i, i + BATCH), () => augCount, true);
        if (canvases.length) {
          const data = await embed(featureModel, canvases);
          owners.forEach((item, k) => { trainFeats.push(data.slice(k * dim, (k + 1) * dim)); trainLabels.push(item.label); });
        }
        setProgress(P.embed * (0.4 + 0.6 * (i + BATCH) / trainItems.length));
        ui.trainStatus.textContent = `看照片中（第 2 輪，變化版本）… ${Math.min(i + BATCH, trainItems.length)} / ${trainItems.length}`;
        await tf.nextFrame();
      }
    }
    setProgress(P.embed);

    // 照片少的類別給比較高的權重，避免模型偏心照片多的類別
    const counts = new Array(n).fill(0);
    trainItems.forEach((it) => counts[it.label]++);
    const classWeights = counts.map((c) => trainItems.length / (n * Math.max(1, c)));

    // --- 階段 A：訓練最後一小段（分類頭） ---
    const xs = tf.tensor2d(flatten(trainFeats, dim), [trainFeats.length, dim]);
    const ys = tf.oneHot(tf.tensor1d(trainLabels, "int32"), n).toFloat();
    const valFeats = valItems.map((it) => it.center);
    const vx = tf.tensor2d(flatten(valFeats, dim), [valFeats.length, dim]);
    const vy = tf.oneHot(tf.tensor1d(valItems.map((it) => it.label), "int32"), n).toFloat();
    const classWeight = {};
    classWeights.forEach((w, i) => { classWeight[i] = w; });

    head = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [dim], units: 128, activation: "relu",
          kernelRegularizer: tf.regularizers.l2({ l2: 1e-4 }) }),
        tf.layers.dropout({ rate: 0.4 }),
        tf.layers.dense({ units: n, activation: "softmax" }),
      ],
    });
    head.compile({ optimizer: tf.train.adam(0.001), loss: (a, b) => smoothedLoss(a, b), metrics: ["accuracy"] });

    const history = [];
    window.lastTrainHistory = history; // 給自動測試用
    let best = { acc: -1, loss: Infinity, epoch: 0, weights: null, phase: "A" };

    await head.fit(xs, ys, {
      epochs: headEpochs,
      batchSize: 64,
      shuffle: true,
      validationData: [vx, vy],
      classWeight,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const acc = logs.val_acc ?? logs.val_accuracy;
          history.push({ train: logs.acc ?? logs.accuracy, val: acc });
          // 記住「考試成績最好」的那一回合
          if (acc > best.acc || (acc === best.acc && logs.val_loss < best.loss)) {
            if (best.weights) best.weights.forEach((w) => w.dispose());
            best = { acc, loss: logs.val_loss, epoch: epoch + 1, weights: head.getWeights().map((w) => w.clone()), phase: "A" };
          }
          setProgress(P.embed + P.head * (epoch + 1) / headEpochs);
          ui.trainStatus.textContent = `訓練最後一段… 第 ${epoch + 1} / ${headEpochs} 回合，考試正確率 ${pct(acc)}`;
          drawChart(history, totalEpochs, headEpochs);
          if (stopRequested) head.stopTraining = true;
          await tf.nextFrame();
        },
      },
    });
    if (best.weights) {
      head.setWeights(best.weights);
      best.weights.forEach((w) => w.dispose());
      best.weights = null;
    }
    xs.dispose(); ys.dispose(); vy.dispose();

    let probData;
    if (deep && !stopRequested) {
      // --- 階段 B：深度訓練，連 MobileNet 後面幾層一起微調 ---
      const result = await fineTune({
        featureModel, head, trainItems, valItems, n, epochs: ftEpochs, classWeights, fromLayer: ui.ftRange.value,
        startAcc: best.acc,
        onEpoch: (epoch, trainAcc, valAcc) => {
          history.push({ train: trainAcc, val: valAcc });
          drawChart(history, totalEpochs, headEpochs);
          setProgress(P.embed + P.head + P.ft * (epoch + 1) / ftEpochs);
        },
        onStep: (epoch, done, total) => {
          setProgress(P.embed + P.head + P.ft * (epoch + done / total) / ftEpochs);
          ui.trainStatus.textContent = `深度訓練… 第 ${epoch + 1} / ${ftEpochs} 回合（${done} / ${total}）`;
        },
      });
      if (result.improved) best = { acc: result.acc, epoch: headEpochs + result.epoch, phase: "B" };
      probData = result.probData;
    }
    if (!probData) {
      const probs = head.predict(vx);
      probData = await probs.array();
      probs.dispose();
    }
    vx.dispose();

    // --- 一張照片看好幾次再平均（原圖、左右翻轉、放大一點），和只看一次比較 ---
    ui.trainStatus.textContent = "用「多看幾次」再考一次…";
    const trueLabels = valItems.map((it) => it.label);
    const ttaProbs = await evaluateTTA(featureModel, head, valItems);
    const plain = { acc: accuracyOf(probData, valItems), venom: venomReport(labels, trueLabels, probData, valItems) };
    const tta = { acc: accuracyOf(ttaProbs, valItems), venom: venomReport(labels, trueLabels, ttaProbs, valItems) };
    // 網頁最在意有毒判斷：多看幾次的有毒判斷比較好（或一樣好但蛇名比較準）才使用
    const score = (x) => (x.venom ? x.venom.sumAcc - x.venom.dangerousRate : 0) + x.acc * 0.001;
    const useTTA = score(tta) > score(plain); // 一樣好就只看一次，手機比較快

    const report = makeReport(labels, trueLabels, useTTA ? ttaProbs : probData, valItems, best, {
      useTTA, plain, tta,
      trainCount: trainItems.length, valCount: valItems.length, skipped, alpha, augCount,
      epochs: totalEpochs, deep, ftRange: deep ? FINE_TUNE_RANGES[ui.ftRange.value] : null, duplicates: duplicates.length, duplicateFiles: duplicates,
    });

    if (trained) { trained.head.dispose(); trained.featureModel.dispose(); }
    trained = { featureModel, head, labels, alpha, report, useTTA };
    featureModel = null; head = null;
    showReport(report);
    ui.trainStatus.textContent = stopRequested
      ? "已停止，使用目前為止最好的結果。"
      : deep && best.phase !== "B"
        ? `完成！深度訓練沒有比較好，使用第一階段的結果（第 ${best.epoch} 回合）。`
        : `完成！使用第 ${best.epoch} 回合的結果${best.phase === "B" ? "（深度訓練）" : ""}。`;
    setProgress(1);
  } catch (e) {
    console.error(e);
    ui.trainStatus.textContent = e.message === "已停止" ? "已停止。" : "訓練失敗：" + e.message;
    if (featureModel) featureModel.dispose();
    if (head) head.dispose();
  } finally {
    busy = false;
    ui.stopTrain.hidden = true;
    updateButtons();
  }
}

// 用完整模型（MobileNet + 分類頭）對考試照片打分數
async function evaluateFull(featureModel, head, valItems) {
  const probData = [];
  const BATCH = 32;
  for (let i = 0; i < valItems.length; i += BATCH) {
    const batch = valItems.slice(i, i + BATCH);
    const { canvases, owners } = await loadCanvases(batch, () => 1);
    if (!canvases.length) continue;
    const x = toInput(canvases);
    const p = tf.tidy(() => head.predict(featureModel.predict(x)));
    const arr = await p.array();
    x.dispose(); p.dispose();
    // 照原本順序放回去（壞掉的照片已在第 1 輪排除，這裡每張都會有結果）
    const byItem = new Map(owners.map((o, k) => [o, arr[k]]));
    batch.forEach((it) => probData.push(byItem.get(it)));
    await tf.nextFrame();
  }
  return probData;
}

// 多看幾次：每張照片看 3 個版本，把機率平均
const TTA_VIEWS = [
  { flip: false, zoom: 1 },
  { flip: true, zoom: 1 },
  { flip: false, zoom: 0.85 },
];

function drawView(bitmap, { flip, zoom }) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const side = Math.min(bitmap.width, bitmap.height) * zoom;
  const sx = (bitmap.width - side) / 2, sy = (bitmap.height - side) / 2;
  if (flip) { ctx.translate(IMAGE_SIZE, 0); ctx.scale(-1, 1); }
  ctx.drawImage(bitmap, sx, sy, side, side, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  return canvas;
}

async function predictTTA(featureModel, head, bitmaps) {
  const canvases = [];
  bitmaps.forEach((b) => TTA_VIEWS.forEach((v) => canvases.push(drawView(b, v))));
  const x = toInput(canvases);
  const p = tf.tidy(() => {
    const probs = head.predict(featureModel.predict(x));
    const n = probs.shape[1];
    return probs.reshape([bitmaps.length, TTA_VIEWS.length, n]).mean(1);
  });
  const arr = await p.array();
  x.dispose(); p.dispose();
  return arr;
}

async function evaluateTTA(featureModel, head, valItems) {
  const out = [];
  const BATCH = 16;
  for (let i = 0; i < valItems.length; i += BATCH) {
    const batch = valItems.slice(i, i + BATCH);
    const bitmaps = await Promise.all(batch.map(async (it) => createImageBitmap(await it.file.getFile())));
    out.push(...await predictTTA(featureModel, head, bitmaps));
    bitmaps.forEach((b) => b.close());
    await tf.nextFrame();
  }
  return out;
}

function accuracyOf(probData, valItems) {
  let correct = 0;
  probData.forEach((p, i) => { if (p.indexOf(Math.max(...p)) === valItems[i].label) correct++; });
  return correct / Math.max(1, probData.length);
}

async function fineTune({ featureModel, head, trainItems, valItems, n, epochs, classWeights, fromLayer, startAcc, onEpoch, onStep }) {
  const mobilenet = featureModel.layers[0];
  const start = mobilenet.layers.findIndex((l) => l.name.startsWith(fromLayer));
  if (start < 0) throw new Error("找不到 MobileNet 的 " + fromLayer + " 層");
  const vars = [
    ...mobilenet.layers.slice(start).flatMap((l) => l.trainableWeights),
    ...head.trainableWeights,
  ].map((w) => w.val);
  const optimizer = tf.train.adam(FINE_TUNE_LR);
  const BATCH = 32;
  // 學習率：第一回合慢慢加大（避免一開始就把 MobileNet 弄亂），之後慢慢變小
  const stepsPerEpoch = Math.ceil(trainItems.length / BATCH);
  const totalSteps = stepsPerEpoch * epochs;
  let step = 0;
  const learningRateAt = (k) => FINE_TUNE_LR * Math.min(1, (k + 1) / stepsPerEpoch) *
    0.5 * (1 + Math.cos(Math.PI * k / totalSteps));

  // 一開始的成績（階段 A 最好的結果），只有比它好才換掉
  // 先存一份開始時的參數，深度訓練沒有變好就還原
  let bestAcc = startAcc, bestEpoch = 0, bestProbs = null;
  let bestVals = vars.map((v) => tf.keep(v.clone()));

  for (let epoch = 0; epoch < epochs; epoch++) {
    if (stopRequested) break;
    const order = shuffle([...trainItems]);
    let correct = 0, seen = 0;
    for (let i = 0; i < order.length; i += BATCH) {
      if (stopRequested) break;
      // 每一回合都重新隨機變化，模型每次看到的樣子都不一樣
      const { canvases, owners } = await loadCanvases(order.slice(i, i + BATCH), () => 1, true);
      if (!canvases.length) continue;
      const x = toInput(canvases);
      const y = tf.tidy(() => tf.oneHot(tf.tensor1d(owners.map((o) => o.label), "int32"), n).toFloat());
      const w = tf.tensor1d(owners.map((o) => classWeights[o.label]));
      let preds = null;
      optimizer.learningRate = learningRateAt(step++);
      optimizer.minimize(() => {
        // MobileNet 的 BatchNorm 維持固定（training: false），只有分類頭的 dropout 開著
        const feats = featureModel.apply(x, { training: false });
        const p = head.apply(feats, { training: true });
        preds = tf.keep(p.argMax(1));
        return smoothedLoss(y, p, w);
      }, false, vars);
      const predArr = await preds.data();
      owners.forEach((o, k) => { if (predArr[k] === o.label) correct++; });
      seen += owners.length;
      tf.dispose([x, y, w, preds]);
      onStep(epoch, Math.min(i + BATCH, order.length), order.length);
      await tf.nextFrame();
    }
    if (stopRequested && seen < order.length) break;

    const probData = await evaluateFull(featureModel, head, valItems);
    const valAcc = accuracyOf(probData, valItems);
    onEpoch(epoch, correct / Math.max(1, seen), valAcc);
    if (valAcc > bestAcc) {
      tf.dispose(bestVals);
      bestVals = vars.map((v) => tf.keep(v.clone()));
      bestAcc = valAcc; bestEpoch = epoch + 1; bestProbs = probData;
    }
  }
  optimizer.dispose();

  vars.forEach((v, i) => v.assign(bestVals[i]));
  tf.dispose(bestVals);
  if (bestProbs) return { improved: true, acc: bestAcc, epoch: bestEpoch, probData: bestProbs };
  // 深度訓練沒有比較好：已還原成階段 A 的結果
  return { improved: false, probData: null };
}

function flatten(vectors, dim) {
  const out = new Float32Array(vectors.length * dim);
  vectors.forEach((v, i) => out.set(v, i * dim));
  return out;
}

function drawChart(history, epochs, headEpochs = epochs) {
  const c = ui.chart;
  c.hidden = false;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pad = 30;
  ctx.clearRect(0, 0, W, H);
  ctx.font = "12px sans-serif";
  ctx.fillStyle = "#4F6455";
  ctx.strokeStyle = "#C9D8B8";
  for (const p of [0, 0.5, 0.8, 1]) {
    const y = H - pad - p * (H - 2 * pad);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 10, y); ctx.stroke();
    ctx.fillText(Math.round(p * 100) + "%", 0, y + 4);
  }
  const line = (key, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach((h, i) => {
      const x = pad + (i / Math.max(1, epochs - 1)) * (W - pad - 10);
      const y = H - pad - h[key] * (H - 2 * pad);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.lineWidth = 1;
  };
  if (headEpochs < epochs) {
    // 虛線：從這裡開始深度訓練
    const x = pad + ((headEpochs - 0.5) / Math.max(1, epochs - 1)) * (W - pad - 10);
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "#8A5A00";
    ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, H - pad); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = "#8A5A00"; ctx.fillText("深度訓練 →", x + 4, H - pad - 4);
  }
  line("train", "#9DB88A");
  line("val", "#3F6B2A");
  ctx.fillStyle = "#9DB88A"; ctx.fillText("■ 練習題正確率", pad + 10, 14);
  ctx.fillStyle = "#3F6B2A"; ctx.fillText("■ 考試正確率", pad + 130, 14);
}

function makeReport(labels, trueLabels, probData, valInfo, best, meta) {
  const n = labels.length;
  const confusion = labels.map(() => new Array(n).fill(0));
  const wrong = [];
  let correct = 0, confident = 0, confidentCorrect = 0;
  probData.forEach((p, i) => {
    const pred = p.indexOf(Math.max(...p));
    const t = trueLabels[i];
    confusion[t][pred]++;
    if (pred === t) correct++;
    else wrong.push({ item: valInfo[i], truth: labels[t], pred: labels[pred], conf: p[pred] });
    if (p[pred] >= 0.8) { confident++; if (pred === t) confidentCorrect++; }
  });
  const perClass = labels.map((name, i) => {
    const total = confusion[i].reduce((a, b) => a + b, 0);
    let mostConfused = null, mc = 0;
    confusion[i].forEach((v, j) => { if (j !== i && v > mc) { mc = v; mostConfused = labels[j]; } });
    return { name, total, correct: confusion[i][i], acc: total ? confusion[i][i] / total : 0, mostConfused, mc };
  });
  wrong.sort((a, b) => b.conf - a.conf);
  return {
    labels, perClass, wrong, trueLabels, probData, valInfo,
    venom: venomReport(labels, trueLabels, probData, valInfo),
    thresholds: thresholdTable(labels, trueLabels, probData),
    acc: correct / Math.max(1, probData.length),
    confidentRatio: confident / Math.max(1, probData.length),
    confidentAcc: confidentCorrect / Math.max(1, confident),
    bestEpoch: best.epoch,
    ...meta,
  };
}

// 有毒判斷：網頁真正在意的是「有沒有毒」，不是蛇名
// 網頁（app.js 的 judge）用的規則，這裡要和網頁一模一樣：
//   有毒蛇機率加總 ≥ 門檻          → 至少說「可能有毒」（≥ 60% 而且 ≥ 門檻就直接說「有毒」）
//   不然，「不是蛇」比無毒蛇還像    → 「沒有偵測到蛇，請再拍」
//   不然，無毒蛇機率加總 ≥ 60%     → 「無毒」
//   都不是                          → 「無法確定，可能有毒」
const VENOM_SURE = 0.6;
const SAFE_SURE = 0.6;
const DEFAULT_VENOM_THRESHOLD = 0.3;
const THRESHOLD_CHOICES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5];

function venomFlags(labels) {
  return labels.map((name) => {
    const c = CLASSES.find((x) => x.name === name);
    return c ? c.venomous : null;
  });
}

function probSums(p, flag) {
  let pV = 0, pN = 0, pX = 0;
  p.forEach((v, j) => { if (flag[j] === true) pV += v; else if (flag[j] === false) pN += v; else pX += v; });
  return { pV, pN, pX };
}

// 回傳網頁會說什麼：venom（有毒）、maybe（可能有毒）、retake（請再拍）、safe（無毒）、unsure（無法確定，可能有毒）
function decide(p, flag, threshold) {
  const { pV, pN, pX } = probSums(p, flag);
  if (pV >= Math.max(VENOM_SURE, threshold)) return "venom";
  if (pV >= threshold) return "maybe";
  if (pX >= pN) return "retake";
  if (pN >= SAFE_SURE) return "safe";
  return "unsure";
}

function venomReport(labels, trueLabels, probData, valInfo, threshold = DEFAULT_VENOM_THRESHOLD) {
  const flag = venomFlags(labels);
  if (!flag.includes(true) || !flag.includes(false)) return null; // 要同時有有毒和無毒的蛇才有意義

  const r = {
    threshold,
    snakes: 0, sumCorrect: 0,               // 用「機率加總」判斷有毒 / 無毒
    venomTotal: 0, dangerous: [], retake: 0, unsure: 0, venomShown: 0,
    safeTotal: 0, safeShown: 0, safeWrongVenom: 0, safeMaybe: 0,
    perSpecies: {},                          // 每種有毒蛇：被認成無毒蛇幾次、被網頁直接說無毒幾次
  };
  probData.forEach((p, i) => {
    const t = trueLabels[i];
    const truth = flag[t];
    if (truth === null) return; // 「不是蛇」不算
    r.snakes++;

    // 方法一：有毒機率加總 vs 無毒機率加總
    const { pV, pN, pX } = probSums(p, flag);
    const sumSaysVenom = pV >= pN && pV >= pX;
    const sumSaysSafe = pN > pV && pN >= pX;
    if ((truth && sumSaysVenom) || (!truth && sumSaysSafe)) r.sumCorrect++;

    // 方法二：照網頁的規則（和 app.js 的 judge 一樣）
    const pred = p.indexOf(Math.max(...p));
    const app = decide(p, flag, threshold);

    if (truth) {
      r.venomTotal++;
      const s = (r.perSpecies[labels[t]] ||= { total: 0, asSafeSpecies: 0, shownSafe: 0, to: {} });
      s.total++;
      if (flag[pred] === false) { s.asSafeSpecies++; s.to[labels[pred]] = (s.to[labels[pred]] || 0) + 1; }
      if (app === "safe") {
        s.shownSafe++;
        r.dangerous.push({ item: valInfo[i], truth: labels[t], pred: labels[pred], conf: p[pred], pV });
      } else if (app === "retake") r.retake++;
      else if (app === "venom") r.venomShown++;
      else r.unsure++;
    } else {
      r.safeTotal++;
      if (app === "safe") r.safeShown++;
      else if (app === "venom") r.safeWrongVenom++;
      else if (app !== "retake") r.safeMaybe++;
    }
  });
  r.sumAcc = r.sumCorrect / Math.max(1, r.snakes);
  r.dangerousRate = r.dangerous.length / Math.max(1, r.venomTotal);
  r.dangerous.sort((a, b) => a.pV - b.pV);
  return r;
}

// 門檻模擬：每個門檻下，網頁會怎麼回答考試照片
function thresholdTable(labels, trueLabels, probData) {
  const flag = venomFlags(labels);
  if (!flag.includes(true) || !flag.includes(false)) return null;
  return THRESHOLD_CHOICES.map((thr) => {
    const row = { thr, danger: 0, venomWarn: 0, venomRetake: 0, venomTotal: 0, safeShown: 0, safeAlarm: 0, safeTotal: 0 };
    probData.forEach((p, i) => {
      const truth = flag[trueLabels[i]];
      if (truth === null) return;
      const app = decide(p, flag, thr);
      if (truth) {
        row.venomTotal++;
        if (app === "safe") row.danger++;
        else if (app === "retake") row.venomRetake++;
        else row.venomWarn++;
      } else {
        row.safeTotal++;
        if (app === "safe") row.safeShown++;
        else if (app !== "retake") row.safeAlarm++;
      }
    });
    return row;
  });
}

function ttaHtml(r) {
  if (!r.plain || !r.tta) return "";
  const row = (name, x, used) => `<tr${used ? ' class="good"' : ""}><td>${name}${used ? "（使用）" : ""}</td><td>${pct(x.acc)}</td>` +
    `<td>${x.venom ? pct(x.venom.sumAcc) : "—"}</td><td>${x.venom ? x.venom.dangerous.length : "—"}</td></tr>`;
  return `
    <h3>只看一次 vs 多看幾次</h3>
    <p class="muted small">「多看幾次」是把照片的原圖、左右翻轉、放大一點各看一次，再把答案平均。小工具會自動選有毒判斷比較好的那個，下面的成績單都是用選到的方法算的。</p>
    <table><thead><tr><th>方法</th><th>蛇名正確率</th><th>有毒 / 無毒判斷</th><th>有毒蛇被說成無毒</th></tr></thead><tbody>
      ${row("只看一次", r.plain, !r.useTTA)}${row("多看幾次", r.tta, r.useTTA)}
    </tbody></table>`;
}

function venomHtml(v) {
  if (!v) return "";
  const rows = Object.entries(v.perSpecies).map(([name, s]) => {
    const top = Object.entries(s.to).sort((a, b) => b[1] - a[1])[0];
    return `<tr><td>${name}</td><td>${s.total}</td>` +
      `<td>${s.asSafeSpecies}${top ? `（最多是「${top[0]}」${top[1]} 次）` : ""}</td>` +
      `<td class="${s.shownSafe ? "bad" : "good"}"><b>${s.shownSafe}</b></td></tr>`;
  }).join("");
  return `
    <h3>有毒判斷（網頁最重要的事）</h3>
    <p class="big">有毒 / 無毒判斷正確率：<b class="${pctClass(v.sumAcc)}">${pct(v.sumAcc)}</b>
      <span class="muted small">（${v.snakes} 張蛇的考試照片；把所有有毒蛇的機率加起來、無毒蛇的機率加起來，比較哪邊大）</span></p>
    <p>照網頁的規則（有毒蛇機率加總 ≥ <b>${pct0(v.threshold)}</b> 就說「可能有毒」），${v.venomTotal} 張<b>有毒蛇</b>的照片：</p>
    <ul>
      <li>直接說「有毒」：${v.venomShown} 張</li>
      <li>說「可能有毒」或「無法確定，可能有毒」：${v.unsure} 張（安全，會提醒保持距離）</li>
      <li>說「沒有偵測到蛇，請再拍」：${v.retake} 張</li>
      <li class="${v.dangerous.length ? "bad" : "good"}"><b>直接說「無毒」（最危險）：${v.dangerous.length} 張（${pct(v.dangerousRate)}）</b></li>
    </ul>
    <p>${v.safeTotal} 張<b>無毒蛇</b>的照片：網頁直接說「無毒」${v.safeShown} 張，說成「有毒」${v.safeWrongVenom} 張，「可能有毒」${v.safeMaybe} 張，其餘是「請再拍」。</p>
    <table><thead><tr><th>有毒蛇</th><th>考試張數</th><th>第一名猜成無毒蛇</th><th>網頁直接說無毒</th></tr></thead><tbody>${rows}</tbody></table>
    ${v.dangerous.length ? `<h4>網頁會直接說「無毒」的有毒蛇照片</h4><div class="wrong-grid" id="danger-grid"></div>` : ""}`;
}

function thresholdHtml(rows, chosen) {
  if (!rows) return "";
  const body = rows.map((x) => `<tr${x.thr === chosen ? ' class="chosen"' : ""}>` +
    `<td>${pct0(x.thr)}${x.thr === chosen ? "（使用）" : ""}</td>` +
    `<td class="${x.danger ? "bad" : "good"}"><b>${x.danger}</b>（${pct(x.danger / Math.max(1, x.venomTotal))}）</td>` +
    `<td>${x.venomWarn}</td><td>${x.safeShown}（${pct(x.safeShown / Math.max(1, x.safeTotal))}）</td>` +
    `<td>${x.safeAlarm}</td></tr>`).join("");
  const options = THRESHOLD_CHOICES.map((t) => `<option value="${t}"${t === chosen ? " selected" : ""}>${pct0(t)}</option>`).join("");
  return `
    <h3>網頁的有毒門檻要設多少？</h3>
    <p class="muted small">網頁把所有有毒蛇的機率加起來，超過門檻就提醒「可能有毒」。門檻越低越安全（有毒蛇比較不會被說成無毒），但無毒蛇也越常被說「可能有毒」。下面是每個門檻用這次考試照片模擬的結果。</p>
    <table><thead><tr><th>門檻</th><th>有毒蛇被說成「無毒」</th><th>有毒蛇有被提醒有毒</th><th>無毒蛇直接說「無毒」</th><th>無毒蛇被說「可能有毒」</th></tr></thead><tbody>${body}</tbody></table>
    <p><label>匯出給網頁用的門檻：<select id="venom-thr">${options}</select></label>
      <span class="muted small">選好再按「匯出模型」，門檻會存在 metadata.json，網頁會自動使用。</span></p>`;
}

function addThumb(grid, w) {
  (async () => {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = URL.createObjectURL(await w.item.file.getFile());
    const cap = document.createElement("figcaption");
    cap.innerHTML = `正確：${w.truth}<br>猜成：<span class="bad">${w.pred}</span> ${pct(w.conf)}${w.pV !== undefined ? `<br>有毒機率加總 ${pct(w.pV)}` : ""}<br><span class="muted">${w.item.file.name}</span>`;
    fig.append(img, cap);
    grid.appendChild(fig);
  })();
}

function pctClass(v) { return v >= 0.85 ? "good" : v >= 0.65 ? "mid" : "bad"; }
function pct(v) { return (v * 100).toFixed(1) + "%"; }
function pct0(v) { return Math.round(v * 100) + "%"; }

function showReport(r) {
  const rows = r.perClass.map((c) =>
    `<tr><td>${c.name}</td><td>${c.correct} / ${c.total}</td>` +
    `<td class="${pctClass(c.acc)}">${pct(c.acc)}</td>` +
    `<td>${c.mostConfused ? `常被認成「${c.mostConfused}」（${c.mc} 次）` : "—"}</td></tr>`).join("");

  ui.report.innerHTML = `
    <h3>成績單</h3>
    <p class="big">考試正確率：<b class="${pctClass(r.acc)}">${pct(r.acc)}</b>
      <span class="muted small">（用 ${r.valCount} 張模型沒看過的照片考試，練習用了 ${r.trainCount} 張${r.skipped ? `，${r.skipped} 張壞掉的照片已略過` : ""}${r.duplicates ? `，${r.duplicates} 張重複照片已排除` : ""}）</span></p>
    <p>蛇名信心度 80% 以上的照片有 <b>${pct(r.confidentRatio)}</b>，這些照片裡蛇名答對 <b>${pct(r.confidentAcc)}</b>。</p>
    ${ttaHtml(r)}
    ${venomHtml(r.venom)}
    ${thresholdHtml(r.thresholds, r.venom ? r.venom.threshold : null)}
    <h3>蛇名</h3>
    <table><thead><tr><th>類別</th><th>答對</th><th>正確率</th><th>最容易搞混</th></tr></thead><tbody>${rows}</tbody></table>
    ${r.duplicates ? `<details><summary>排除的重複照片（${r.duplicates} 張）</summary><p class="muted small">這些照片和別張幾乎一模一樣，訓練時沒有用。如果同一張照片出現在兩個類別，兩張都會排除，請檢查哪一個放錯了。</p><p class="small">${r.duplicateFiles.slice(0, 200).map((it) => `${r.labels[it.label]}／${it.file.name}`).join("、")}</p></details>` : ""}
    <h3>答錯的照片（最有把握卻答錯的排前面）</h3>
    <p class="muted small">看看是不是照片本身有問題（例如只拍到手、拍到別的動物、太模糊）。有問題就從資料夾刪掉，再訓練一次。檔名可以在工作資料夾的「照片」裡找到。</p>
    <div class="wrong-grid" id="wrong-grid"></div>`;
  ui.report.hidden = false;

  const grid = $("wrong-grid");
  if (r.wrong.length === 0) grid.innerHTML = '<p class="good">全部答對！</p>';
  r.wrong.slice(0, 60).forEach((w) => addThumb(grid, w));
  const danger = $("danger-grid");
  if (danger) r.venom.dangerous.slice(0, 60).forEach((w) => addThumb(danger, w));
  const thrSelect = $("venom-thr");
  if (thrSelect) thrSelect.addEventListener("change", () => {
    // 換門檻：重新算有毒判斷，成績單重畫
    r.venom = venomReport(r.labels, r.trueLabels, r.probData, r.valInfo, parseFloat(thrSelect.value));
    showReport(r);
  });
}

// =====================================================
// 步驟 3：試試看、匯出
// =====================================================

async function tryPhoto() {
  const file = ui.tryFile.files[0];
  if (!file || !trained) return;
  const bitmap = await createImageBitmap(file);
  const canvas = drawImage(bitmap, false);
  bitmap.close();
  ui.tryPreview.src = canvas.toDataURL();
  ui.tryPreview.hidden = false;

  let p;
  if (trained.useTTA) {
    const b2 = await createImageBitmap(file);
    p = (await predictTTA(trained.featureModel, trained.head, [b2]))[0];
    b2.close();
  } else {
    const input = toInput([canvas]);
    const feats = trained.featureModel.predict(input);
    const probs = trained.head.predict(feats);
    p = Array.from(await probs.data());
    input.dispose(); feats.dispose(); probs.dispose();
  }

  const top = trained.labels.map((name, i) => ({ name, p: p[i] })).sort((a, b) => b.p - a.p).slice(0, 3);
  ui.tryResult.innerHTML = top.map((t, i) =>
    (i === 0 ? "<b>" : "") + `${t.name} ${pct(t.p)}` + (i === 0 ? "</b>" : "")).join("　");
}

function timestamp() {
  const d = new Date();
  const z = (x) => String(x).padStart(2, "0");
  return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}`;
}

function joinWeights(weightData) {
  if (!Array.isArray(weightData)) return weightData;
  const total = weightData.reduce((s, b) => s + b.byteLength, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  weightData.forEach((b) => { out.set(new Uint8Array(b), offset); offset += b.byteLength; });
  return out.buffer;
}

async function exportModel() {
  if (!trained) return;
  busy = true; updateButtons();
  ui.exportStatus.textContent = "匯出中…";
  try {
    // 把「MobileNet 底子 + 平均 + 分類頭」接成一個完整模型
    const full = tf.sequential();
    full.add(trained.featureModel);
    full.add(trained.head);

    let artifacts = null;
    await full.save(tf.io.withSaveHandler(async (a) => {
      artifacts = a;
      return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } };
    }));

    const modelJson = {
      modelTopology: artifacts.modelTopology,
      format: "layers-model",
      generatedBy: "TensorFlow.js tfjs-layers v" + tf.version.tfjs,
      convertedBy: null,
      weightsManifest: [{ paths: ["weights.bin"], weights: artifacts.weightSpecs }],
    };
    const r = trained.report;
    const metadata = {
      // 和 Teachable Machine 匯出的格式相同
      tfjsVersion: tf.version.tfjs,
      tmVersion: "2.4.10",
      packageVersion: "0.8.5",
      packageName: "@teachablemachine/image",
      timeStamp: new Date().toISOString(),
      userMetadata: {
        trainedWith: "snake-id/train",
        mobilenetAlpha: trained.alpha,
        validationAccuracy: Number(r.acc.toFixed(4)),
        trainPhotos: r.trainCount,
        validationPhotos: r.valCount,
        preprocess: "center crop, 224x224, pixel / 127.5 - 1",
        // 網頁接上模型時：useTTA 為 true 就把下面幾個版本的機率平均
        useTTA: trained.useTTA,
        ttaViews: trained.useTTA ? TTA_VIEWS : [],
        // 網頁的有毒判斷：有毒蛇機率加總 ≥ venomThreshold 就說「可能有毒」（成績單上選的）
        venomThreshold: r.venom ? r.venom.threshold : DEFAULT_VENOM_THRESHOLD,
        venomSure: VENOM_SURE,
        safeSure: SAFE_SURE,
      },
      modelName: "snake-id",
      labels: trained.labels,
      imageSize: IMAGE_SIZE,
    };

    const outRoot = await workDir.getDirectoryHandle(OUTPUT_DIR, { create: true });
    const folderName = timestamp();
    const out = await outRoot.getDirectoryHandle(folderName, { create: true });
    await writeFile(out, "model.json", new Blob([JSON.stringify(modelJson)], { type: "application/json" }));
    await writeFile(out, "weights.bin", new Blob([joinWeights(artifacts.weightData)]));
    await writeFile(out, "metadata.json", new Blob([JSON.stringify(metadata, null, 2)], { type: "application/json" }));
    await writeFile(out, "成績單.txt", new Blob([reportText(r)], { type: "text/plain" }));

    ui.exportStatus.innerHTML = `完成！檔案在工作資料夾的 <code>${OUTPUT_DIR}\\${folderName}</code>`;
    window.lastExportFolder = OUTPUT_DIR + "/" + folderName; // 給自動測試用
  } catch (e) {
    console.error(e);
    ui.exportStatus.textContent = "匯出失敗：" + e.message;
  } finally {
    busy = false;
    updateButtons();
  }
}

function reportText(r) {
  const lines = [
    "蛇類模型成績單",
    "匯出時間：" + new Date().toLocaleString("zh-TW"),
    `訓練方式：${r.deep ? `深度訓練，範圍${r.ftRange}` : "快速訓練"}，模型大小：MobileNet ${r.alpha}，每張照片變化版本：${r.augCount}，訓練回合：${r.epochs}（使用第 ${r.bestEpoch} 回合）`,
    `排除重複照片：${r.duplicates || 0} 張`,
    ...(r.plain && r.tta ? [`只看一次：蛇名 ${pct(r.plain.acc)}${r.plain.venom ? `，有毒判斷 ${pct(r.plain.venom.sumAcc)}，有毒被說成無毒 ${r.plain.venom.dangerous.length} 張` : ""}`,
      `多看幾次：蛇名 ${pct(r.tta.acc)}${r.tta.venom ? `，有毒判斷 ${pct(r.tta.venom.sumAcc)}，有毒被說成無毒 ${r.tta.venom.dangerous.length} 張` : ""}`,
      `使用：${r.useTTA ? "多看幾次" : "只看一次"}`] : []),
    `練習照片：${r.trainCount} 張，考試照片：${r.valCount} 張`,
    `考試正確率：${pct(r.acc)}`,
    `信心度 80% 以上的照片：${pct(r.confidentRatio)}，其中答對 ${pct(r.confidentAcc)}`,
    ...(r.venom ? [
      "",
      "有毒判斷：",
      `  有毒 / 無毒判斷正確率（機率加總）：${pct(r.venom.sumAcc)}`,
      `  網頁門檻：有毒蛇機率加總 ≥ ${pct0(r.venom.threshold)} 就說可能有毒`,
      `  有毒蛇照片 ${r.venom.venomTotal} 張：直接說有毒 ${r.venom.venomShown}，可能有毒 ${r.venom.unsure}，請再拍 ${r.venom.retake}，直接說無毒（最危險）${r.venom.dangerous.length}（${pct(r.venom.dangerousRate)}）`,
      `  無毒蛇照片 ${r.venom.safeTotal} 張：直接說無毒 ${r.venom.safeShown}，說成有毒 ${r.venom.safeWrongVenom}，可能有毒 ${r.venom.safeMaybe}`,
      ...Object.entries(r.venom.perSpecies).map(([name, s]) => `  ${name}：第一名猜成無毒蛇 ${s.asSafeSpecies} 次，網頁直接說無毒 ${s.shownSafe} 次`),
    ] : []),
    ...(r.thresholds ? [
      "",
      "門檻模擬（門檻：有毒蛇被說無毒／有毒蛇有被提醒／無毒蛇直接說無毒／無毒蛇被說可能有毒）：",
      ...r.thresholds.map((x) => `  ${pct0(x.thr)}：${x.danger}／${x.venomWarn}／${x.safeShown}／${x.safeAlarm}`),
    ] : []),
    "",
    "各類別：",
    ...r.perClass.map((c) => `  ${c.name}：${c.correct}/${c.total}（${pct(c.acc)}）` +
      (c.mostConfused ? `，常被認成 ${c.mostConfused}` : "")),
  ];
  return lines.join("\r\n");
}
