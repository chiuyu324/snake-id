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
const featureModels = {};    // 已載入的 MobileNet，依大小快取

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

// 載入 MobileNet（只有第一次需要網路下載，之後瀏覽器會快取）
async function loadFeatureModel(alpha) {
  if (featureModels[alpha]) return featureModels[alpha];
  const url = "https://storage.googleapis.com/teachable-machine-models/" +
    `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_${alpha}_${IMAGE_SIZE}_no_top/model.json`;
  const mobilenet = await tf.loadLayersModel(url);
  // MobileNet 最後輸出 7×7 的特徵圖，平均成一排 1280（或 1280×alpha）個數字
  const featureModel = tf.sequential();
  featureModel.add(mobilenet);
  featureModel.add(tf.layers.globalAveragePooling2d({}));
  featureModels[alpha] = featureModel;
  return featureModel;
}

// 把照片畫成 224×224。augment = true 時隨機裁切、翻轉、旋轉、調亮度，
// 讓模型看到「同一條蛇的不同樣子」，比較不會死背照片。
function drawImage(bitmap, augment) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const w = bitmap.width, h = bitmap.height;
  const side = Math.min(w, h);

  let cropSide = side, cx = w / 2, cy = h / 2;
  if (augment) {
    cropSide = side * (0.65 + Math.random() * 0.35);
    cx = cropSide / 2 + Math.random() * (w - cropSide);
    cy = cropSide / 2 + Math.random() * (h - cropSide);
    const b = 0.75 + Math.random() * 0.5;
    const ct = 0.8 + Math.random() * 0.4;
    const s = 0.8 + Math.random() * 0.4;
    ctx.filter = `brightness(${b}) contrast(${ct}) saturate(${s})`;
  }

  ctx.save();
  ctx.translate(IMAGE_SIZE / 2, IMAGE_SIZE / 2);
  if (augment) {
    ctx.rotate((Math.random() - 0.5) * (Math.PI / 6)); // ±15 度
    if (Math.random() < 0.5) ctx.scale(-1, 1);       // 左右翻轉
    // 旋轉後放大一點，避免角落出現空白
    const zoom = 1.2;
    ctx.scale(zoom, zoom);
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

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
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

  try {
    // --- 找照片、分成「練習用」和「考試用」 ---
    const labels = classes.map((c) => c.name);
    const valRatio = parseFloat(ui.val.value);
    const trainItems = [], valItems = [];
    for (let li = 0; li < labels.length; li++) {
      const files = shuffle(await listImageFiles(await classDir(labels[li], true)));
      if (files.length < 5) throw new Error(`「${labels[li]}」只有 ${files.length} 張照片，至少要 5 張（建議 50 張以上）`);
      const nVal = Math.max(1, Math.round(files.length * valRatio));
      files.forEach((f, i) => (i < nVal ? valItems : trainItems).push({ file: f, label: li }));
    }

    const alpha = ui.base.value;
    ui.trainStatus.textContent = "載入 MobileNet 底子…（第一次需要網路）";
    const featureModel = await loadFeatureModel(alpha);
    const dim = featureModel.outputs[0].shape[1];

    // --- 讓 MobileNet 看每張照片，把照片變成一排數字（特徵） ---
    const augCount = parseInt(ui.aug.value, 10);
    const trainFeats = [], trainLabels = [], valFeats = [], valLabels = [], valInfo = [];
    const allItems = [...trainItems.map((x) => ({ ...x, val: false })), ...valItems.map((x) => ({ ...x, val: true }))];
    const totalSteps = trainItems.length * (1 + augCount) + valItems.length;
    let step = 0, skipped = 0;
    const BATCH = 16;

    for (let i = 0; i < allItems.length; i += BATCH) {
      if (stopRequested) throw new Error("已停止");
      const batch = allItems.slice(i, i + BATCH);
      const canvases = [], owners = [];
      await Promise.all(batch.map(async (item) => {
        let bitmap;
        try {
          bitmap = await createImageBitmap(await item.file.getFile());
        } catch (e) {
          skipped++;
          return;
        }
        const versions = item.val ? 1 : 1 + augCount;
        for (let v = 0; v < versions; v++) {
          canvases.push(drawImage(bitmap, v > 0));
          owners.push(item);
        }
        bitmap.close();
      }));
      if (canvases.length === 0) continue;
      const data = await embed(featureModel, canvases);
      owners.forEach((item, k) => {
        const vec = data.slice(k * dim, (k + 1) * dim);
        if (item.val) { valFeats.push(vec); valLabels.push(item.label); valInfo.push(item); }
        else { trainFeats.push(vec); trainLabels.push(item.label); }
      });
      step += canvases.length;
      ui.trainProgress.value = 0.5 * step / totalSteps;
      ui.trainStatus.textContent = `看照片中… ${Math.min(step, totalSteps)} / ${totalSteps}`;
      await tf.nextFrame();
    }

    // --- 訓練最後一小段（分類頭） ---
    const n = labels.length;
    const xs = tf.tensor2d(flatten(trainFeats, dim), [trainFeats.length, dim]);
    const ys = tf.oneHot(tf.tensor1d(trainLabels, "int32"), n).toFloat();
    const vx = tf.tensor2d(flatten(valFeats, dim), [valFeats.length, dim]);
    const vy = tf.oneHot(tf.tensor1d(valLabels, "int32"), n).toFloat();

    // 照片少的類別給比較高的權重，避免模型偏心照片多的類別
    const counts = new Array(n).fill(0);
    trainLabels.forEach((l) => counts[l]++);
    const classWeight = {};
    counts.forEach((c, i) => { classWeight[i] = trainLabels.length / (n * Math.max(1, c)); });

    const head = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [dim], units: 128, activation: "relu",
          kernelRegularizer: tf.regularizers.l2({ l2: 1e-4 }) }),
        tf.layers.dropout({ rate: 0.4 }),
        tf.layers.dense({ units: n, activation: "softmax" }),
      ],
    });
    head.compile({ optimizer: tf.train.adam(0.001), loss: "categoricalCrossentropy", metrics: ["accuracy"] });

    const epochs = Math.max(1, parseInt(ui.epochs.value, 10) || 60);
    const history = [];
    let best = { acc: -1, loss: Infinity, epoch: 0, weights: null };

    await head.fit(xs, ys, {
      epochs,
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
            best = { acc, loss: logs.val_loss, epoch: epoch + 1, weights: head.getWeights().map((w) => w.clone()) };
          }
          ui.trainProgress.value = 0.5 + 0.5 * (epoch + 1) / epochs;
          ui.trainStatus.textContent = `訓練中… 第 ${epoch + 1} / ${epochs} 回合，考試正確率 ${(acc * 100).toFixed(1)}%`;
          drawChart(history, epochs);
          if (stopRequested) head.stopTraining = true;
          await tf.nextFrame();
        },
      },
    });

    if (best.weights) {
      head.setWeights(best.weights);
      best.weights.forEach((w) => w.dispose());
    }

    // --- 用考試照片打分數 ---
    const probs = head.predict(vx);
    const probData = await probs.array();
    probs.dispose();
    xs.dispose(); ys.dispose(); vx.dispose(); vy.dispose();

    const report = makeReport(labels, valLabels, probData, valInfo, best, {
      trainCount: trainItems.length, valCount: valItems.length, skipped, alpha, augCount, epochs,
    });

    if (trained && trained.head !== head) trained.head.dispose();
    trained = { featureModel, head, labels, alpha, report };
    showReport(report);
    ui.trainStatus.textContent = stopRequested
      ? "已停止，使用目前為止最好的結果。"
      : `完成！使用第 ${best.epoch} 回合的結果。`;
    ui.trainProgress.value = 1;
  } catch (e) {
    console.error(e);
    ui.trainStatus.textContent = e.message === "已停止" ? "已停止。" : "訓練失敗：" + e.message;
  } finally {
    busy = false;
    ui.stopTrain.hidden = true;
    updateButtons();
  }
}

function flatten(vectors, dim) {
  const out = new Float32Array(vectors.length * dim);
  vectors.forEach((v, i) => out.set(v, i * dim));
  return out;
}

function drawChart(history, epochs) {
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
    labels, perClass, wrong,
    acc: correct / Math.max(1, probData.length),
    confidentRatio: confident / Math.max(1, probData.length),
    confidentAcc: confidentCorrect / Math.max(1, confident),
    bestEpoch: best.epoch,
    ...meta,
  };
}

function pctClass(v) { return v >= 0.85 ? "good" : v >= 0.65 ? "mid" : "bad"; }
function pct(v) { return (v * 100).toFixed(1) + "%"; }

function showReport(r) {
  const rows = r.perClass.map((c) =>
    `<tr><td>${c.name}</td><td>${c.correct} / ${c.total}</td>` +
    `<td class="${pctClass(c.acc)}">${pct(c.acc)}</td>` +
    `<td>${c.mostConfused ? `常被認成「${c.mostConfused}」（${c.mc} 次）` : "—"}</td></tr>`).join("");

  ui.report.innerHTML = `
    <h3>成績單</h3>
    <p class="big">考試正確率：<b class="${pctClass(r.acc)}">${pct(r.acc)}</b>
      <span class="muted small">（用 ${r.valCount} 張模型沒看過的照片考試，練習用了 ${r.trainCount} 張${r.skipped ? `，${r.skipped} 張壞掉的照片已略過` : ""}）</span></p>
    <p>網頁設定信心度 80% 以上才顯示答案：有 <b>${pct(r.confidentRatio)}</b> 的照片達到 80%，這些照片裡答對 <b>${pct(r.confidentAcc)}</b>。</p>
    <table><thead><tr><th>類別</th><th>答對</th><th>正確率</th><th>最容易搞混</th></tr></thead><tbody>${rows}</tbody></table>
    <h3>答錯的照片（最有把握卻答錯的排前面）</h3>
    <p class="muted small">看看是不是照片本身有問題（例如只拍到手、拍到別的動物、太模糊）。有問題就從資料夾刪掉，再訓練一次。檔名可以在工作資料夾的「照片」裡找到。</p>
    <div class="wrong-grid" id="wrong-grid"></div>`;
  ui.report.hidden = false;

  const grid = $("wrong-grid");
  if (r.wrong.length === 0) grid.innerHTML = '<p class="good">全部答對！</p>';
  r.wrong.slice(0, 60).forEach(async (w) => {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = URL.createObjectURL(await w.item.file.getFile());
    const cap = document.createElement("figcaption");
    cap.innerHTML = `正確：${w.truth}<br>猜成：<span class="bad">${w.pred}</span> ${pct(w.conf)}<br><span class="muted">${w.item.file.name}</span>`;
    fig.append(img, cap);
    grid.appendChild(fig);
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

  const input = toInput([canvas]);
  const feats = trained.featureModel.predict(input);
  const probs = trained.head.predict(feats);
  const p = await probs.data();
  input.dispose(); feats.dispose(); probs.dispose();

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
    `模型大小：MobileNet ${r.alpha}，每張照片變化版本：${r.augCount}，訓練回合：${r.epochs}（使用第 ${r.bestEpoch} 回合）`,
    `練習照片：${r.trainCount} 張，考試照片：${r.valCount} 張`,
    `考試正確率：${pct(r.acc)}`,
    `信心度 80% 以上的照片：${pct(r.confidentRatio)}，其中答對 ${pct(r.confidentAcc)}`,
    "",
    "各類別：",
    ...r.perClass.map((c) => `  ${c.name}：${c.correct}/${c.total}（${pct(c.acc)}）` +
      (c.mostConfused ? `，常被認成 ${c.mostConfused}` : "")),
  ];
  return lines.join("\r\n");
}
