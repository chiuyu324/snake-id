// =====================================================
// 台灣蛇類辨識 — 主程式
// v0.8：接上訓練小工具（或 Teachable Machine）匯出的模型。
// model 資料夾沒有模型時，會顯示「示範」結果。
// v1.0：模型不確定時，請 Gemini 幫忙看（要先部署 worker/ 裡的中繼站）。
// =====================================================

// ----- 設定 -----
const CONFIG = {
  // 訓練好的模型放在這個資料夾（model.json、weights.bin、metadata.json）
  modelUrl: "./model/",
  // 有毒判斷：把所有有毒蛇的機率加起來
  //   加總 ≥ venomThreshold → 「可能有毒」；加總 ≥ venomSure → 直接說「有毒」
  // metadata.json 裡有 venomThreshold（訓練小工具成績單上選的）時，用 metadata 的值
  venomThreshold: 0.3,
  venomSure: 0.6,
  // 無毒蛇機率加總要到這個值，才直接說「無毒」
  safeSure: 0.6,

  // ----- Gemini 輔助判斷 -----
  // 模型結果是「可能有毒」時，把照片送到中繼站問 Gemini。
  // 填 Cloudflare Worker 的網址（例如 "https://snake-gemini.xxx.workers.dev"）；空字串 = 不使用
  geminiUrl: "https://snake-gemini.sarah032497.workers.dev/",
  // 等 Gemini 最多幾毫秒，超過就只顯示模型的結果（中繼站太忙時會自動換備用模型，所以多等一點）
  geminiTimeout: 15000,
  // Gemini 說無毒時，要有這麼大的把握（而且模型也偏向無毒），標題才會說「無毒」
  geminiSafeSure: 0.8,
};

// 13 個類別，以及是否有毒（之後模型的類別名稱要跟這裡一致）
const SPECIES = {
  "龜殼花": { venomous: true },
  "赤尾青竹絲": { venomous: true },
  "百步蛇": { venomous: true },
  "鎖鏈蛇": { venomous: true },
  "雨傘節": { venomous: true },
  "眼鏡蛇": { venomous: true },
  "大頭蛇": { venomous: false },
  "青蛇": { venomous: false },
  "白梅花蛇": { venomous: false },
  "南蛇": { venomous: false },
  "臭青公": { venomous: false },
  "紅斑蛇": { venomous: false },
  "不是蛇": { venomous: null },
};

// ----- 取得畫面上的元素 -----
const video = document.getElementById("video");
const snapshot = document.getElementById("snapshot");
const cameraStatus = document.getElementById("camera-status");
const errorPanel = document.getElementById("error-panel");
const errorTitle = document.getElementById("error-title");
const errorMessage = document.getElementById("error-message");
const retryButton = document.getElementById("retry-button");
const captureButton = document.getElementById("capture-button");
const closeButton = document.getElementById("close-button");
const photoInput = document.getElementById("photo-input");

const resultOverlay = document.getElementById("result-overlay");
const resultCard = document.getElementById("result");
const resultPhoto = document.getElementById("result-photo");
const resultDemo = document.getElementById("result-demo");
const resultName = document.getElementById("result-name");
const resultMessage = document.getElementById("result-message");
const resultConfidence = document.getElementById("result-confidence");
const resultHint = document.getElementById("result-hint");
const resultSpecies = document.getElementById("result-species");
const resultMore = document.getElementById("result-more");
const resultMoreSummary = document.getElementById("result-more-summary");
const resultSpeciesRest = document.getElementById("result-species-rest");
const resultNote = document.getElementById("result-note");
const resultGemini = document.getElementById("result-gemini");
const geminiSpecies = document.getElementById("gemini-species");
const geminiTag = document.getElementById("gemini-tag");
const geminiReason = document.getElementById("gemini-reason");

let stream = null;

// =====================================================
// 相機
// =====================================================

async function startCamera() {
  hideError();
  setStatus("正在開啟相機…");
  captureButton.disabled = true;

  // 手機瀏覽器只允許在 HTTPS 網址使用相機
  if (!window.isSecureContext) {
    showError(
      "網址不是 HTTPS",
      "手機只允許在 https:// 開頭的網址使用相機。\n請改用 GitHub Pages 的網址打開這個網站。"
    );
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(
      "這個瀏覽器不支援相機",
      "請改用 iPhone 的 Safari，或 Android 的 Chrome 打開。"
    );
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" }, // 優先使用後鏡頭
        width: { ideal: 1280 },
        height: { ideal: 1280 },
      },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    setStatus("把蛇放在框框裡，再按下拍照");
    captureButton.disabled = false;
  } catch (error) {
    handleCameraError(error);
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
}

function handleCameraError(error) {
  console.error("相機錯誤：", error);

  if (error.name === "NotAllowedError" || error.name === "SecurityError") {
    showError(
      "沒有相機權限",
      "請允許這個網站使用相機。\n\niPhone：點網址列左邊的「大小」圖示 → 網站設定 → 相機 → 允許，再按「再試一次」。\n\nAndroid：點網址列左邊的圖示 → 權限 → 相機 → 允許。"
    );
  } else if (error.name === "NotFoundError" || error.name === "OverconstrainedError") {
    showError("找不到相機", "這台裝置好像沒有可以用的相機。");
  } else if (error.name === "NotReadableError") {
    showError(
      "相機正在被使用",
      "可能有其他 app 正在使用相機。\n請先關掉它們，再按「再試一次」。"
    );
  } else {
    showError(
      "相機無法開啟",
      "請重新整理頁面再試一次，或改用 iPhone 的 Safari、Android 的 Chrome 打開。\n（錯誤代碼：" + error.name + "）"
    );
  }
}

// =====================================================
// 拍照與重拍
// =====================================================

async function capture() {
  if (!stream) return;

  // 把目前的畫面畫到 canvas 上，當作定格的照片
  snapshot.width = video.videoWidth;
  snapshot.height = video.videoHeight;
  snapshot.getContext("2d").drawImage(video, 0, 0);

  snapshot.hidden = false;
  video.hidden = true;
  captureButton.disabled = true;
  setStatus("辨識中…");

  const result = await classify(snapshot);
  setThumbnail(snapshot);
  showResult(result);
  setStatus("");
}

// 從相簿選一張照片辨識（電腦測試、或已經拍好的照片）
async function pickPhoto() {
  const file = photoInput.files[0];
  photoInput.value = "";
  if (!file) return;
  const bitmap = await createImageBitmap(file);
  snapshot.width = bitmap.width;
  snapshot.height = bitmap.height;
  snapshot.getContext("2d").drawImage(bitmap, 0, 0);
  bitmap.close();

  snapshot.hidden = false;
  video.hidden = true;
  captureButton.disabled = true;
  setStatus("辨識中…");
  const result = await classify(snapshot);
  setThumbnail(snapshot);
  showResult(result);
  setStatus("");
}

// 結果卡片上方的縮圖：照片中間的正方形（就是模型看的範圍）
function setThumbnail(image) {
  const size = 240;
  const canvas = drawView(image, image.width, image.height);
  const thumb = document.createElement("canvas");
  thumb.width = thumb.height = size;
  thumb.getContext("2d").drawImage(canvas, 0, 0, size, size);
  resultPhoto.src = thumb.toDataURL("image/jpeg", 0.85);
  resultPhoto.hidden = false;
}

// 按「關閉」：關掉結果對話框，回到相機
function closeResult() {
  resultOverlay.hidden = true;
  snapshot.hidden = true;
  video.hidden = false;
  captureButton.disabled = !stream;
  setStatus(stream ? "把蛇放在框框裡，再按下拍照" : "");
  captureButton.focus({ preventScroll: true });
}

// =====================================================
// 辨識
// =====================================================

const IMAGE_SIZE = 224;
let model = null;       // 載入的模型
let labels = [];        // 類別名稱（照 metadata.json 的順序）
let ttaViews = [];      // 「多看幾次」的版本；空的就只看一次
let modelReady = loadModel();

async function loadModel() {
  if (!window.tf) return false; // TensorFlow.js 沒載到（例如沒網路）
  try {
    const metaRes = await fetch(CONFIG.modelUrl + "metadata.json", { cache: "no-cache" });
    if (!metaRes.ok) return false; // 還沒放模型
    const meta = await metaRes.json();
    model = await tf.loadLayersModel(CONFIG.modelUrl + "model.json");
    labels = meta.labels || [];
    const um = meta.userMetadata || {};
    if (um.useTTA && Array.isArray(um.ttaViews) && um.ttaViews.length) ttaViews = um.ttaViews;
    for (const key of ["venomThreshold", "venomSure", "safeSure"]) {
      if (typeof um[key] === "number") CONFIG[key] = um[key];
    }
    // 先跑一次空白圖，讓第一次拍照不會等太久
    tf.tidy(() => model.predict(tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3])));
    const unknown = labels.filter((name) => !(name in SPECIES));
    if (unknown.length) console.warn("這些類別名稱不在 SPECIES 清單裡，為了安全會當作有毒：", unknown);
    console.log("模型載入完成：", labels.length, "類，多看幾次：", ttaViews.length > 0, "，有毒門檻：", CONFIG.venomThreshold);
    return true;
  } catch (error) {
    console.error("模型載入失敗：", error);
    model = null;
    return false;
  }
}

// 把照片中間的正方形畫成 224×224（和訓練小工具一樣）；flip 左右翻轉、zoom < 1 放大中間
function drawView(source, width, height, { flip = false, zoom = 1 } = {}) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  const side = Math.min(width, height) * zoom;
  if (flip) { ctx.translate(IMAGE_SIZE, 0); ctx.scale(-1, 1); }
  ctx.drawImage(source, (width - side) / 2, (height - side) / 2, side, side, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  return canvas;
}

// 回傳每個類別的機率（多看幾次時是平均）
async function predict(image) {
  const views = ttaViews.length ? ttaViews : [{ flip: false, zoom: 1 }];
  const canvases = views.map((v) => drawView(image, image.width, image.height, v));
  const probs = tf.tidy(() => {
    const x = tf.stack(canvases.map((c) => tf.browser.fromPixels(c))).toFloat().div(127.5).sub(1);
    return model.predict(x).mean(0);
  });
  const data = Array.from(await probs.data());
  probs.dispose();
  return data;
}

// 有毒判斷：看「所有有毒蛇的機率加起來」有多少，不只看第一名
// 訓練小工具成績單的模擬（trainer.js 的 decide）用的是同一套規則
function judge(probs) {
  let pV = 0, pN = 0, pX = 0;
  const species = []; // 蛇的品種（不含「不是蛇」），之後照機率排序
  probs.forEach((p, i) => {
    const name = labels[i];
    const venomous = SPECIES[name] ? SPECIES[name].venomous : true; // 不認得的名字當作有毒，比較安全
    if (venomous === true) pV += p;
    else if (venomous === false) pN += p;
    else { pX += p; return; }
    species.push({ name, p, venomous });
  });
  species.sort((a, b) => b.p - a.p);

  // 卡片標題只有三種：有毒、可能有毒、無毒。不確定的時候一律是「可能有毒」
  let level = "maybe";
  let noSnake = false;
  if (pV >= Math.max(CONFIG.venomSure, CONFIG.venomThreshold)) level = "venom";
  else if (pV >= CONFIG.venomThreshold) level = "maybe";
  else if (pX >= pN) noSnake = true;          // 好像沒拍到蛇：仍說「可能有毒」
  else if (pN >= CONFIG.safeSure) level = "safe";

  return { level, noSnake, pV, pN, species, demo: false };
}

async function classify(image) {
  const ok = await modelReady;
  if (!ok) {
    // 還沒有模型：顯示示範結果
    const demo = [["龜殼花", 0.62], ["百步蛇", 0.18], ["臭青公", 0.08], ["赤尾青竹絲", 0.05], ["南蛇", 0.03],
      ["雨傘節", 0.01], ["青蛇", 0.01], ["大頭蛇", 0.01], ["鎖鏈蛇", 0.005], ["眼鏡蛇", 0.005]];
    return {
      level: "venom", noSnake: false, pV: 0.86, demo: true,
      species: demo.map(([name, p]) => ({ name, p, venomous: SPECIES[name].venomous })),
    };
  }
  const result = judge(await predict(image));
  if (result.level === "maybe" && CONFIG.geminiUrl) {
    setStatus("模型不太確定，請 Gemini 幫忙看…");
    result.gemini = await askGemini(image);
    mergeGemini(result);
  }
  return result;
}

// =====================================================
// Gemini 輔助判斷
// =====================================================

// 把照片縮小成最長邊 768 像素的 JPEG，送到中繼站。失敗或太久就回傳 { error }
async function askGemini(image) {
  const maxSide = 768;
  const scale = Math.min(1, maxSide / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  const base64 = canvas.toDataURL("image/jpeg", 0.85).split(",")[1];

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), CONFIG.geminiTimeout);
  try {
    const res = await fetch(CONFIG.geminiUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: base64 }),
      signal: controller.signal,
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      console.warn("Gemini 中繼站錯誤：", data);
      return { error: data.error || "HTTP " + res.status };
    }
    console.log("Gemini 判斷：", data);
    return data;
  } catch (error) {
    console.warn("Gemini 沒有回應：", error);
    return { error: error.name === "AbortError" ? "等太久" : error.message };
  } finally {
    clearTimeout(timer);
  }
}

// 合併模型與 Gemini 的判斷（只在模型結果是「可能有毒」時才會用到）
//   Gemini 說有毒 → 「有毒」
//   Gemini 很有把握說無毒，而且模型也偏向無毒 → 「無毒」
//   其他情況 → 維持「可能有毒」
function mergeGemini(r) {
  const g = r.gemini;
  if (!g || g.error) return;
  // 模型偏向無毒：有毒加總低於門檻、無毒比有毒多，而且不是「好像沒拍到蛇」
  const modelLeansSafe = !r.noSnake && r.pV < CONFIG.venomThreshold && r.pN > r.pV;
  if (g.is_snake) r.noSnake = false; // Gemini 有看到蛇，就不顯示「好像沒拍到蛇」
  if (!g.is_snake) return;
  if (g.venom === "venomous") {
    r.level = "venom";
    r.geminiChanged = true;
    return;
  }
  if (g.venom === "non_venomous" && g.confidence >= CONFIG.geminiSafeSure && modelLeansSafe) {
    r.level = "safe";
    r.geminiChanged = true;
  }
}

// 結果卡片上的「Gemini 輔助判斷」區塊
function showGemini(g, changed) {
  resultGemini.hidden = !g;
  if (!g) return;
  if (g.error) {
    geminiSpecies.textContent = "Gemini 這次沒有回應";
    geminiTag.hidden = true;
    geminiReason.textContent = "只顯示模型的結果。（" + g.error + "）";
    return;
  }
  const TAGS = {
    venomous: ["有毒", "tag-venom"],
    non_venomous: ["無毒", "tag-safe"],
    unknown: ["不確定", "tag-warn"],
  };
  const [tagText, tagClass] = g.is_snake ? TAGS[g.venom] : ["不是蛇", "tag-warn"];
  let name = g.is_snake ? (g.species || "看不出品種") : "沒看到蛇";
  if (g.is_snake) name += "（把握 " + percent(g.confidence) + "）";
  geminiSpecies.textContent = name;
  geminiTag.hidden = false;
  geminiTag.className = "species-tag " + tagClass;
  geminiTag.textContent = tagText;
  geminiReason.textContent = g.reason + (changed ? " 標題已參考 Gemini 的判斷。" : "");
}

// =====================================================
// 顯示結果
// 規則：不確定的時候，一律提醒「可能有毒」
// =====================================================

const LEVELS = {
  venom: { title: "有毒", message: "有毒，請立即遠離！", cardClass: "is-venomous" },
  maybe: { title: "可能有毒", message: "可能有毒，請保持距離！", cardClass: "is-unsure" },
  safe: { title: "無毒", message: "無毒，但仍請不要觸碰。", cardClass: "is-safe" },
};
const TOP_COUNT = 5; // 直接列出前幾名，其餘收在「顯示全部」

function percent(v) {
  const n = Math.round(v * 100);
  return n < 1 && v > 0 ? "<1%" : n + "%";
}

// 一列品種：蛇名、有毒／無毒標籤、長條、百分比
function speciesRow({ name, p, venomous }) {
  const li = document.createElement("li");
  li.className = "species-row";
  const nameEl = document.createElement("span");
  nameEl.className = "species-name";
  nameEl.textContent = name;
  const tag = document.createElement("span");
  tag.className = "species-tag " + (venomous ? "tag-venom" : "tag-safe");
  tag.textContent = venomous ? "有毒" : "無毒";
  const bar = document.createElement("span");
  bar.className = "species-bar";
  const fill = document.createElement("i");
  fill.className = venomous ? "tag-venom" : "tag-safe";
  fill.style.width = Math.max(0, Math.min(100, p * 100)) + "%";
  bar.appendChild(fill);
  const pct = document.createElement("span");
  pct.className = "species-pct";
  pct.textContent = percent(p);
  li.append(nameEl, tag, bar, pct);
  return li;
}

function showResult(r) {
  const { level, noSnake, pV, species, demo } = r;
  const info = LEVELS[level];
  resultCard.classList.remove("is-venomous", "is-safe", "is-unsure");
  resultCard.classList.add(info.cardClass);
  resultName.textContent = info.title;
  resultMessage.textContent = info.message;
  resultHint.hidden = !noSnake;
  resultHint.textContent = noSnake ? "好像沒拍到蛇，可以把蛇放在框框中間再拍一次。" : "";
  resultConfidence.textContent = "有毒機率加總 " + percent(pV);

  // 各品種的可能性
  resultSpecies.replaceChildren(...species.slice(0, TOP_COUNT).map(speciesRow));
  const rest = species.slice(TOP_COUNT);
  resultSpeciesRest.replaceChildren(...rest.map(speciesRow));
  resultMore.hidden = rest.length === 0;
  resultMore.open = false;
  const restSum = rest.reduce((s, x) => s + x.p, 0);
  resultMoreSummary.textContent = `其他 ${rest.length} 種，共 ${percent(restSum)}（顯示全部）`;

  showGemini(r.gemini, r.geminiChanged);

  resultDemo.hidden = !demo;
  resultNote.hidden = !demo;
  resultNote.textContent = demo
    ? "這是示範結果，用來預覽介面。model 資料夾還沒有放模型，所以不管拍什麼都會顯示這張卡片。"
    : "";

  // 打開對話框
  resultOverlay.hidden = false;
  resultCard.scrollTop = 0;
  closeButton.focus({ preventScroll: true });

  // 有毒時讓手機震動（只有安卓支援，iPhone 會自動略過）
  if (level === "venom" && navigator.vibrate) {
    navigator.vibrate([200, 100, 200]);
  }
}

// =====================================================
// 小工具
// =====================================================

function setStatus(text) {
  cameraStatus.textContent = text;
  cameraStatus.hidden = text === "";
}

function showError(title, message) {
  stopCamera();
  errorTitle.textContent = title;
  errorMessage.textContent = message;
  errorPanel.hidden = false;
  setStatus("");
  captureButton.disabled = true;
}

function hideError() {
  errorPanel.hidden = true;
}

// =====================================================
// 啟動
// =====================================================

captureButton.addEventListener("click", capture);
photoInput.addEventListener("change", pickPhoto);
closeButton.addEventListener("click", closeResult);
retryButton.addEventListener("click", startCamera);

// 切到別的 app 時關閉相機省電，回來時重新開啟
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopCamera();
  } else if (errorPanel.hidden && !stream) {
    startCamera();
  }
});

startCamera();
