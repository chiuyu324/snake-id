// =====================================================
// 台灣蛇類辨識 — 主程式
// v0.2：開啟相機、拍照，結果從畫面中間彈出（目前是「示範」資料）。
// 之後接上模型時，只需要改 classify() 這個函式。
// =====================================================

// ----- 設定 -----
const CONFIG = {
  // 之後 Teachable Machine 匯出的模型放在這個資料夾
  modelUrl: "./model/",
  // 信心度低於這個值，就當作「不確定」
  confidenceThreshold: 0.8,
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

const resultOverlay = document.getElementById("result-overlay");
const resultCard = document.getElementById("result");
const resultBadge = document.getElementById("result-badge");
const resultDemo = document.getElementById("result-demo");
const resultName = document.getElementById("result-name");
const resultMessage = document.getElementById("result-message");
const resultConfidence = document.getElementById("result-confidence");
const resultNote = document.getElementById("result-note");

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
  showResult(result);
  setStatus("");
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
// 辨識（目前是示範版）
// 接上 Teachable Machine 模型後，這裡會改成真的辨識，
// 回傳格式維持不變：{ name, confidence, demo }
// =====================================================

async function classify(image) {
  return { name: "龜殼花", confidence: 0.92, demo: true };
}

// =====================================================
// 顯示結果
// 規則：不確定的時候，一律提醒「可能有毒」
// =====================================================

function showResult({ name, confidence, demo }) {
  const info = SPECIES[name];
  resultCard.classList.remove("is-venomous", "is-safe", "is-unsure");
  resultConfidence.textContent = "";

  if (name === "不是蛇") {
    resultCard.classList.add("is-unsure");
    resultBadge.textContent = "沒有偵測到蛇";
    resultName.textContent = "請再拍一次";
    resultMessage.textContent = "把蛇放在框框中間，光線充足時效果最好。";
  } else if (!info || confidence < CONFIG.confidenceThreshold) {
    resultCard.classList.add("is-unsure");
    resultBadge.textContent = "無法確定";
    resultName.textContent = info ? "可能是" + name : "無法辨識";
    resultMessage.textContent = "可能有毒，請保持距離！";
  } else if (info.venomous) {
    resultCard.classList.add("is-venomous");
    resultBadge.textContent = "有毒";
    resultName.textContent = name;
    resultMessage.textContent = "有毒，請立即遠離！";
  } else {
    resultCard.classList.add("is-safe");
    resultBadge.textContent = "無毒";
    resultName.textContent = name;
    resultMessage.textContent = "無毒，但仍請不要觸碰。";
  }

  if (name !== "不是蛇") {
    resultConfidence.textContent = "信心度 " + Math.round(confidence * 100) + "%";
  }

  resultDemo.hidden = !demo;
  resultNote.hidden = !demo;
  resultNote.textContent = demo
    ? "這是示範結果，用來預覽介面。辨識模型還沒接上，所以不管拍什麼都會顯示這張卡片。"
    : "";

  // 打開對話框
  resultOverlay.hidden = false;
  closeButton.focus({ preventScroll: true });

  // 有毒時讓手機震動（只有安卓支援，iPhone 會自動略過）
  if (resultCard.classList.contains("is-venomous") && navigator.vibrate) {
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
