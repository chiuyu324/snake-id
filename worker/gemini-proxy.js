// =====================================================
// 台灣蛇類辨識 — Gemini 中繼站（Cloudflare Worker）
//
// 網頁不能直接放 Gemini 金鑰（任何人都看得到），所以網頁把照片送到這裡，
// 由這裡帶著金鑰去問 Gemini，再把答案傳回網頁。
//
// 部署方法見 worker/設定教學.md。
// 金鑰放在 Cloudflare 後台的 Secret「GEMINI_API_KEY」，不要寫在這個檔案裡。
// =====================================================

// ----- 設定 -----
// 使用的 Gemini 模型。預設用比較快、免費額度比較多的 Flash-Lite；
// 如果哪天 Google 改名或不能用，可以到 Cloudflare 後台的變數「GEMINI_MODEL」改成別的名字。
const DEFAULT_MODEL = "gemini-3.5-flash-lite";

// 上面的模型太忙（503）、額度用完（429）或不能用（404）時，依序改問這些備用模型
const BACKUP_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash"];

// 每個模型最多等幾毫秒；全部加起來最多等 TOTAL_BUDGET（網頁那邊等 15 秒）
const PER_TRY_TIMEOUT = 6000;
const TOTAL_BUDGET = 13000;

// 只接受這些網址的網頁呼叫（GitHub Pages、Live Server）
const ALLOWED_ORIGINS = [
  "https://chiuyu324.github.io",
  "http://127.0.0.1:5500",
  "http://localhost:5500",
];

// 照片最大約 1.5 MB（網頁會先縮小到 768 像素，通常只有 100 KB 左右）
const MAX_IMAGE_CHARS = 2_000_000;

// 問 Gemini 的話
const PROMPT = `你是台灣蛇類專家。請看這張照片，判斷照片裡有沒有蛇，以及這條蛇有沒有毒。

台灣常見的有毒蛇：龜殼花、赤尾青竹絲、百步蛇、鎖鏈蛇、雨傘節、眼鏡蛇（中華眼鏡蛇）、環紋赤蛇、羽鳥氏帶紋赤蛇等。
台灣常見的無毒蛇：大頭蛇、青蛇、白梅花蛇、南蛇、臭青公、紅斑蛇、草花蛇等。

規則：
- 這個答案會被用來提醒人有沒有危險。把有毒蛇說成無毒非常危險，所以只有很確定時才回答 non_venomous。
- 看不清楚、只看到一部分、或無法確定品種時，venom 回答 unknown。
- confidence 是你對「有毒／無毒」判斷的把握，0 到 1。
- species 用台灣常用的中文名稱；不知道就填空字串。
- reason 用一句繁體中文說明你看到的特徵。`;

// 規定 Gemini 回答的格式
const RESPONSE_SCHEMA = {
  type: "OBJECT",
  properties: {
    is_snake: { type: "BOOLEAN", description: "照片裡有沒有蛇" },
    venom: { type: "STRING", enum: ["venomous", "non_venomous", "unknown"] },
    species: { type: "STRING", description: "台灣中文名稱，不知道就空字串" },
    scientific_name: { type: "STRING" },
    confidence: { type: "NUMBER", description: "對有毒／無毒判斷的把握，0 到 1" },
    reason: { type: "STRING", description: "一句繁體中文理由" },
  },
  required: ["is_snake", "venom", "species", "confidence", "reason"],
};

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const allowed = ALLOWED_ORIGINS.includes(origin);
    const cors = {
      "Access-Control-Allow-Origin": allowed ? origin : ALLOWED_ORIGINS[0],
      "Access-Control-Allow-Methods": "POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Vary": "Origin",
    };
    const reply = (data, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { ...cors, "Content-Type": "application/json; charset=utf-8" },
      });

    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
    if (request.method === "GET") return reply({ ok: true, message: "蛇類辨識 Gemini 中繼站運作中" });
    if (request.method !== "POST") return reply({ error: "只接受 POST" }, 405);
    if (!allowed) return reply({ error: "這個網址不能使用中繼站：" + origin }, 403);
    if (!env.GEMINI_API_KEY) return reply({ error: "還沒設定 GEMINI_API_KEY" }, 500);

    let body;
    try {
      body = await request.json();
    } catch {
      return reply({ error: "格式錯誤" }, 400);
    }
    const image = typeof body.image === "string" ? body.image : "";
    if (!image || image.length > MAX_IMAGE_CHARS) return reply({ error: "照片太大或是空的" }, 400);

    const models = [...new Set([env.GEMINI_MODEL || DEFAULT_MODEL, DEFAULT_MODEL, ...BACKUP_MODELS])];
    const startTime = Date.now();
    const tried = [];
    let res = null;
    let model = "";
    for (const m of models) {
      const left = TOTAL_BUDGET - (Date.now() - startTime);
      if (left < 1500) break; // 時間不夠了
      model = m;
      try {
        res = await askGemini(m, image, env.GEMINI_API_KEY, Math.min(PER_TRY_TIMEOUT, left));
      } catch (error) {
        tried.push(m + "：" + (error.name === "TimeoutError" ? "太慢" : error.message));
        res = null;
        continue;
      }
      if (res.ok) break;
      tried.push(m + "：" + res.status);
      // 503 太忙、429 額度用完、404 模型不能用、500 Google 內部錯誤 → 換下一個模型；其他錯誤（例如金鑰錯）直接回報
      if (![404, 429, 500, 503].includes(res.status)) break;
      res = null;
    }

    if (!res) return reply({ error: "Gemini 現在太忙，請稍後再試", detail: tried.join("；") }, 502);
    if (!res.ok) {
      // 400/403 = 金鑰或模型名稱有問題
      const detail = await res.text();
      return reply({ error: "Gemini 回應錯誤 " + res.status, detail: detail.slice(0, 500) }, 502);
    }

    try {
      const data = await res.json();
      const text = data.candidates[0].content.parts.map((p) => p.text || "").join("");
      const answer = JSON.parse(text);
      return reply({
        is_snake: answer.is_snake === true,
        venom: ["venomous", "non_venomous", "unknown"].includes(answer.venom) ? answer.venom : "unknown",
        species: String(answer.species || ""),
        scientific_name: String(answer.scientific_name || ""),
        confidence: Math.max(0, Math.min(1, Number(answer.confidence) || 0)),
        reason: String(answer.reason || ""),
        model,
      });
    } catch {
      return reply({ error: "看不懂 Gemini 的回答" }, 502);
    }
  },
};

// 問一次 Gemini；超過 timeout 毫秒會丟出 TimeoutError
function askGemini(model, image, key, timeout) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
  return fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": key },
    signal: AbortSignal.timeout(timeout),
    body: JSON.stringify({
      contents: [{
        parts: [
          { inline_data: { mime_type: "image/jpeg", data: image } },
          { text: PROMPT },
        ],
      }],
      generationConfig: {
        temperature: 0,
        responseMimeType: "application/json",
        responseSchema: RESPONSE_SCHEMA,
      },
    }),
  });
}
