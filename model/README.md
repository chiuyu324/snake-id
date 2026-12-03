# 模型資料夾

這裡放訓練好的模型，三個檔案：`model.json`、`metadata.json`、`weights.bin`。

**用訓練小工具（推薦）**：照著 [train/訓練教學.md](../train/訓練教學.md) 訓練，按「匯出模型」後，把工作資料夾 `模型輸出\<時間>` 裡的三個檔案複製到這裡。

**用 Teachable Machine**：按 **Export Model** → 選 **Tensorflow.js** 分頁 → **Download**，解壓縮後把三個檔案放進來。

類別名稱要和 `app.js` 裡 `SPECIES` 清單的名字完全一樣，例如「龜殼花」、「不是蛇」，網頁才能判斷有沒有毒。
