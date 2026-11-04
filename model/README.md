# 模型資料夾

Teachable Machine 訓練完成後：

1. 按 **Export Model** → 選 **Tensorflow.js** 分頁 → **Download**
2. 解壓縮後會有三個檔案：`model.json`、`metadata.json`、`weights.bin`
3. 把這三個檔案直接放進這個資料夾

類別名稱要和 `app.js` 裡 `SPECIES` 清單的名字完全一樣，例如「龜殼花」、「不是蛇」，網頁才能判斷有沒有毒。
