# 台灣蛇類辨識

用手機打開網頁、對著蛇拍照，就能知道是哪種蛇、有沒有毒。不用下載 app，iPhone 和 Android 都能用。

> 目前版本：**v1.0**，網頁已接上訓練好的模型（放在 `model/` 資料夾），結果卡片顯示「有毒／可能有毒／無毒」和各品種的可能性；模型不確定時可以請 Gemini 輔助判斷（要先照 [worker/設定教學.md](worker/設定教學.md) 設定）。`model/` 沒有模型時會顯示示範結果。每個版本的內容記在 [更新紀錄.md](更新紀錄.md)。

## 檔案說明

| 檔案 | 用途 |
| --- | --- |
| `index.html` | 頁面結構 |
| `style.css` | 外觀和配色（配色都集中在檔案最上面） |
| `app.js` | 開相機、拍照、辨識、顯示結果；物種清單和有毒門檻的預設值也在這裡 |
| `manifest.json` | 讓手機可以「加入主畫面」 |
| `icons/` | 網站圖示 |
| `model/` | 放訓練好的模型（`model.json`、`weights.bin`、`metadata.json`） |
| `train/` | 在自己電腦訓練模型的小工具，教學在 [train/訓練教學.md](train/訓練教學.md) |
| `worker/` | Gemini 中繼站（Cloudflare Worker），設定方法在 [worker/設定教學.md](worker/設定教學.md) |

## 訓練模型

在自己電腦上下載照片、訓練、匯出模型：照著 [train/訓練教學.md](train/訓練教學.md) 做，不用安裝 Python。

## 放上網路（GitHub Pages）

只需要設定一次：

1. 到 GitHub 上的專案頁面，點 **Settings**
2. 左側選 **Pages**
3. Source 選 **Deploy from a branch**，Branch 選 **main**、資料夾選 **/ (root)**，按 **Save**
4. 等 1～2 分鐘，頁面上方會出現網址，格式是 `https://<帳號>.github.io/snake-id/`

之後每次用 GitHub Desktop 按 **Push origin**，網站約 1 分鐘內就會自動更新。

## 測試方法

**手機（正式測試）**：用 iPhone Safari 或 Android Chrome 打開 GitHub Pages 的網址。手機只允許在 `https://` 網址使用相機，所以不能直接打開電腦裡的檔案。

**電腦（改程式時快速預覽）**：在 VS Code 安裝 **Live Server** 擴充套件，對 `index.html` 按右鍵 →「Open with Live Server」，會用筆電的視訊鏡頭測試。

## 存檔點與回到舊版本

每次更新都會建立一個 commit（存檔點），訊息開頭會標版本號，例如「v0.1 …」。

- **查看所有存檔點**：GitHub Desktop 左上角切到 **History** 分頁
- **取消某次更新**：在 History 對那個存檔點按右鍵 →「Revert changes in commit」，會新增一個存檔點把那次的改動撤回，原本的紀錄都還在
- 不確定怎麼操作時，先問再動手，避免弄丟組員的修改
