# 語音潤稿 voice_polish v1.0.0

按住一個鍵講話，放開後自動把話打到目前游標處——不是照抄辨識結果，而是先用 AI 潤飾：修同音字、依語意加標點、去掉贅字和重講的詞，保留原意和語氣。適合寫日記、寫程式註釋、打訊息、搜尋。

## 快速部署

需要 Windows、Python 3、NVIDIA GPU（whisper 用 CUDA）。在 PowerShell 依序執行：

```powershell
git clone https://github.com/cji-3/voice_polish.git
cd voice_polish
pip install faster-whisper sounddevice numpy pynput
Copy-Item keys.example.json keys.json
```

然後用記事本打開 `keys.json`，把自己的 API key 填進去（至少 groq 或 gemini 其中一家，申請方式見下方「keys.json」）：

```json
{
  "gemini": "你的key",
  "groq": "你的key",
  "openrouter": "",
  "sambanova": ""
}
```

最後啟動（repo 裡只有 `.py`，複製一份改副檔名就能無主控台雙擊啟動）：

```powershell
Copy-Item voice_polish_gui.py voice_polish_gui.pyw
pythonw voice_polish_gui.pyw
```

第一次啟動會自動下載 whisper medium 模型約 1.5GB，等狀態變「就緒」後，按住 F9 講話、放開，潤飾後的文字會打到目前游標處。`keys.json` 已被 `.gitignore` 排除，不會被 commit 上去。

## 流程

```
按住 F9 錄音 → 降噪（可關）→ 音量正規化 → whisper medium 本地辨識
→ AI 潤飾（自動切換模型鏈）→ 直接打字到前景程式游標處（不經剪貼簿）
```

- 辨識在本機 GPU 跑（faster-whisper `medium`、CUDA float16），只有潤飾送 AI。
- 打字用 Windows `SendInput` 逐字送 Unicode，不碰剪貼簿，不會污染剪貼簿內容，也不用切輸入法。
- 錄音／處理時，滑鼠游標旁有貓耳彈窗：紅色錄音中、橘色處理中並顯示原始辨識文字；切換模型、檢測到指令也會寫在彈窗裡。不搶焦點。
- 主視窗顯示「原始／潤飾」一對一對照（最近 20 對），可複製結果或複製對照。
- 沒網路或所有 AI 都失敗時，直接把辨識原文打上去，不會掉句子。

## 操作（預設 F9，可在設定改）

| 動作 | 效果 |
|---|---|
| 按住 F9 講話、放開 | 錄音 → 辨識 → 潤飾 → 打到游標處 |
| 潤飾中按一下 F9 | 取消 AI，直接用辨識原文（放開 F9 後打上） |
| 短按兩下 F9 | 刪掉上一段打上的文字（照記錄字數退格） |
| 短按三下 F9 | 重新潤飾上一句（告訴 AI 上一版一定有錯、列出所有舊版禁止重複；回舊版自動換下一家模型重試） |

短按定義：每下 ≤0.22 秒、間隔 ≤0.45 秒；按住超過就是錄音。
雙擊／三擊只在前景程式跟上次打字時相同才執行，避免退格刪錯地方。
也可以用主視窗的錄音按鈕或空白鍵切換錄音。

講話小提示：

- 停頓沒關係，錄音到放開 F9 才結束，不會因為沒聲音被切斷；重講的詞（「我把我把」）AI 會清掉只留一個。
- 標點由 AI 依語意判斷，不用自己喊；辨識原文的標點和停頓會當語氣線索給 AI 參考（問號、驚嘆號、省略號），但不照抄。
- 只講中英文即可：辨識猜成韓文、日文會強制用中文重辨；亂碼 AI 會照讀音還原成中文。
- 短錄音（<2 秒）強制中文辨識，避免單詞變英文亂碼；長一點自動偵測中英文。
- 藍牙耳機麥克風會切到通話模式、音樂會斷；聽音樂時建議麥克風選筆電內建的，吵的地方再換耳機麥克風。

## 語音指令

只講指令詞本身才觸發（原文或 AI 潤完只剩指令詞都算）；指令不記對照和上下文，上一段保留給雙擊刪／三擊重潤。

### 翻譯

以「翻譯」開頭，只輸出譯文：

- 「翻譯蘋果」→ `Apple`；「翻譯 apple」→ `蘋果`（沒指定語言自動判斷方向：中文→英文、英文→繁體中文）
- 「翻譯成日文蘋果」→ `りんご`（指定語言優先）
- 完整句子加目標語言標點（`This apple is very delicious.`／`這個蘋果很好吃。`），單詞不加
- 譯文語言不對（例如該英文卻回中文）程式會自動換一家模型重試
- 句中提到翻譯（「這個翻譯有問題」）不是指令，照常潤飾

### 編輯指令（只講該詞）

| 講 | 動作 |
|---|---|
| 換行 | 送 Enter 換行（聊天框裡等於送出） |
| 送出 | 模擬真的 Enter 鍵（搜尋框、聊天框送出） |
| 句號／逗號／問號／驚嘆號／頓號／冒號／分號 | 打對應全形標點 `。 ， ？ ！ 、 ： ；` |
| 標點符號句號（「標點符號＋標點名」） | 同上，講長一點比較好辨識 |
| 空格 | 打一個空格 |
| 全選／複製／貼上 | Ctrl+A／Ctrl+C／Ctrl+V |
| 刪除 | 退格刪一個字 |

### 句中指令與符號（AI 依語意判斷）

句子中間講到「句號」「逗號」「換行」「送出」或符號名，AI 自己判斷是詞本身還是真的要打：

- 真的要打就在該位置輸出標點／換行／符號，不把詞打出來；討論符號本身（「波浪號是什麼」）保留文字。
- 符號包括波浪號～、括號（）、引號「」、斜線／、星號＊、井號＃、百分比％、破折號——、省略號……、底線＿、小老鼠＠、全形方塊■、空心方塊□、圓●○、三角形▲△、星星★☆、愛心♥、箭頭→、勾勾✓、圓周率π、無限∞ 等，沒列到的也照名稱輸出符號本身。
- 符號一律直接輸出 Unicode 字元，禁止 LaTeX 寫法（不會出現 `$\pi$`）。
- 句尾講「送出」真的要送出時，打完字按 Enter，前面不加句號（搜尋不用句號）。

## 設定

主視窗「潤飾設定」區，改了即時生效並存進 `voice_polish_settings.json`：

| 設定 | 選項 | 預設 |
|---|---|---|
| 錄音按鍵 | F9／右 Alt／右 Ctrl／F10 | F9 |
| 標點風格 | 全形標點／只用空格分隔／不要標點 | 全形標點 |
| 句尾標點 | AI 猜句號逗號／一律句號／不要句尾標點 | AI 猜 |
| 潤飾程度 | 只修錯字／正常潤飾／口語保留多一點 | 正常潤飾 |
| 上下文句數 | 0–10（前幾句給 AI 參考，0 不給） | 5 |
| 空閒卸載（分鐘） | 0（不卸載）／5／10／15／30 | 0 |
| 主題 | 深色／淺色 | 深色 |
| 開機自啟動 | 勾選後開機自動啟動並縮到系統匣 | 關 |
| 自動輸入到游標處 | 關閉就只顯示、不打字 | 開 |
| 音訊直送 AI | 錄音直接送 Gemini 聽（跳過 whisper） | 關 |
| 降噪 | 譜減法降噪，失敗自動用原音 | 開 |

其他：

- 麥克風下拉選單（只列 WASAPI 真實輸入裝置，假的喇叭／混音裝置已排除），選擇會記住；選的裝置打不開會自動退回系統預設，拔掉暫用預設、插回自動恢復。
- 「播放上一段錄音」可聽剛剛送去辨識的那段（降噪／正規化後的版本）。
- 右上角 X 直接關閉；「縮到系統匣」才縮到右下角系統匣（不佔工作列），縮著時 F9 照常可用，左鍵點圖示還原、右鍵選單開啟／結束。
- 空閒卸載：whisper 模型常駐吃 RAM／VRAM，設定分鐘數後空閒自動卸載，下次錄音結束自動重載（音訊不會遺失，只是多等幾秒）。

## AI 模型自動切換鏈

潤飾依序嘗試，哪家額度滿（429）、逾時、回空白或回傳異常就自動換下一家，彈窗會顯示切換到哪個模型（不發嗶聲）：

1. Groq Qwen3.8-27B
2. Gemini 3.5 Flash-Lite
3. Groq gpt-oss-120b
4. Gemini 3.6 Flash
5. OpenRouter 免費（有 key 才加入）
6. SambaNova gpt-oss-120b（有 key 才加入）

本地模型不在切換鏈裡。Groq 免費額度小，常用會看到切換到 Gemini，屬正常；想減少切換可申請 OpenRouter／SambaNova 的 key 填進 `keys.json` 增加輪替額度。

音訊直送 AI（預設關）：錄音打包 wav 直接送 Gemini 3.5 Flash-Lite 聽並潤飾，聽得到語氣；但只用 Gemini、額度燒比較快，失敗自動退回 whisper＋切換鏈。

## keys.json

API key 放在程式同資料夾的 `keys.json`。repo 附了範本 `keys.example.json`（空值），複製成 `keys.json` 再填自己的 key；主視窗也有「開啟 keys.json」按鈕，沒有檔案會先建範本。key 到各家官網免費申請：Groq（console.groq.com）、Gemini（aistudio.google.com）、OpenRouter、SambaNova。

```json
{
  "gemini": "你的key",
  "groq": "你的key",
  "openrouter": "",
  "sambanova": ""
}
```

- 空字串或沒填的廠商會被跳過；至少要有 groq 或 gemini 其中一家。
- 舊的 `gemini_key.txt`、`groq_key.txt`、`openrouter_key.txt`、`sambanova_key.txt` 仍可當備援（`keys.json` 沒填該家時才讀）。
- key 不要貼到聊天或公開的地方。

## 安裝需求

- Windows（用了 SendInput、系統匣、登錄檔自啟動等 Windows API）
- Python 3（tkinter 內建）
- NVIDIA GPU（whisper 用 CUDA float16；第一次啟動自動下載 medium 模型約 1.5GB，之後用快取）
- 套件：

```powershell
pip install faster-whisper sounddevice numpy pynput
```

`pynput` 是全域按鍵監聽（F9 按住錄音）；沒有它會退回 `keyboard` 套件，再沒有就只能用視窗按鈕錄音。CUDA 相關 DLL 由 pip 安裝的 nvidia 套件提供，程式會自動註冊路徑。

## 啟動

雙擊同資料夾的 **`voice_polish_gui.pyw`**（無黑底主控台視窗）。`voice_polish_gui.py` 是同一份程式，需要看錯誤訊息時可用它啟動。

- 啟動後背景預載 whisper，等狀態變「就緒」再講；第一次下載模型期間狀態會提示。
- 改過程式要重開 GUI 才生效；若舊視窗還在（可能縮在系統匣），先結束舊的再開新的。
- 開機自啟動勾選後，登錄檔 `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` 的 `voice_polish` 值會以 `pythonw.exe voice_polish_gui.pyw --tray` 啟動，開機直接縮在系統匣。

## 檔案一覽

| 檔案 | 用途 |
|---|---|
| `voice_polish_gui.pyw` | 主程式（雙擊啟動，無主控台） |
| `voice_polish_gui.py` | 同一份主程式（除錯用） |
| `voice_polish.ico` | 貓耳麥克風圖示（視窗／工作列／系統匣共用） |
| `keys.example.json` | API key 範本（複製成 `keys.json` 再填） |
| `keys.json` | API key（自己填，不要外流；已被 .gitignore 排除） |
| `voice_polish_settings.json` | 設定與麥克風選擇（程式自動寫） |
| `voice_polish_gui_old.py` | 舊版 Neovim 語音寫程式版備份，不再使用 |
| `README.md` | 本文件 |
