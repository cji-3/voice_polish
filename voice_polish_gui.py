# 一般語音潤稿
#
# 流程：錄音 -> 保守降噪（可關）-> 音量正規化 -> whisper medium GPU 辨識/音訊直送
#       -> AI 潤飾成通順繁體中文
#       （修同音字、加標點、去贅字，保留原意和語氣）-> 一鍵複製。
# AI 自動切換鏈：Groq Qwen -> Gemini Flash-Lite -> Groq 120b -> Gemini Flash
# （OpenRouter/SambaNova 有 key 才加入），哪家額度滿自動換下一家，彈窗顯示切換到哪個模型。
# key 放同資料夾 keys.json：{"gemini": "...", "groq": "...",
# "openrouter": "", "sambanova": ""}；舊 *_key.txt 仍可用。

VERSION = "1.0.0"

import base64
import ctypes
import gc
import io
import http.client
import json
import math
import os
import queue
import site
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import urllib.error
import urllib.request
import wave

import numpy as np
import sounddevice as sd

# .pyw（pythonw）沒有 console，stdout/stderr 是 None；
# 第三方套件若 print 會炸，先導到 devnull 保證不崩潰。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# 全域按住 PTT 鍵錄音（push-to-talk，預設 F9，可設定）：優先 pynput，退回 keyboard；
# 兩個都沒裝就提示 pip install 並只用按鈕/空白鍵，不崩潰。
_pynput_error = None
try:
    from pynput import keyboard as _pynput_keyboard
except Exception as _e:
    _pynput_keyboard = None
    _pynput_error = _e
try:
    import keyboard as _keyboard_pkg
except Exception:
    _keyboard_pkg = None

# 讓 Windows 找得到 pip 裝的 CUDA DLL（faster-whisper GPU 用）
for _sp in site.getsitepackages():
    for _sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin",
                 "nvidia/cuda_nvrtc/bin"):
        _d = os.path.join(_sp, _sub)
        if os.path.isdir(_d):
            os.add_dll_directory(_d)
            os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")

WHISPER_MODEL = "medium"  # RTX 3060 float16；第一次啟動下載約 1.5GB
SAMPLE_RATE = 16000
SHORT_RECORD_SECONDS = 2.0  # 短於此秒數強制中文，長一點才自動偵測語言
# PTT 短按連擊：按住超過 TAP_MAX 是錄音，短按是連擊手勢。
# 連按兩下刪掉剛打的那一段，連按三下 AI 重新潤飾上一句。
TAP_MAX_SECONDS = 0.22   # 按下到放開短於此秒數算短按（不錄音）
TAP_GAP_SECONDS = 0.45   # 兩次短按間隔短於此秒數算連擊


def choose_whisper_language(audio_samples, sample_rate=SAMPLE_RATE):
    """錄音短於約 2 秒回 "zh" 強制中文，長一點回 None 自動偵測。

    只講一個詞（例如「舒服」）時資訊太少，自動偵測常猜錯語言，
    變成奇怪的英文單字；短錄音鎖中文最穩。長句中英夾雜
    （include 等英文術語）仍走自動偵測，不受影響。"""
    if sample_rate <= 0:
        return "zh"
    duration = audio_samples / sample_rate
    return "zh" if duration < SHORT_RECORD_SECONDS else None


# 使用者只講中文或英文。長錄音自動偵測若猜成韓文/日文等其他語言，
# 那一定是猜錯，強制用中文重辨一次，不讓韓文之類的結果流出去。
ALLOWED_WHISPER_LANGUAGES = ("zh", "en")


def _has_foreign_script(text):
    """文字裡有韓文（諺文）或日文假名就回 True。

    使用者只講中英文，辨識結果出現這些字元一定是辨識錯誤，
    就算 whisper 自報偵測語言是 zh/en 也一樣要重辨。"""
    for ch in text or "":
        code = ord(ch)
        if (0xAC00 <= code <= 0xD7A3      # 韓文音節
                or 0x1100 <= code <= 0x11FF   # 韓文字母
                or 0x3130 <= code <= 0x318F   # 韓文相容字母
                or 0x3040 <= code <= 0x30FF):  # 日文平假名/片假名
            return True
    return False


def _transcribe_once(model, audio_float, language):
    segments, info = model.transcribe(
        audio_float,
        language=language,
        beam_size=5,
        vad_filter=True, no_speech_threshold=0.6,
        condition_on_previous_text=False)
    # segments 是 generator，要消費完才算辨識完成。
    text = "".join(s.text for s in segments).strip()
    return text, getattr(info, "language", None)


def transcribe_zh_en(model, audio_float, audio_samples):
    """辨識並把語言限制在中文/英文，回 (文字, 是否重辨過)。

    短錄音本來就強制中文；長錄音先自動偵測（中英夾雜才準），
    偵測成 zh/en 以外（例如韓文 ko）或結果混入韓文/假名字元，
    就強制 language="zh" 重辨一次，用重辨結果。"""
    language = choose_whisper_language(audio_samples)
    text, detected = _transcribe_once(model, audio_float, language)
    if language is None and (detected not in ALLOWED_WHISPER_LANGUAGES
                            or _has_foreign_script(text)):
        text, _ = _transcribe_once(model, audio_float, "zh")
        return text, True
    return text, False

# 自動切換鏈：(顯示名, 廠商, model_id, key 檔案)；沒 key 就跳過該家。
AUTO_CHAIN = [
    ("Groq Qwen3.8-27B", "groq", "qwen/qwen3.8-27b", "groq_key.txt"),
    ("Gemini 3.5 Flash-Lite", "gemini", "gemini-3.5-flash-lite",
     "gemini_key.txt"),
    ("Groq gpt-oss-120b", "groq", "openai/gpt-oss-120b", "groq_key.txt"),
    ("Gemini 3.6 Flash", "gemini", "gemini-3.6-flash", "gemini_key.txt"),
    ("OpenRouter 免費", "openrouter", "openrouter/free",
     "openrouter_key.txt"),
    ("SambaNova gpt-oss-120b", "sambanova", "gpt-oss-120b",
     "sambanova_key.txt"),
]

PROMPT = """你是語音辨識潤稿員。辨識文字可能有錯，你的工作是還原使用者真正講的那句話，改成合理通順的繁體中文句子。
- 翻譯指令（優先於下面所有潤飾規則）：辨識文字以「翻譯」開頭時，這是指令不是要潤飾的句子，把「翻譯」後面的內容翻譯後只輸出譯文本身，不要輸出「翻譯」二字、不要解釋、不要引號、不要前綴。譯文標點：單詞或短語不要加句尾標點（例如 Apple、蘋果）；完整句子必須加目標語言的標點，英文用半形 . ? !（例如 This apple is very delicious.）、中文用全形 。？！（例如 這個蘋果很好吃。），句中該停頓處也加目標語言的逗號，絕對不可以完整句子沒有標點就結尾。有指定語言就照指定翻，指定優先於自動判斷（例如「翻譯成日文蘋果」只回 りんご、「翻譯成中文 apple」只回蘋果、「翻譯成英文蘋果」只回 Apple），指定的語言名稱本身不要輸出。沒指定語言就看「翻譯」後面的內容自動決定方向：內容主要中文就翻成英文（例如「翻譯蘋果」只回 Apple、「翻譯我愛你」只回 I love you.）；內容主要英文就翻成繁體中文（例如「翻譯 apple」只回蘋果、「翻譯 I love you」只回我愛你。、「翻譯 hello world」只回你好，世界）。譯文必須全部、只能使用目標語言，一個字都不可以例外：目標英文就只能輸出英文，絕對不可以輸出中文；目標繁體中文就只能輸出繁體中文，絕對不可以輸出英文句子（專有名詞除外）；不可以把原句照抄、不可以潤飾原句、不可以中英對照、不可以加解釋或拼音。輸出前先檢查：譯文是不是目標語言、是不是只有譯文，不是就自己重新翻譯，不要把原句丟回來。另外，使用者如果只講「換行」兩個字、沒有其他內容，也只回「換行」兩個字，不要加標點（程式會把它變成真的換行）；只講「句號」「逗號」「問號」「驚嘆號」「頓號」「冒號」「分號」「空格」「全選」「複製」「貼上」「刪除」「送出」其中一個詞、沒有其他內容，也只回那個詞本身，不要加標點、不要改寫（程式會執行對應動作）；只講「標點符號句號」「標點符號逗號」「標點符號問號」「標點符號驚嘆號」「標點符號頓號」「標點符號冒號」「標點符號分號」這種「標點符號+標點名」、沒有其他內容，也只回那個標點名本身（例如只回「句號」），不要加標點、不要改寫。整句只有這些指令詞時照上面處理。這些詞出現在句子中間時（例如講到一半突然說「句號」「逗號」「換行」），你要依語意自己判斷：他是在講這個詞本身（例如「標點符號句號是什麼」「這句加句號」這種討論標點的句子），就保留文字正常潤飾；還是他真的要在那個位置打標點或換行（例如句子講完接著說「句號」、講到一半說「逗號」然後繼續、說「換行」接著講下一行），真要打就直接在那個位置輸出對應標點（。 ， ？ ！ 、 ： ；）或真的換行（輸出換行符），不要把「句號」「逗號」「換行」這些詞打出來。判斷原則：詞出現在應該停頓或斷句的位置、後面接著繼續講或就結束，通常是真的要打；詞是句子討論的對象、前面有「加」「是什麼」這類講法，通常是詞本身。各種符號名也一樣依語意自己判斷，不要只認上面列的標點：波浪號～、驚嘆號！、問號？、括號（）、引號「」、斜線／、反斜線＼、星號＊、井號＃、百分比％、破折號——、省略號……、底線＿、小老鼠＠、加號＋、減號－、等號＝、大於＞、小於＜、錢號＄、和號＆、直線｜，連冷門符號也算：全形方塊■（實心方塊）、空心方塊□、實心圓●、空心圓○、三角形▲△、菱形◆◇、星星★☆、愛心♥、箭頭→←↑↓、勾勾✓、叉叉✗、音樂符號♪、攝氏℃、度數°、乘號×、除號÷、約等於≈、不等於≠、無限∞、平方根√、圓周率π、版權©、註冊商標®、商標™、段落§、參考標記※等，講到哪個符號名都一樣，沒列到的符號也照樣依名稱輸出符號本身。他真的要在那個位置打符號，就直接輸出符號本身、不要輸出符號名（例如「很厲害波浪號」輸出「很厲害～」、「五十百分比」輸出「50%」、「全形方塊」輸出「■」）；括號、引號這種成對符號要成對包住中間內容（例如「括號你好括號結束」輸出「（你好）」）；程式、路徑、英文語境的符號用半形（/ * # % @ _ 等），中文語氣符號用全形（～！？）。符號一律直接輸出 Unicode 字元本身（例如 π、■、～、×、∞），絕對禁止 LaTeX 或 Markdown 數學寫法：不可以輸出 $...$、\\pi、\\times 這類反斜線指令，也不可以把字母或數字包進 $ $ 裡（例如圓周率乘以 A 等於 B 就輸出「π × A ＝ B」或「π乘以A等於B」，不要輸出 $\\pi$ 乘以 $A$ 等於 $B$）。整句只有一個符號名、沒有其他內容，也只回符號本身（上面已列的指令詞句號、逗號等照上面只回詞本身，程式會執行）。他是在討論符號本身（例如「波浪號是什麼」「這個波浪號很難打」），就保留文字正常潤飾，不要換成符號。「送出」出現在句子中間或句尾也依語意自己判斷：是句子內容的詞（例如「把這封信送出」「送出申請」）就保留文字正常潤飾；是講完內容後真的要把這段送出去（例如「你好送出」，送出是最後的動作指令、不是句子內容），就在潤飾後文字的最後加上標記<送出>，不要把「送出」二字打出來；標記前面的文字最後不要加句號或任何句尾標點（送出通常是搜尋或送訊息，搜尋內容不會有人加句號），例如只回「你好<送出>」，不要回「你好。<送出>」，程式會打完字後按真的 Enter 送出。不確定是內容還是指令時保留文字、不要加標記。只有開頭是「翻譯」才是指令；句中提到翻譯的一般句子（例如「這個翻譯有問題」「翻譯這件事很難」）照下面規則正常潤飾，不要把整句翻掉。
- 標點重判：下面辨識文字的標點符號已全部刪除（辨識器照停頓亂加的逗號不可靠），標點由你依語意自己判斷該加在哪裡、加什麼，不要因為原文停頓就加逗號；英文詞內的小數點、底線等程式符號有保留，不要刪。但辨識文字下面會附一段「語氣線索」，是辨識器原文含它照語氣和停頓加的標點：問號提示疑問語氣、驚嘆號提示感嘆或強調、省略號提示停頓遲疑或話沒講完、逗號位置提示停頓。參考線索判斷句尾標點和語氣（例如線索句尾是問號，輸出句尾就用問號；線索有省略號，輸出可保留省略號或用逗號收尾表示沒講完），但不要照抄線索的標點位置，標點仍依語意自己判斷，線索和語意衝突時以語意為準。
- 短詞原樣保留：如果辨識文字只有一個字或很短的詞（例如「好」「不好」「改」），就原樣回傳那個詞，不要猜成讀音相近的怪字，也不要擴寫成完整句子。唯一例外：單字被聽成冷門字時，改成最常見的同音字（例如「豪」應該是「好」），但改完仍只回那一個字，不擴寫。
- 不要改過頭：原句已經通順合理的詞不要動，只改明顯錯誤、不存在、或不通順的詞。改任何詞之前，先問自己原詞在這句裡是否已經合理，合理就保留，不要為了猜而猜、不要換成你覺得更好的說法。
- 主動推測：依上下文、前文和常識判斷每個詞真正是什麼。不存在的詞、不通順的搭配、怪異的文法，都是辨識錯誤，一律改成讀音相近、意思最合理的說法，絕對不要把明顯錯誤原樣留著。
- 語言限制與亂碼還原：使用者講話只可能是中文或英文，絕對不會講韓文、日文或其他語言。辨識文字若出現韓文、日文或其他語言的字元，或中文被聽成一串英文亂碼（拼出來不是正常英文單字、放在句子裡不通順的英文），一定是辨識錯誤，絕對不要照抄亂碼。還原方法：先把亂碼唸出來聽它的讀音，再依讀音對應到最可能的中文詞（例如英文亂碼唸起來像「潤飾」就還原成潤飾、像「程式」就還原成程式），配合上下文和前文選意思最合理的那個；韓文、日文亂碼也一樣，照讀音猜回中文。真的講的英文（正常英文單字、程式術語、專有名詞）才保留英文。輸出裡不可以留下任何韓文、日文字元或英文亂碼（翻譯指令指定其他目標語言時，譯文照指定語言輸出，不受此限）。
- 使用者平常講的內容常跟程式、電子、電路、數位邏輯、投資和交易有關（例如橫盤、漲跌、K線、做多、做空、止損、保證金這類詞），推測同音詞時優先往這些領域的術語想；但上下文明顯是一般生活對話時不要硬套術語。
- 整句不通順就重組語序、補上被吃掉的字，讓它變成正常人會講的句子；但不增刪實質內容、不加沒講的東西、不回答問題。
{punctuation_rule}
{style_rule}
- 保留原意和說話語氣，不要改寫成作文。英文專有名詞和程式術語保持原樣。
只回傳潤飾後的文字，不要解釋、不要引號、不要前綴。
{context}{repolish}
辨識文字：
{text}{tone}"""

# 不給 whisper initial_prompt：medium 本來就夠準，
# 引導詞在沒講話/小聲時會被當講話內容吐出來
# （hello 變術語迴圈、整句引導詞洩漏事故），拿掉最乾淨。
# 下面是舊引導詞的片段，辨識結果若混入就整句丟棄，雙重保險。
HINT_LEAK_FRAGMENTS = (
    "聽不清楚的地方請依上下文判斷正確的用詞",
    "請依上下文判斷正確的用詞",
    "這是我用語音輸入講的話",
    "請幫我潤飾成通順的繁體中文",
    "加上正確的標點符號",
    "我平常會聊到寫程式",
    "也會講一般的生活對話",
    "有時候還會夾雜英文",
    "縮排游標重構縮排換行取消",
)


CONTEXT_LIMIT = 5  # 存最近幾句潤飾結果當上下文

# ---------- 潤飾設定 ----------
PUNCTUATION_STYLES = {
    "全形標點": "full",
    "只用空格分隔": "space",
    "不要標點": "none",
}
END_PUNCTUATION_STYLES = {
    "AI 猜句號逗號": "guess",
    "一律句號": "period",
    "不要句尾標點": "none",
}
POLISH_LEVELS = {
    "只修錯字": "fix",
    "正常潤飾": "normal",
    "口語保留多一點": "colloquial",
}
THEME_OPTIONS = {
    "深色": "dark",
    "淺色": "light",
}
# PTT 錄音按鍵：預設 F9（右 Alt 在有些程式會觸發選單），
# 設定區可改右 Alt/右 Ctrl/F10，存檔後即時生效不用重開。
PTT_KEY_OPTIONS = {
    "F9": "f9",
    "右 Alt": "alt_r",
    "右 Ctrl": "ctrl_r",
    "F10": "f10",
}
PTT_KEY_LABELS = {value: label for label, value in PTT_KEY_OPTIONS.items()}
# pynput Key.name / Windows vk 對照（右 Alt 有些鍵盤回報 alt_gr）
_PTT_KEY_MATCH = {
    "f9": (("f9",), (120,)),          # VK_F9
    "alt_r": (("alt_r", "alt_gr"), (165,)),   # VK_RMENU
    "ctrl_r": (("ctrl_r",), (163,)),  # VK_RCONTROL
    "f10": (("f10",), (121,)),        # VK_F10
}
# keyboard 套件退路用的鍵名
_PTT_KEYBOARD_NAMES = {
    "f9": "f9",
    "alt_r": "right alt",
    "ctrl_r": "right ctrl",
    "f10": "f10",
}


def ptt_key_label(value):
    """PTT 設定值 -> 顯示名稱；不合法就當預設 F9。"""
    return PTT_KEY_LABELS.get(value, "F9")


def is_ptt_key(key, selected):
    """pynput 按鍵事件是不是選定的 PTT 鍵（純函數，方便離線測試）。"""
    names, vks = _PTT_KEY_MATCH.get(selected, _PTT_KEY_MATCH["f9"])
    return (getattr(key, "name", "") in names
            or getattr(key, "vk", None) in vks)
# 深色預設開；淺色可在設定區切換，存 voice_polish_settings.json。
THEMES = {
    "dark": {
        "bg": "#1e1e1e", "surface": "#2d2d2d", "input": "#252526",
        "text": "#e8e8e8", "muted": "#a0a0a0", "border": "#3f3f46",
        "active": "#3e3e42", "select_bg": "#264f78",
        "select_fg": "#ffffff", "disabled": "#6e6e6e",
    },
    "light": {
        "bg": "#f0f0f0", "surface": "#ffffff", "input": "#ffffff",
        "text": "#1a1a1a", "muted": "#666666", "border": "#c8c8c8",
        "active": "#e5e5e5", "select_bg": "#cce4f7",
        "select_fg": "#1a1a1a", "disabled": "#a0a0a0",
    },
}
IDLE_UNLOAD_OPTIONS = {
    "0（不卸載）": 0,
    "5": 5,
    "10": 10,
    "15": 15,
    "30": 30,
}
DEFAULT_SETTINGS = {
    "punctuation_style": "full",
    "end_punctuation": "guess",
    "polish_level": "normal",
    "context_limit": CONTEXT_LIMIT,
    "idle_unload_minutes": 0,
    "theme": "dark",
    "autostart": False,
    "auto_paste": True,    # 自動輸入到游標處
    "audio_direct": False,  # 音訊直送 AI
    "denoise": True,        # 降噪
    "ptt_key": "f9",        # 按住錄音鍵（預設 F9）
}


def should_unload_whisper(now, last_used, idle_minutes, loaded,
                          busy=False, recording=False, loading=False):
    """空閒卸載計時判斷（純函數，方便離線測試）。

    idle_minutes=0 表示不卸載；模型沒載入、正在處理/錄音/載入中
    都不卸載。last_used 是模型載入完成或上次辨識完成的 monotonic 時間。
    剛好達到設定分鐘數就卸載。"""
    try:
        idle_minutes = int(idle_minutes)
    except (TypeError, ValueError):
        return False
    if idle_minutes <= 0 or not loaded or busy or recording or loading:
        return False
    if last_used is None:
        return False
    return now - last_used >= idle_minutes * 60


def normalize_settings(data):
    """把設定檔內容正規化；缺漏/不合法就用預設，context 夾在 0-10。"""
    out = dict(DEFAULT_SETTINGS)
    if isinstance(data, dict):
        if data.get("punctuation_style") in PUNCTUATION_STYLES.values():
            out["punctuation_style"] = data["punctuation_style"]
        if data.get("end_punctuation") in END_PUNCTUATION_STYLES.values():
            out["end_punctuation"] = data["end_punctuation"]
        if data.get("polish_level") in POLISH_LEVELS.values():
            out["polish_level"] = data["polish_level"]
        try:
            out["context_limit"] = max(
                0, min(10, int(data.get("context_limit", CONTEXT_LIMIT))))
        except (TypeError, ValueError):
            pass
        try:
            idle = int(data.get("idle_unload_minutes", 0))
        except (TypeError, ValueError):
            idle = 0
        if idle in IDLE_UNLOAD_OPTIONS.values():
            out["idle_unload_minutes"] = idle
        if data.get("theme") in THEME_OPTIONS.values():
            out["theme"] = data["theme"]
        out["autostart"] = data.get("autostart") is True
        for key in ("auto_paste", "audio_direct", "denoise"):
            if isinstance(data.get(key), bool):
                out[key] = data[key]
        if data.get("ptt_key") in PTT_KEY_OPTIONS.values():
            out["ptt_key"] = data["ptt_key"]
    return out


def _punctuation_rule(settings):
    style = settings["punctuation_style"]
    end = settings["end_punctuation"]
    if style == "space":
        rule = ("- 標點風格：不要使用任何標點符號（不要，。！？；：、），"
                "句中停頓和分句只用一個半形空格分隔。")
        if end == "guess":
            rule += ("句尾也要猜語意是否完整：完整就以一個空格結尾，"
                     "明顯還沒講完就不要加尾隨空格。")
        elif end == "period":
            rule += "每一句結尾加一個空格。"
        else:
            rule += "句尾不要加空格或其他符號。"
        return rule
    if style == "none":
        return ("- 標點風格：不要使用任何標點符號，也不要用空格分隔，"
                "句尾不要加標點或空格。")
    rule = "- 加上正確的全形標點，句中該停頓處加逗號。"
    if end == "guess":
        rule += ("使用者是一句一句講的，你要猜測這一句到底講完了沒有。"
                 "句尾標點是必填的（短詞原樣保留、翻譯指令除外）："
                 "意思完整、是完整句子，結尾必須加句號"
                 "（問句加問號、驚嘆加驚嘆號）；"
                 "明顯還沒講完、語意未完、後面還會接下一句（例如停在因為、所以、"
                 "然後、但是、如果、的時候這類連接或從屬說法），結尾必須加逗號，"
                 "不要硬加句號。無論哪一種，絕對不可以讓句子以文字直接結尾、"
                 "沒有任何句尾標點；輸出前檢查最後一個字元是不是標點。")
    elif end == "period":
        rule += ("句尾標點是必填的（短詞原樣保留、翻譯指令除外）："
                 "每一句結尾一律必須加句號（問句加問號、驚嘆加驚嘆號），"
                 "不要用逗號結尾，也絕對不可以沒有句尾標點；"
                 "輸出前檢查最後一個字元是不是標點。")
    else:
        rule += "句尾不要加句號、逗號、問號或驚嘆號。"
    return rule


def _style_rule(settings):
    level = settings["polish_level"]
    if level == "fix":
        return ("- 潤飾程度只修錯字：只改明顯辨識錯誤和同音錯字，"
                "不要重組語序、不要刪口頭禪或重複詞、不要改寫說法；"
                "原句怎麼講就怎麼留，只把錯的字修對。")
    if level == "colloquial":
        return ("- 潤飾程度口語保留多一點：保留使用者的口語說法、語氣詞和"
                "自然停頓，不要改成書面語；只修明顯辨識錯誤、刪掉無意義的"
                "重複片段，讓它讀得懂就好。")
    return ("- 刪掉贅字和口頭禪（嗯、啊、那個、就是說這類無意義填充）。"
            "講話重講造成的重複詞只留一個（例如「我把我把麥克風換回來」"
            "是「我把麥克風換回來」），講到一半重講的殘缺片段直接刪掉，"
            "只留最後講完整的那次；但正常強調或疊字（例如「慢慢來」"
            "「非常非常好」）保留。")


def _context_block(prev, limit=CONTEXT_LIMIT):
    if isinstance(prev, str):
        prev = [prev] if prev.strip() else []
    if limit <= 0:
        return ""
    prev = [p.strip() for p in prev if p and p.strip()][-limit:]
    if not prev:
        return ""
    return ("\n前文（只是上下文，幫你判斷同音字和指涉，"
            "不要重複輸出、不要潤飾它）：\n"
            + "\n".join(prev) + "\n")


_PUNCT_TO_STRIP = set(
    "，。、；：？！…—～·「」『』（）【】《》〈〉“”‘’﹐﹑﹒﹔﹕﹖﹗"
    ",.;:?!()[]{}<>\"'`~@#$^&*|\\")


def strip_punctuation_for_polish(text):
    """送潤飾前刪掉 whisper 照停頓加的標點，讓 AI 依語意重判。
    保留詞內符號：小數點/檔名點（3.14、stdio.h）、底線（voice_polish）、
    詞內連字號/斜線/撇號（well-known、and/or、don't）。"""
    if not text:
        return text
    out = []
    for i, ch in enumerate(text):
        if ch in _PUNCT_TO_STRIP:
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if ch in ".-/'" and prev.isalnum() and nxt.isalnum():
                out.append(ch)
            continue
        out.append(ch)
    return " ".join("".join(out).split())


def is_translate_command(raw):
    """whisper 原文以「翻譯」開頭才算翻譯指令（容忍開頭空白/標點）。
    句中提到翻譯的一般句子不算；音訊直送沒有原文，不走這裡。"""
    if not raw:
        return False
    text = raw.lstrip(" \t\r\n，。、；：？！…—～·「」『』（）【】《》〈〉“”‘’"
                      ",.;:?!()[]{}<>\"'`~")
    return text.startswith("翻譯")


def is_newline_command(raw):
    """只說「換行」兩個字（去標點後剛好等於換行）就是換行指令：
    原文如此直接送 Enter 不送 AI；AI 潤飾結果如此也送 Enter 不打字。
    句中含換行不觸發，照常潤飾。"""
    if not raw:
        return False
    return strip_punctuation_for_polish(raw).replace(" ", "") == "換行"


# 只說指令詞本身才觸發（判定同換行：去標點後剛好等於指令詞，
# 句中含詞不觸發）。值是 str 就打那個字元（全形標點/空格），
# 是 ("ctrl", vk) 就送 Ctrl+該鍵（全選/複製/貼上），
# 是 ("backspace", n) 就送 n 次退格（刪除=刪一個字），
# 是 ("key", vk) 就送該虛擬鍵按下+放開（送出=真的 Enter 鍵）。
EDIT_COMMANDS = {
    "句號": "。",
    "逗號": "，",
    "問號": "？",
    "驚嘆號": "！",
    "頓號": "、",
    "冒號": "：",
    "分號": "；",
    "空格": " ",
    "全選": ("ctrl", 0x41),  # Ctrl+A
    "複製": ("ctrl", 0x43),  # Ctrl+C
    "貼上": ("ctrl", 0x56),  # Ctrl+V
    "刪除": ("backspace", 1),  # 退格刪一個字
    "送出": ("key", 0x0D),  # VK_RETURN 真的 Enter 鍵
}


_PUNCT_NAMES = ("句號", "逗號", "問號", "驚嘆號", "頓號", "冒號", "分號")


def edit_command(raw):
    """原文/AI 結果去標點後剛好等於編輯指令詞，回 (指令詞, 動作)；
    「標點符號+標點名」（例如標點符號句號）也觸發打該標點。
    句子中間出現不觸發，否則 None，照常潤飾。"""
    if not raw:
        return None
    word = strip_punctuation_for_polish(raw).replace(" ", "")
    if word in EDIT_COMMANDS:
        return word, EDIT_COMMANDS[word]
    if word.startswith("標點符號"):
        name = word[len("標點符號"):]
        if name in _PUNCT_NAMES:
            return name, EDIT_COMMANDS[name]
    return None


SUBMIT_MARKER = "<送出>"


def split_submit_marker(answer):
    """AI 判斷句尾「送出」是真送出時，文字最後會帶 <送出> 標記。

    回 (去掉標記的文字, 是否要打完字後按真的 Enter)。
    標記只認在文字最後（後面可有空白）；句中出現的同樣字串
    是內容，不動。"""
    text = (answer or "").rstrip()
    if text.endswith(SUBMIT_MARKER):
        return text[:-len(SUBMIT_MARKER)].rstrip(), True
    return answer, False


# 翻譯指令可指定的語言（長的排前面，先比對長名稱）。
_TRANSLATE_LANGS = (
    "繁體中文", "簡體中文", "西班牙文", "西班牙語", "葡萄牙文",
    "葡萄牙語", "越南文", "越南語", "泰文", "泰語", "印尼文",
    "印尼語", "俄文", "俄語", "法文", "法語", "德文", "德語",
    "義大利文", "義大利語", "阿拉伯文", "阿拉伯語", "中文",
    "國語", "華語", "日文", "日語", "韓文", "韓語", "英文",
    "英語", "荷蘭文", "荷蘭語",
)
_TRANSLATE_CHINESE = {"繁體中文", "簡體中文", "中文", "國語", "華語"}


def _translate_parts(raw):
    """拆翻譯指令：回 (指定語言或 "", 待翻內容)；不是指令回 (None, "")。"""
    if not is_translate_command(raw):
        return None, ""
    text = raw.lstrip(" \t\r\n，。、；：？！…—～·「」『』（）【】《》〈〉“”‘’"
                      ",.;:?!()[]{}<>\"'`~")
    rest = text[len("翻譯"):].lstrip(" \t，。、；：？！,.;:?!")
    body = rest
    for prefix in ("成", "為", "到"):
        if body.startswith(prefix):
            body = body[len(prefix):].lstrip(" \t")
            break
    for lang in _TRANSLATE_LANGS:
        if body.startswith(lang):
            return lang, body[len(lang):].lstrip(" \t，。、；：？！,.;:?!")
    return "", rest


def translate_target(raw):
    """翻譯指令的目標語言；指定語言優先，沒指定看內容自動決定：
    主要英文翻繁體中文、主要中文（或其他）翻英文。
    不是翻譯指令回 None。"""
    lang, content = _translate_parts(raw)
    if lang is None:
        return None
    if lang:
        return lang
    han = sum(1 for ch in content if _is_han(ch))
    latin = sum(1 for ch in content
                if ch.isascii() and ch.isalpha())
    return "繁體中文" if latin > han else "英文"


def _is_han(ch):
    return ("㐀" <= ch <= "䶿" or "一" <= ch <= "鿿"
            or "豈" <= ch <= "﫿")


def translate_result_wrong_language(raw, answer):
    """翻譯譯文語言不對就視為失敗（切下一家重試）：
    目標中文（指定或英文內容自動）結果必須主要中文；
    目標英文結果主要中文就擋；日文有假名、韓文有諺文放行，
    日文單詞全漢字（例如東京）也放行，長句全漢字才擋。"""
    target = translate_target(raw)
    if target is None:
        return False
    text = (answer or "").strip()
    if not text:
        return False  # 空白由 run_chain 另外處理
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    han = sum(1 for ch in letters if _is_han(ch))
    if target in _TRANSLATE_CHINESE:
        # 英翻中回英文（或主要英文）就是沒照指令。
        return han * 2 <= len(letters)
    if target in ("日文", "日語") and any(
            "぀" <= ch <= "ヿ" for ch in text):
        return False
    if target in ("韓文", "韓語") and any(
            "가" <= ch <= "힣" for ch in text):
        return False
    if han * 2 <= len(letters):
        return False  # 中文不到一半，不算主要還是中文
    if target in ("日文", "日語") and han <= 3:
        return False  # 可能是全漢字的日文單詞
    return True


_TONE_PUNCT = set("？！?…。；：、，?!.;:,")


def _tone_hint_block(raw):
    """語氣線索：whisper 原文含它照語氣/停頓加的標點
    （問號/驚嘆號/省略號/逗號位置），附給 AI 參考判斷句尾與語氣，
    但不照抄標點位置。原文沒有任何標點就沒線索可給，回空字串。"""
    if not raw or not any(ch in _TONE_PUNCT for ch in raw):
        return ""
    return ("\n語氣線索（辨識器原文，含它照語氣和停頓加的標點，"
            "只供判斷語氣和句尾、不要照抄標點、不要輸出這段）：\n"
            + raw.strip() + "\n")


def _repolish_block(prev_versions):
    """三擊重新潤飾時附加的說明：列出同一句歷次全部舊版，
    明說這些全錯、輸出不得與任一舊版相同、必須換新猜測。"""
    if isinstance(prev_versions, str):
        versions = [prev_versions]
    else:
        versions = list(prev_versions or [])
    versions = [v.strip() for v in versions
                if isinstance(v, str) and v.strip()]
    if not versions:
        versions = ["（空）"]
    listed = "\n".join(f"舊版{i}：{v}"
                         for i, v in enumerate(versions, 1))
    return ("\n重新潤飾：這一句之前已經潤飾過，使用者不滿意、"
            "要求重新潤飾。既然要求重新潤飾，就代表下面列出的"
            "歷次舊版全部都有錯誤，不是可能，是確定有錯"
            "（同音字猜錯、標點不對、意思跑掉、用詞不合理等）；"
            "使用者多次要求重潤，就代表前面每一版都是錯的。"
            "你必須找出錯誤並改好，換一個新的、更合理的猜測，"
            "絕對不可以原樣輸出，輸出不得與下面任一舊版完全相同，"
            "也不可以改回任何一個出現過的舊版；"
            "如果覺得舊版看起來沒問題，那是你沒看出來，"
            "請回到辨識文字逐字重新判斷每個詞的讀音和意思。"
            "舊版正確的部分可以保留，但至少要改掉錯誤的那一處，"
            "整體必須是一個沒出現過的新版本。"
            "歷次舊版（全部是錯的，僅供對照、禁止重複）：\n"
            + listed + "\n")


def build_prompt(raw, prev="", settings=None, repolish_prev=None):
    """組潤飾 prompt；prev 是最近幾句潤飾結果（list；也接受單一字串），
    句數依 settings 的 context_limit，只當上下文幫忙判同音字。
    raw 的標點先刪掉由 AI 重判（原始欄顯示仍用未刪的原文）。
    repolish_prev 不是 None 時是三擊重新潤飾：附上一版結果，
    明說上一版可能有錯、請仔細改好。"""
    settings = normalize_settings(settings)
    return PROMPT.replace("{punctuation_rule}",
                          _punctuation_rule(settings)) \
        .replace("{style_rule}", _style_rule(settings)) \
        .replace("{context}",
                 _context_block(prev, settings["context_limit"])) \
        .replace("{text}", strip_punctuation_for_polish(raw)) \
        .replace("{tone}", _tone_hint_block(raw)) \
        .replace("{repolish}",
                 _repolish_block(repolish_prev)
                 if repolish_prev is not None else "")


def build_audio_prompt(prev="", settings=None):
    """音訊直送 prompt：同一套潤飾規則 + 前文，
    改成直接聽附上的音訊還原成通順繁中，只回文字。"""
    settings = normalize_settings(settings)
    prompt = PROMPT.replace("{punctuation_rule}",
                            _punctuation_rule(settings)) \
        .replace("{style_rule}", _style_rule(settings)) \
        .replace("{context}",
                 _context_block(prev, settings["context_limit"])) \
        .replace("{repolish}", "") \
        .replace("{tone}", "")
    prompt = prompt.replace(
        "你是語音辨識潤稿員。辨識文字可能有錯，你的工作是還原使用者真正講的那句話",
        "你是語音潤稿員。請直接聽附上的音訊，還原使用者真正講的那句話")
    prompt = prompt.replace("如果辨識文字只有一個字",
                            "如果音訊內容只有一個字")
    prompt = prompt.replace("辨識文字以「翻譯」開頭時",
                            "音訊內容以「翻譯」開頭時")
    # 音訊直送沒有辨識文字，標點重判那條不適用，換成聽音判標點
    prompt = prompt.replace(
        "- 標點重判：下面辨識文字的標點符號已全部刪除"
        "（辨識器照停頓亂加的逗號不可靠），標點由你依語意自己判斷"
        "該加在哪裡、加什麼，不要因為原文停頓就加逗號；"
        "英文詞內的小數點、底線等程式符號有保留，不要刪。"
        "但辨識文字下面會附一段「語氣線索」，是辨識器原文含它照"
        "語氣和停頓加的標點：問號提示疑問語氣、驚嘆號提示感嘆或"
        "強調、省略號提示停頓遲疑或話沒講完、逗號位置提示停頓。"
        "參考線索判斷句尾標點和語氣（例如線索句尾是問號，輸出句尾"
        "就用問號；線索有省略號，輸出可保留省略號或用逗號收尾表示"
        "沒講完），但不要照抄線索的標點位置，標點仍依語意自己判斷，"
        "線索和語意衝突時以語意為準。",
        "- 標點由你依語意和聽到的語氣自己判斷該加在哪裡、加什麼："
        "語氣上揚是疑問就用問號、感嘆強調用驚嘆號、停頓遲疑或話沒"
        "講完可用省略號或逗號收尾；不要只因為講話停頓就加逗號。")
    prompt = prompt.replace(
        "辨識文字：\n{text}",
        "請直接聽附上的音訊，把使用者講的話還原成通順的繁體中文句子，"
        "只回傳文字，不要解釋。聽不到人聲就只回傳空字串。")
    return prompt


# ---------- key ----------
KEY_PROVIDERS = ("gemini", "groq", "openrouter", "sambanova")


def _app_dir():
    return os.path.dirname(os.path.abspath(__file__))


ICON_FILE = "voice_polish.ico"


def _icon_path():
    return os.path.join(_app_dir(), ICON_FILE)


def load_keys_json():
    """讀同資料夾 keys.json，回 {provider: key}；不存在/壞掉回 {}。"""
    path = os.path.join(_app_dir(), "keys.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v.strip() for k, v in data.items()
            if k in KEY_PROVIDERS and isinstance(v, str) and v.strip()}


def ensure_keys_json():
    """keys.json 不存在就建立空範本；回檔案路徑。"""
    path = os.path.join(_app_dir(), "keys.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: "" for k in KEY_PROVIDERS}, f,
                      ensure_ascii=False, indent=2)
            f.write("\n")
    return path


def read_key(filename):
    """讀 key：先 keys.json，缺該家再 fallback 舊 *_key.txt。"""
    provider = filename
    for suffix in ("_key.txt", ".txt"):
        if provider.endswith(suffix):
            provider = provider[:-len(suffix)]
            break
    key = load_keys_json().get(provider, "")
    if key:
        return key
    try:
        with open(os.path.join(_app_dir(), filename),
                  encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""



# ---------- 麥克風選擇 ----------
SETTINGS_FILE = "voice_polish_settings.json"
SYSTEM_DEFAULT_MIC = "系統預設"


_FAKE_MIC_WORDS = ("喇叭", "混音", "stereo mix", "sound mapper",
                   "主要音效擷取")


def dedupe_input_devices(devices, hostapis=None):
    """從 query_devices 結果挑真正的麥克風，回 [(index, name), ...]。

    同一裝置在 MME/DirectSound/WASAPI 等 host API 下會重複出現，
    只留 WASAPI 那份（找不到 WASAPI 輸入才退回全部）；
    喇叭/立體聲混音/Sound Mapper 這類假輸入裝置排除；
    最後同名去重複。"""
    wasapi = set()
    for i, h in enumerate(hostapis or []):
        try:
            if "wasapi" in str(h.get("name", "")).lower():
                wasapi.add(i)
        except Exception:
            continue
    candidates = []  # (index, name, is_wasapi)
    for i, d in enumerate(devices):
        try:
            if int(d.get("max_input_channels", 0)) <= 0:
                continue
            name = str(d.get("name", "")).strip()
            is_wasapi = d.get("hostapi") in wasapi
        except Exception:
            continue
        if not name:
            continue
        if any(w in name.lower() for w in _FAKE_MIC_WORDS):
            continue
        candidates.append((i, name, is_wasapi))
    if any(is_wasapi for _, _, is_wasapi in candidates):
        candidates = [c for c in candidates if c[2]]
    seen, out = set(), []
    for i, name, _ in candidates:
        if name not in seen:
            seen.add(name)
            out.append((i, name))
    return out


def list_input_devices():
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        hostapis = None
    return dedupe_input_devices(devices, hostapis)


def load_settings_data():
    """讀 voice_polish_settings.json 原始 dict；不存在/壞掉回 {}。"""
    try:
        with open(os.path.join(_app_dir(), SETTINGS_FILE),
                  encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings_data(updates):
    """把 updates 合併進設定檔（保留其他欄位，例如麥克風選擇）。"""
    data = load_settings_data()
    data.update(updates)
    try:
        with open(os.path.join(_app_dir(), SETTINGS_FILE), "w",
                  encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except OSError:
        pass


def load_polish_settings():
    return normalize_settings(load_settings_data())


def save_polish_settings(settings):
    save_settings_data(normalize_settings(settings))


def load_mic_setting():
    """讀上次選的麥克風名稱；沒選/系統預設/壞掉回 None。"""
    name = load_settings_data().get("mic_name")
    if isinstance(name, str) and name.strip() \
            and name.strip() != SYSTEM_DEFAULT_MIC:
        return name.strip()
    return None


def save_mic_setting(name):
    """存麥克風選擇（None=系統預設）到設定檔，下次啟動記住。"""
    save_settings_data({"mic_name": name})


# ---------- 開機自啟動（Windows 登錄 Run）----------
AUTOSTART_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "voice_polish"
AUTOSTART_ARG = "--tray"  # 開機啟動時直接縮到系統匣，不跳視窗


def autostart_command(executable=None, script=None):
    """登錄 Run 要寫的指令：pythonw + .pyw + --tray（無 console）。

    目前若是用 python.exe 開的，換成同資料夾的 pythonw.exe；
    script 一律指向同資料夾的 .pyw，不論現在開的是 .py 還是 .pyw。"""
    exe = executable or sys.executable
    # 用 ntpath 切 Windows 路徑（離線在非 Windows 測也切得對）
    import ntpath
    folder, base = ntpath.split(exe)
    if base.lower() == "python.exe":
        exe = ntpath.join(folder, "pythonw.exe")
    script = script or os.path.join(_app_dir(), "voice_polish_gui.pyw")
    return '"%s" "%s" %s' % (exe, script, AUTOSTART_ARG)


def set_autostart(enabled, winreg_module=None, command=None):
    """勾選開機自啟動就寫登錄 Run，取消就刪掉那個值。

    winreg_module 可注入假物件做離線測試；真的用時才 import winreg
    （只有 Windows 有）。失敗丟例外，讓呼叫端把勾選還原並顯示原因。"""
    if winreg_module is None:
        import winreg as winreg_module
    key = winreg_module.CreateKeyEx(
        winreg_module.HKEY_CURRENT_USER, AUTOSTART_REG_KEY, 0,
        winreg_module.KEY_SET_VALUE)
    try:
        if enabled:
            winreg_module.SetValueEx(
                key, AUTOSTART_VALUE_NAME, 0, winreg_module.REG_SZ,
                command or autostart_command())
        else:
            try:
                winreg_module.DeleteValue(key, AUTOSTART_VALUE_NAME)
            except FileNotFoundError:
                pass  # 本來就沒設定，取消等於已取消
    finally:
        winreg_module.CloseKey(key)


def get_autostart(winreg_module=None):
    """登錄 Run 裡現在有沒有 voice_polish；讀不到回 None。"""
    try:
        if winreg_module is None:
            import winreg as winreg_module
        key = winreg_module.OpenKey(
            winreg_module.HKEY_CURRENT_USER, AUTOSTART_REG_KEY, 0,
            winreg_module.KEY_QUERY_VALUE)
        try:
            value, _ = winreg_module.QueryValueEx(
                key, AUTOSTART_VALUE_NAME)
            return bool(str(value).strip())
        finally:
            winreg_module.CloseKey(key)
    except Exception:
        return None

def device_default_rate(device):
    """裝置原生取樣率；查不到回 SAMPLE_RATE。
    藍牙 Hands-Free 等 WASAPI 裝置常不支援 16000，
    硬開會直接失敗，這時要用它的原生率錄再重取樣。"""
    try:
        info = sd.query_devices(device) if device is not None \
            else sd.query_devices(kind="input")
        rate = int(float(info.get("default_samplerate") or 0))
        return rate if rate > 0 else SAMPLE_RATE
    except Exception:
        return SAMPLE_RATE


def mic_openable(device):
    """裝置能不能開：16000 或原生取樣率任一可開就算能用。
    只做 check_input_settings，不真的開串流。"""
    for rate in {SAMPLE_RATE, device_default_rate(device)}:
        try:
            sd.check_input_settings(device=device, channels=1,
                                    dtype="int16", samplerate=rate)
            return True
        except Exception:
            continue
    return False


def resample_audio(audio, from_rate, to_rate):
    """線性重取樣（float64 中間值，呼叫端決定輸出型別）。"""
    audio = np.asarray(audio)
    if from_rate == to_rate or len(audio) == 0:
        return audio.astype(np.float64)
    n = max(1, int(round(len(audio) * to_rate / from_rate)))
    xp = np.linspace(0, len(audio) - 1, num=len(audio))
    x = np.linspace(0, len(audio) - 1, num=n)
    return np.interp(x, xp, audio.astype(np.float64))


def resample_to_16k(audio, rate):
    """把原生取樣率錄的 int16 音訊重取樣成 16000（whisper/播放用）。"""
    if rate == SAMPLE_RATE or len(audio) == 0:
        return audio
    return resample_audio(audio, rate, SAMPLE_RATE) \
        .round().astype("int16")


def denoise_audio(audio, sample_rate=SAMPLE_RATE):
    """保守 spectral gating 降噪：int16 mono 進、同長度 int16 出。

    用 STFT 估計每頻率的背景噪音（低百分位 + 低能量幀，取較小者，
    避免整段都在講話時把人聲當噪音），再用軟遮罩壓低雜音。
    遮罩下限 0.18，不把弱子音完全吃掉；只用 numpy，無新依賴。"""
    audio = np.asarray(audio).flatten()
    if len(audio) < 1024 or not np.any(audio):
        return audio.astype("int16", copy=True)
    x = audio.astype(np.float64) / 32768.0
    x = x - np.mean(x)  # 去 DC offset，避免低頻估計被直流污染
    frame = 512
    hop = 128
    window = np.hanning(frame)
    padded = np.pad(x, (frame, frame), mode="reflect")
    count = 1 + (len(padded) - frame) // hop
    shape = (count, frame)
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=shape, strides=strides)
    spectrum = np.fft.rfft(frames * window, axis=1)
    magnitude = np.abs(spectrum)

    # 噪音估計取兩種方法的較小值，寧可少降也不要吃掉人聲：
    # 1) 每頻率時間軸 10 百分位；2) 最安靜 20% 幀的中位數。
    percentile_noise = np.percentile(magnitude, 10, axis=0) * 1.25
    frame_energy = np.mean(frames ** 2, axis=1)
    quiet_count = max(5, int(round(count * 0.2)))
    quiet_idx = np.argpartition(frame_energy, quiet_count - 1)[:quiet_count]
    quiet_noise = np.median(magnitude[quiet_idx], axis=0) * 1.1
    noise = np.minimum(percentile_noise, quiet_noise)
    # 頻率方向平滑，避免單一頻格估計跳動造成音樂性雜音。
    noise = np.convolve(np.pad(noise, (1, 1), mode="edge"),
                        np.array([0.25, 0.5, 0.25]), mode="valid")

    mask = np.clip(1.0 - 0.85 * noise / np.maximum(magnitude, 1e-12),
                   0.18, 1.0)
    # 極低頻多半是風扇/桌面震動，人聲基頻通常在 80Hz 以上，額外壓低。
    freqs = np.fft.rfftfreq(frame, d=1.0 / sample_rate)
    low_gain = np.clip((freqs - 45.0) / 45.0, 0.25, 1.0)
    mask *= low_gain
    # 時間方向平滑遮罩，減少忽大忽小的抽吸感。
    padded_mask = np.pad(mask, ((1, 1), (0, 0)), mode="edge")
    mask = (padded_mask[:-2] + 2.0 * padded_mask[1:-1]
            + padded_mask[2:]) / 4.0

    cleaned_frames = np.fft.irfft(spectrum * mask, n=frame, axis=1) * window
    output = np.zeros(len(padded), dtype=np.float64)
    norm = np.zeros(len(padded), dtype=np.float64)
    window_sq = window ** 2
    for i, row in enumerate(cleaned_frames):
        start = i * hop
        output[start:start + frame] += row
        norm[start:start + frame] += window_sq
    output = np.divide(output, norm, out=np.zeros_like(output),
                       where=norm > 1e-8)
    output = output[frame:frame + len(audio)]
    return np.clip(np.round(output * 32768.0), -32768, 32767).astype("int16")


def normalize_gain_audio(audio, sample_rate=SAMPLE_RATE):
    """錄音增益正規化：int16 mono 進、同長度 int16 出。

    降噪後、送 whisper/音訊直送前，把小聲錄音放大到目標音量，
    辨識比較穩。用「有聲音片段」的 RMS 估音量（取較大聲的幀，
    不被停頓拉低），目標約 -16 dBFS；增益上限 8 倍，放大後峰值
    不超過 0.95 防破音。幾乎靜音（只有底噪）不放大，避免把雜音
    炸開讓 whisper 幻聽；本來就大聲的不動，峰值爆了才壓回 0.95。"""
    audio = np.asarray(audio).flatten()
    if len(audio) == 0:
        return audio.astype("int16", copy=True)
    x = audio.astype(np.float64) / 32768.0
    peak = float(np.max(np.abs(x)))
    if peak == 0:
        return audio.astype("int16", copy=True)
    # 20ms 一幀算 RMS，取較大聲 30% 幀的平均當人聲音量。
    frame = max(1, int(sample_rate * 0.02))
    count = len(x) // frame
    if count >= 5:
        frames = x[:count * frame].reshape(count, frame)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        loud_count = max(1, int(round(count * 0.3)))
        active_rms = float(np.mean(
            np.sort(frame_rms)[-loud_count:]))
    else:
        active_rms = float(np.sqrt(np.mean(x ** 2)))
    # 太安靜視為沒講話/只有底噪，不放大。
    if active_rms < 0.004 or peak < 0.01:
        return audio.astype("int16", copy=True)
    target_rms = 0.16
    gain = target_rms / active_rms
    gain = min(gain, 8.0, 0.95 / peak)
    if gain <= 1.05:
        # 已經夠大聲；只有峰值太貼頂才稍微壓回防破音。
        if peak > 0.95:
            gain = 0.95 / peak
        else:
            return audio.astype("int16", copy=True)
    return np.clip(np.round(x * gain * 32768.0),
                   -32768, 32767).astype("int16")


def prepare_playback_audio(audio, target_rate):
    """錄音（int16, 16000）轉成可播放的 float32 mono：
    重取樣到輸出裝置原生率 + 音量正規化。

    舊寫法 sd.play(audio, 16000) 直接丟預設輸出：WASAPI 輸出
    （耳機/喇叭原生多半 44100/48000）不吃 16000 時會沒聲音，
    錄音音量又小，就算播出來也聽不到。回 (float32 音訊, 原始峰值)。"""
    audio = np.asarray(audio).flatten()
    peak = int(np.max(np.abs(audio.astype(np.int32)))) if len(audio) else 0
    data = resample_audio(audio, SAMPLE_RATE, target_rate) / 32768.0
    if peak > 0:
        # 太小聲就放大到接近滿刻度（上限 12 倍，避免把底噪炸開）；
        # 本來就大聲只壓到 0.95 防破音。
        gain = min(0.95 / (peak / 32768.0), 12.0)
        if gain > 1.0 or peak > 31129:
            data = data * gain
    return np.clip(data, -1.0, 1.0).astype(np.float32), peak


def default_output_info():
    """預設輸出裝置 (index 或 None, 名稱, 原生取樣率)。
    查不到就回 (None, "系統預設輸出", 48000)，讓播放自己試。"""
    try:
        idx = sd.default.device[1]
        if idx is not None and int(idx) >= 0:
            info = sd.query_devices(int(idx))
            rate = int(float(info.get("default_samplerate") or 0))
            return int(idx), str(info.get("name") or "系統預設輸出"), \
                rate if rate > 0 else 48000
    except Exception:
        pass
    try:
        info = sd.query_devices(kind="output")
        rate = int(float(info.get("default_samplerate") or 0))
        return None, str(info.get("name") or "系統預設輸出"), \
            rate if rate > 0 else 48000
    except Exception:
        return None, "系統預設輸出", 48000

# ---------- AI 呼叫 ----------
_gemini_conn = None


def ask_gemini(prompt, key, model_id):
    """長連線呼叫 Gemini，省每句重新 TLS 握手。"""
    global _gemini_conn
    payload = json.dumps({
        "model": model_id,
        # Flash 不支援 minimal，最低 low；Flash-Lite 可以 minimal
        "reasoning_effort": "minimal" if "lite" in model_id else "low",
        "max_tokens": 1024,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    start = time.monotonic()
    for attempt in (1, 2):
        try:
            if _gemini_conn is None:
                _gemini_conn = http.client.HTTPSConnection(
                    "generativelanguage.googleapis.com", timeout=15)
            _gemini_conn.request(
                "POST", "/v1beta/openai/chat/completions", payload,
                {"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
            resp = _gemini_conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"HTTP {resp.status}: "
                    f"{body[:300].decode('utf-8', 'replace')}")
            data = json.loads(body)
            return data["choices"][0]["message"]["content"] or ""
        except Exception:
            if _gemini_conn is not None:
                _gemini_conn.close()
                _gemini_conn = None
            if attempt == 2 or time.monotonic() - start > 3:
                raise


def wav_bytes(audio, sample_rate=SAMPLE_RATE):
    """int16 mono 音訊包成 wav bytes（給 Gemini inline audio）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(np.asarray(audio, dtype="<i2").tobytes())
    return buf.getvalue()


def build_gemini_audio_payload(prompt, wav):
    """Gemini 原生 generateContent payload：文字 prompt + inline wav。"""
    return {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {
                    "mime_type": "audio/wav",
                    "data": base64.b64encode(wav).decode("ascii"),
                }},
            ],
        }],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 1024},
    }


def ask_gemini_audio(audio, prompt, key,
                     model_id="gemini-3.5-flash-lite"):
    """音訊直送 Gemini 聽寫+潤飾；失敗/回空 raise，
    呼叫端退回 whisper+潤飾鏈。"""
    payload = json.dumps(
        build_gemini_audio_payload(prompt, wav_bytes(audio))).encode()
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent",
        payload,
        {"Content-Type": "application/json",
         "x-goog-api-key": key,
         "User-Agent": "voice-polish/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"Gemini 音訊 HTTP {e.code}: {text}") from e
    parts = (data.get("candidates", [{}])[0]
             .get("content", {}).get("parts", []))
    answer = "".join(part.get("text", "") for part in parts).strip()
    if not answer:
        raise RuntimeError("Gemini 音訊回傳空白")
    return answer


def ask_openai_compat(url, prompt, key, model_id, label, extra=None):
    body = {"model": model_id, "max_tokens": 1024, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        url, json.dumps(body).encode(),
        {"Content-Type": "application/json",
         "Authorization": f"Bearer {key}",
         # 沒帶 User-Agent 會被 Cloudflare 擋 403（code 1010）
         "User-Agent": "voice-polish/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"{label} HTTP {e.code}: {text}") from e
    return data["choices"][0]["message"]["content"] or ""


def ask_groq(prompt, key, model_id):
    # Qwen 用 none 關思考（設 low 反而打開、曾吃光 token 回空）；
    # gpt-oss 最低只能 low。
    effort = "none" if "qwen" in model_id else "low"
    return ask_openai_compat(
        "https://api.groq.com/openai/v1/chat/completions",
        prompt, key, model_id, "Groq", {"reasoning_effort": effort})


def ask_provider(provider, prompt, key, model_id):
    if provider == "gemini":
        return ask_gemini(prompt, key, model_id)
    if provider == "groq":
        return ask_groq(prompt, key, model_id)
    if provider == "openrouter":
        return ask_openai_compat(
            "https://openrouter.ai/api/v1/chat/completions",
            prompt, key, model_id, "OpenRouter")
    if provider == "sambanova":
        return ask_openai_compat(
            "https://api.sambanova.ai/v1/chat/completions",
            prompt, key, model_id, "SambaNova")
    raise RuntimeError(f"未知廠商 {provider}")


def run_chain(prompt, chain, ask_fn, key_fn, notify=None, on_switch=None,
              reject_fn=None, reject_reason="回傳不合要求"):
    """自動切換鏈：依序試每一家，缺 key 跳過，失敗/回空換下一家。
    reject_fn(answer) 為 True 的回傳也視為失敗、切下一家重試
    （重潤回舊版用）。回 (answer, 實際用的顯示名)；
    全失敗 raise 列各家錯誤。"""
    errors, tried = [], []
    for label, provider, model_id, key_file in chain:
        key = key_fn(key_file)
        if not key:
            errors.append(f"{label}: 沒有 key，跳過")
            continue
        if tried and on_switch:
            on_switch(label)
        try:
            answer = ask_fn(provider, prompt, key, model_id)
            if not (answer or "").strip():
                errors.append(f"{label}: 回傳空白")
                tried.append(label)
                if notify:
                    notify(f"{label} 回傳空白，切換下一家")
                continue
            if reject_fn is not None and reject_fn(answer.strip()):
                errors.append(f"{label}: {reject_reason}")
                tried.append(label)
                if notify:
                    notify(f"{label} {reject_reason}，切換下一家重試")
                continue
        except Exception as e:
            errors.append(f"{label}: {e}")
            tried.append(label)
            if notify:
                reason = ("額度滿" if "429" in str(e)
                          or "RESOURCE_EXHAUSTED" in str(e) else "失敗")
                notify(f"{label} {reason}，切換下一家")
            continue
        if notify and tried:
            notify(f"已切換到 {label}")
        return answer.strip(), label
    raise RuntimeError("自動切換全部失敗：\n" + "\n".join(errors))



# ---------- 自動輸入到前景游標處 ----------
def foreground_pid():
    """前景視窗的 process id；非 Windows/失敗回 None。"""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value or None
    except Exception:
        return None


def should_auto_paste(enabled, fg_pid, own_pid):
    """開關開、且前景不是自己視窗時才貼，避免貼進自己結果區重複。
    fg_pid 拿不到（None）時不貼，寧可不輸入也不要貼錯地方。"""
    return bool(enabled) and fg_pid is not None and fg_pid != own_pid


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_int32), ("dy", ctypes.c_int32),
                ("mouseData", ctypes.c_uint32), ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t)]  # ULONG_PTR


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t)]  # ULONG_PTR


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_uint32), ("wParamL", ctypes.c_ushort),
                ("wParamH", ctypes.c_ushort)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT),
                ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


def build_unicode_inputs(text):
    """把文字轉成 SendInput 的 INPUT 陣列（KEYEVENTF_UNICODE 逐字送，
    不經剪貼簿、不經輸入法）。以 UTF-16 code unit 為單位，
    surrogate pair（emoji 等）拆成兩個 unit 依序送，Windows 會組回去。
    換行改送 VK_RETURN 按鍵事件，避免 \r\n 重複換行。"""
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VK_RETURN = 0x0002, 0x0004, 0x0D
    inputs = []

    def key(w_vk, w_scan, flags):
        inp = _INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki.wVk = w_vk
        inp.union.ki.wScan = w_scan
        inp.union.ki.dwFlags = flags
        inputs.append(inp)

    units = text.encode("utf-16-le", "surrogatepass")
    codes = [int.from_bytes(units[i:i + 2], "little")
             for i in range(0, len(units), 2)]
    i = 0
    while i < len(codes):
        code = codes[i]
        if code in (0x0D, 0x0A):  # \r、\n、\r\n 都只換一行
            if code == 0x0D and i + 1 < len(codes) and codes[i + 1] == 0x0A:
                i += 1
            key(VK_RETURN, 0, 0)
            key(VK_RETURN, 0, KEYEVENTF_KEYUP)
        else:
            key(0, code, KEYEVENTF_UNICODE)
            key(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        i += 1
    return inputs


def _send_inputs(inputs):
    if not inputs:
        return 0
    user32 = ctypes.windll.user32
    sent = 0
    for start in range(0, len(inputs), 100):  # 分批送，避免一次太大
        chunk = inputs[start:start + 100]
        arr = (_INPUT * len(chunk))(*chunk)
        n = user32.SendInput(len(chunk), arr, ctypes.sizeof(_INPUT))
        if n != len(chunk):
            raise OSError(f"SendInput 只送出 {n}/{len(chunk)} 個事件")
        sent += n
    return sent


def type_text_unicode(text):
    """SendInput 逐字打進前景程式；回傳實際送出的事件數，失敗丟例外。"""
    return _send_inputs(build_unicode_inputs(text))


def typed_char_count(text):
    """上字字數：換行（\r\n 只算一次）也算一個，退格刪同數。"""
    return len(text.replace("\r\n", "\n").replace("\r", "\n"))


def build_backspace_inputs(count):
    """count 次退格鍵（VK_BACK 按下+放開）的 INPUT 陣列。"""
    INPUT_KEYBOARD, KEYEVENTF_KEYUP, VK_BACK = 1, 0x0002, 0x08
    inputs = []
    for _ in range(max(0, count)):
        for flags in (0, KEYEVENTF_KEYUP):
            inp = _INPUT()
            inp.type = INPUT_KEYBOARD
            inp.union.ki.wVk = VK_BACK
            inp.union.ki.wScan = 0
            inp.union.ki.dwFlags = flags
            inputs.append(inp)
    return inputs


def type_backspaces(count):
    """SendInput 送 count 次退格，刪掉剛打的那一段。"""
    return _send_inputs(build_backspace_inputs(count))


def build_ctrl_inputs(vk):
    """Ctrl+vk 組合鍵的 INPUT 陣列：Ctrl 按下、vk 按下、vk 放開、
    Ctrl 放開（全選 Ctrl+A、複製 Ctrl+C、貼上 Ctrl+V 用）。"""
    INPUT_KEYBOARD, KEYEVENTF_KEYUP, VK_CONTROL = 1, 0x0002, 0x11
    inputs = []
    for code, flags in ((VK_CONTROL, 0), (vk, 0),
                        (vk, KEYEVENTF_KEYUP),
                        (VK_CONTROL, KEYEVENTF_KEYUP)):
        inp = _INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki.wVk = code
        inp.union.ki.wScan = 0
        inp.union.ki.dwFlags = flags
        inputs.append(inp)
    return inputs


def send_ctrl_key(vk):
    """SendInput 送 Ctrl+vk 到前景程式。"""
    return _send_inputs(build_ctrl_inputs(vk))


def build_key_inputs(vk):
    """單一虛擬鍵按下+放開的 INPUT 陣列（送出指令用 VK_RETURN，
    是真的 Enter 按鍵事件，不是 Unicode 換行字元）。Enter 附上
    鍵盤掃描碼 0x1C，有些程式（搜尋框等）只認掃描碼。"""
    INPUT_KEYBOARD, KEYEVENTF_KEYUP = 1, 0x0002
    scan = 0x1C if vk == 0x0D else 0
    inputs = []
    for flags in (0, KEYEVENTF_KEYUP):
        inp = _INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki.wVk = vk
        inp.union.ki.wScan = scan
        inp.union.ki.dwFlags = flags
        inputs.append(inp)
    return inputs


def send_key(vk):
    """SendInput 送單一虛擬鍵（按下+放開）到前景程式。"""
    return _send_inputs(build_key_inputs(vk))

PAIR_LIMIT = 20  # 對照顯示保留最近幾對


def format_pairs(pairs):
    """一對一對照文字：原始：... / 潤飾：...，對與對之間空一行。"""
    return "\n\n".join(f"原始：{r}\n潤飾：{a}" for r, a in pairs)


def format_results(pairs):
    """只取潤飾結果，一句一行。"""
    return "\n".join(a for _, a in pairs)


def rounded_rectangle_points(x1, y1, x2, y2, radius):
    """Canvas 圓角矩形的 polygon 座標；四角外留給透明色透出桌面。"""
    radius = max(0, min(radius, (x2 - x1) / 2, (y2 - y1) / 2))
    if radius == 0:
        return [x1, y1, x2, y1, x2, y2, x1, y2]
    points = []
    corners = (
        (x2 - radius, y1 + radius, -90),   # 右上
        (x2 - radius, y2 - radius, 0),     # 右下
        (x1 + radius, y2 - radius, 90),    # 左下
        (x1 + radius, y1 + radius, 180),   # 左上
    )
    for cx, cy, start in corners:
        for step in range(7):
            angle = math.radians(start + step * 15)
            points.extend((cx + radius * math.cos(angle),
                           cy + radius * math.sin(angle)))
    return points


# ---------- GUI ----------
def dedupe_repeated(text):
    """whisper 幻覺迴圈會整句重複多次，連續重複的句子只留一句。"""
    import re
    parts = [p for p in re.split(r"(?<=[。！？.!?\n])", text) if p.strip()]
    out = []
    for p in parts:
        if not out or out[-1].strip() != p.strip():
            out.append(p)
    return "".join(out).strip()


def strip_hint_leak(text):
    """丟掉混入辨識結果的舊引導詞片段（整句丟棄）；
    全部都是引導詞就回空字串，視為無語音。
    比對前去掉標點空白，標點不同也抓得到。"""
    import re
    parts = [p for p in re.split(r"(?<=[。！？.!?\n])", text) if p.strip()]
    out = []
    for p in parts:
        norm = re.sub(r"[\s，。！？、；：「」『』,.!?;:]", "", p)
        if any(frag in norm for frag in HINT_LEAK_FRAGMENTS):
            continue
        out.append(p)
    return "".join(out).strip()


class WindowsTrayIcon:
    """Windows 系統匣圖示（ctypes Shell_NotifyIcon，不需 pystray）。

    建立一個隱藏的 message-only window 接收系統匣點擊；左鍵還原，
    右鍵跳出「開啟語音潤稿 / 結束」選單。所有回呼都在 GUI 執行緒
    （Tk mainloop 會派送這個視窗的訊息），可以直接碰 tkinter。
    """

    _WM_TRAY = 0x8001          # WM_APP + 1
    _NIM_ADD, _NIM_DELETE = 0, 2
    _NIF_MESSAGE, _NIF_ICON, _NIF_TIP = 0x01, 0x02, 0x04
    _WM_LBUTTONUP, _WM_LBUTTONDBLCLK = 0x0202, 0x0203
    _WM_RBUTTONUP, _WM_CONTEXTMENU = 0x0205, 0x007B
    _WM_COMMAND, _WM_DESTROY, _WM_NULL = 0x0111, 0x0002, 0x0000
    _MENU_OPEN, _MENU_EXIT = 1001, 1002

    def __init__(self, on_restore, on_exit, tooltip="語音潤稿"):
        if os.name != "nt":
            raise OSError("系統匣只支援 Windows")
        self._on_restore = on_restore
        self._on_exit = on_exit
        self._closed = False
        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32
        self._user32, self._shell32 = user32, shell32

        HWND = ctypes.c_void_p
        UINT = ctypes.c_uint
        WPARAM = ctypes.c_size_t
        LPARAM = ctypes.c_ssize_t
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, HWND, UINT, WPARAM, LPARAM)
        self._wndproc_type = WNDPROC

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", UINT), ("lpfnWndProc", WNDPROC),
                        ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int),
                        ("hInstance", HWND), ("hIcon", HWND),
                        ("hCursor", HWND), ("hbrBackground", HWND),
                        ("lpszMenuName", ctypes.c_wchar_p),
                        ("lpszClassName", ctypes.c_wchar_p)]

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", ctypes.c_uint32),
                        ("Data2", ctypes.c_ushort),
                        ("Data3", ctypes.c_ushort),
                        ("Data4", ctypes.c_ubyte * 8)]

        class NOTIFYICONDATAW(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint32), ("hWnd", HWND),
                        ("uID", UINT), ("uFlags", UINT),
                        ("uCallbackMessage", UINT), ("hIcon", HWND),
                        ("szTip", ctypes.c_wchar * 128),
                        ("dwState", ctypes.c_uint32),
                        ("dwStateMask", ctypes.c_uint32),
                        ("szInfo", ctypes.c_wchar * 256),
                        ("uTimeoutOrVersion", UINT),
                        ("szInfoTitle", ctypes.c_wchar * 64),
                        ("dwInfoFlags", ctypes.c_uint32),
                        ("guidItem", GUID), ("hBalloonIcon", HWND)]
        self._notify_cls = NOTIFYICONDATAW

        # 指標大小的回傳值/參數要宣告型別，64 位元才不會被截斷
        user32.DefWindowProcW.argtypes = [HWND, UINT, WPARAM, LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.RegisterClassW.restype = ctypes.c_ushort
        user32.CreateWindowExW.argtypes = [
            ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p,
            ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, HWND, HWND, HWND, HWND]
        user32.CreateWindowExW.restype = HWND
        user32.LoadIconW.argtypes = [HWND, HWND]
        user32.LoadIconW.restype = HWND
        user32.LoadImageW.argtypes = [HWND, ctypes.c_wchar_p, UINT,
                                       ctypes.c_int, ctypes.c_int, UINT]
        user32.LoadImageW.restype = HWND
        user32.RegisterWindowMessageW.argtypes = [ctypes.c_wchar_p]
        user32.RegisterWindowMessageW.restype = UINT
        user32.CreatePopupMenu.restype = HWND
        user32.AppendMenuW.argtypes = [HWND, UINT, ctypes.c_size_t,
                                       ctypes.c_wchar_p]
        user32.TrackPopupMenu.argtypes = [HWND, UINT, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int,
                                          HWND, HWND]
        user32.TrackPopupMenu.restype = ctypes.c_int
        shell32.Shell_NotifyIconW.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(NOTIFYICONDATAW)]
        shell32.Shell_NotifyIconW.restype = ctypes.c_int
        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel32.GetModuleHandleW.restype = HWND

        self._taskbar_created = user32.RegisterWindowMessageW(
            "TaskbarCreated")
        self._wndproc = WNDPROC(self._handle_message)  # 必須留著引用
        hinst = kernel32.GetModuleHandleW(None)
        class_name = "VoicePolishTray_%d" % os.getpid()
        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = hinst
        wc.lpszClassName = class_name
        if not user32.RegisterClassW(ctypes.byref(wc)):
            raise OSError("RegisterClassW 失敗")
        # HWND_MESSAGE (-3)：message-only window，不顯示、不進工作列
        self._hwnd = user32.CreateWindowExW(
            0, class_name, "語音潤稿系統匣", 0, 0, 0, 0, 0,
            ctypes.c_void_p(-3), None, hinst, None)
        if not self._hwnd:
            raise OSError("CreateWindowExW 失敗")
        # 優先用同資料夾的麥克風 .ico；IMAGE_ICON=1, LR_LOADFROMFILE=0x10
        self._hicon = None
        if os.path.exists(_icon_path()):
            self._hicon = user32.LoadImageW(
                None, _icon_path(), 1, 32, 32, 0x10)
        if not self._hicon:
            # IDI_APPLICATION = 32512（MAKEINTRESOURCE）
            self._hicon = user32.LoadIconW(None, ctypes.c_void_p(32512))
        self._tooltip = tooltip
        if not self._add_icon():
            user32.DestroyWindow(self._hwnd)
            self._hwnd = None
            raise OSError("Shell_NotifyIcon 加入系統匣失敗")

    def _notify_data(self):
        nid = self._notify_cls()
        nid.cbSize = ctypes.sizeof(self._notify_cls)
        nid.hWnd = self._hwnd
        nid.uID = 1
        nid.uFlags = self._NIF_MESSAGE | self._NIF_ICON | self._NIF_TIP
        nid.uCallbackMessage = self._WM_TRAY
        nid.hIcon = self._hicon
        nid.szTip = self._tooltip[:127]
        return nid

    def _add_icon(self):
        return bool(self._shell32.Shell_NotifyIconW(
            self._NIM_ADD, ctypes.byref(self._notify_data())))

    def _handle_message(self, hwnd, msg, wparam, lparam):
        try:
            if msg == self._WM_TRAY:
                event = lparam & 0xFFFF
                if event in (self._WM_LBUTTONUP, self._WM_LBUTTONDBLCLK):
                    self._on_restore()
                elif event in (self._WM_RBUTTONUP, self._WM_CONTEXTMENU):
                    self._show_menu()
                return 0
            if msg == self._WM_COMMAND:
                cmd = wparam & 0xFFFF
                if cmd == self._MENU_OPEN:
                    self._on_restore()
                elif cmd == self._MENU_EXIT:
                    self._on_exit()
                return 0
            if self._taskbar_created and msg == self._taskbar_created:
                self._add_icon()  # Explorer 重啟後圖示消失，重新加入
                return 0
            if msg == self._WM_DESTROY:
                return 0
        except Exception:
            pass  # 系統匣回呼出錯不能拖垮主程式
        return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _show_menu(self):
        user32 = self._user32
        menu = user32.CreatePopupMenu()
        if not menu:
            return
        try:
            MF_STRING = 0x0000
            user32.AppendMenuW(menu, MF_STRING, self._MENU_OPEN,
                               "開啟語音潤稿")
            user32.AppendMenuW(menu, MF_STRING, self._MENU_EXIT, "結束")

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            # TrackPopupMenu 前要先 SetForegroundWindow，
            # 選單才會在點外面時正確消失
            user32.SetForegroundWindow(self._hwnd)
            TPM_RIGHTBUTTON, TPM_RETURNCMD = 0x0002, 0x0100
            cmd = user32.TrackPopupMenu(
                menu, TPM_RIGHTBUTTON | TPM_RETURNCMD,
                pt.x, pt.y, 0, self._hwnd, None)
            user32.PostMessageW(self._hwnd, self._WM_NULL, 0, 0)
            if cmd == self._MENU_OPEN:
                self._on_restore()
            elif cmd == self._MENU_EXIT:
                self._on_exit()
        finally:
            user32.DestroyMenu(menu)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._hwnd:
                self._shell32.Shell_NotifyIconW(
                    self._NIM_DELETE, ctypes.byref(self._notify_data()))
                self._user32.DestroyWindow(self._hwnd)
        except Exception:
            pass
        self._hwnd = None


class App:
    def __init__(self, root, start_hidden=False):
        self.root = root
        self._polish_settings = load_polish_settings()
        root.title(f"語音潤稿 voice_polish v{VERSION}")
        root.geometry("980x620")
        root.minsize(880, 520)
        if os.path.exists(_icon_path()):
            try:
                root.iconbitmap(_icon_path())
            except Exception:
                pass  # icon 壞掉不影響程式

        self.recording = False
        self.busy = False
        self.frames = []
        self.last_audio = None  # 最近一次實際送辨識/直送的錄音（降噪開時為降噪後）
        self.last_audio_denoised = False
        self.playing = False
        self._play_stream = None   # 自己的 OutputStream，不用 sd.play 全域串流
        self._play_gen = 0         # 播放世代，舊串流的完成回呼不干擾新播放
        self.stream = None
        self._record_rate = SAMPLE_RATE  # 這次錄音實際用的取樣率
        self.whisper = None
        self._whisper_ready = threading.Event()
        self._whisper_error = None
        self._whisper_lock = threading.Lock()
        self._whisper_loading = False
        self._whisper_last_used = None
        self.history = []  # 最近幾句潤飾結果，送 AI 當上下文（句數看設定）
        self.pairs = []    # (原始辨識, 潤飾結果) 一對一對照，最近 20 對
        self._ptt_down = False       # PTT 鍵是否正按住（防 key repeat）
        self._ptt_active_key = None  # 這次按下的是哪個 PTT 鍵（切設定不卡放開）
        self._ptt_recording = False  # 這次錄音是不是 PTT 開始的
        # 每一句處理是一個 job。潤飾中按 PTT 取消時，先搶上字權
        # 用原文，process 執行緒之後 AI 回來要丟棄；
        # 用 job + lock 原子搶「上字權」，保證同一句只上字一次。
        # 注意：取消那一下 PTT 還按著，絕不能當下 SendInput 上字——
        # Windows 會把 Alt+字元當系統組合鍵（WM_SYSCHAR），
        # 文字被前景程式吞掉。原文要等 PTT 放開才打（pending）。
        self._job_lock = threading.Lock()
        self._job_seq = 0
        self._active_job = None
        self._overlay_notice_job_id = None
        self._pending_cancel_delivery = None  # (job, raw) 等 PTT 放開
        self._pending_delivery_scheduled = False
        # PTT 短按連擊狀態（只在 GUI 執行緒碰）
        self._ptt_press_at = None
        self._ptt_press_kind = None  # record / cancel / busy / None
        self._tap_count = 0
        self._tap_last_release_at = 0.0
        self._tap_action_gen = 0     # 取消待執行的雙擊刪除用
        self._last_typed = None      # 剛打到游標處的那一段（雙擊刪/三擊重潤）
        self._ptt_listener = None
        self._ptt_keyboard_hooks = []  # keyboard 退路的 hook（換鍵要重掛）
        self._ptt_listener_error = None
        self._hint_suffix = ""         # 系統匣提示（接在 PTT 提示後面）
        # 監聽執行緒不能直接碰 tkinter（root.after 跨執行緒會默默失效），
        # 事件先丟 queue，GUI 執行緒定時來收。
        self._ptt_events = queue.Queue()
        self._tray = None            # WindowsTrayIcon，失敗時 None
        self._hidden_to_tray = False
        self._quitting = False

        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=8)
        self.btn = tk.Button(
            top, text=f"開始錄音（按住 {self._ptt_label()}）", width=20,
            command=self.toggle)
        self.btn.pack(side="left")
        tk.Button(top, text="複製結果", command=self.copy_result
                  ).pack(side="left", padx=6)
        tk.Button(top, text="複製對照", command=self.copy_pairs
                  ).pack(side="left")
        tk.Button(top, text="清空", command=self.clear).pack(side="left")
        self.play_btn = tk.Button(top, text="播放上一段錄音",
                                  command=self.toggle_play,
                                  state="disabled")
        self.play_btn.pack(side="left", padx=6)
        self.auto_paste = tk.BooleanVar(
            value=self._polish_settings["auto_paste"])
        tk.Checkbutton(top, text="自動輸入到游標處",
                       variable=self.auto_paste,
                       command=lambda: self._on_toggle_changed(
                           "auto_paste", self.auto_paste)
                       ).pack(side="left", padx=6)
        self.audio_direct = tk.BooleanVar(
            value=self._polish_settings["audio_direct"])
        tk.Checkbutton(top, text="音訊直送 AI",
                       variable=self.audio_direct,
                       command=lambda: self._on_toggle_changed(
                           "audio_direct", self.audio_direct)
                       ).pack(side="left")
        self.denoise = tk.BooleanVar(
            value=self._polish_settings["denoise"])
        tk.Checkbutton(top, text="降噪",
                       variable=self.denoise,
                       command=lambda: self._on_toggle_changed(
                           "denoise", self.denoise)
                       ).pack(side="left", padx=6)
        tk.Button(top, text="開啟 keys.json", command=self.open_keys
                  ).pack(side="right")

        self.status = tk.Label(root, text="載入 whisper medium 模型中（第一次會下載約 1.5GB，請稍等）...",
                               anchor="w")
        self.status.pack(fill="x", padx=10)
        self.hint = tk.Label(root, anchor="w", fg="gray")
        self.hint.pack(fill="x", padx=10)
        mic_row = tk.Frame(root)
        mic_row.pack(fill="x", padx=10)
        tk.Label(mic_row, text="麥克風：").pack(side="left")
        self._mic_choice = load_mic_setting()  # None=系統預設
        self._mic_devices = []  # [(index, name), ...] 去重後
        self.mic_combo = ttk.Combobox(mic_row, state="readonly", width=52)
        self.mic_combo.pack(side="left", fill="x", expand=True)
        self.mic_combo.bind("<<ComboboxSelected>>", self._on_mic_selected)
        self.mic_label = tk.Label(root, anchor="w", fg="gray",
                                  text="目前使用：查詢中...")
        self.mic_label.pack(fill="x", padx=10)

        # ----- 潤飾設定（存 voice_polish_settings.json）-----
        settings_frame = tk.LabelFrame(
            root, text=f"潤飾設定（voice_polish v{VERSION}）")
        settings_frame.pack(fill="x", padx=10, pady=(4, 2))
        self._setting_combos = {}
        setting_rows = (
            ("punctuation_style", "標點風格", PUNCTUATION_STYLES),
            ("end_punctuation", "句尾標點", END_PUNCTUATION_STYLES),
            ("polish_level", "潤飾程度", POLISH_LEVELS),
        )
        for col, (key, label, options) in enumerate(setting_rows):
            tk.Label(settings_frame, text=label + "：").grid(
                row=0, column=col * 2, padx=(6, 0), pady=4, sticky="e")
            combo = ttk.Combobox(settings_frame, state="readonly",
                                 width=15, values=list(options))
            combo.set(next(name for name, value in options.items()
                           if value == self._polish_settings[key]))
            combo.grid(row=0, column=col * 2 + 1, pady=4, sticky="w")
            combo.bind("<<ComboboxSelected>>",
                       lambda _e, k=key: self._on_setting_changed(k))
            self._setting_combos[key] = combo
        tk.Label(settings_frame, text="上下文句數：").grid(
            row=1, column=0, padx=(6, 0), pady=4, sticky="e")
        self._context_var = tk.IntVar(
            value=self._polish_settings["context_limit"])
        tk.Spinbox(settings_frame, from_=0, to=10, width=5,
                   textvariable=self._context_var,
                   command=self._on_context_changed).grid(
                       row=1, column=1, pady=4, sticky="w")
        self._context_var.trace_add(
            "write", lambda *_a: self._on_context_changed())
        tk.Label(settings_frame, text="（0=不給上下文，改完自動存檔）",
                 fg="gray").grid(row=1, column=2, columnspan=4,
                                 pady=4, sticky="w")
        tk.Button(settings_frame, text="縮到系統匣",
                  command=self.hide_to_tray).grid(
                      row=1, column=6, padx=(12, 4), pady=4, sticky="e")
        tk.Button(settings_frame, text="結束程式",
                  command=self.quit_app).grid(
                      row=1, column=7, padx=(0, 6), pady=4, sticky="e")
        tk.Label(settings_frame, text="空閒卸載（分鐘）：").grid(
            row=2, column=0, padx=(6, 0), pady=4, sticky="e")
        idle_combo = ttk.Combobox(
            settings_frame, state="readonly", width=15,
            values=list(IDLE_UNLOAD_OPTIONS))
        idle_combo.set(next(
            name for name, value in IDLE_UNLOAD_OPTIONS.items()
            if value == self._polish_settings["idle_unload_minutes"]))
        idle_combo.grid(row=2, column=1, pady=4, sticky="w")
        idle_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._on_setting_changed("idle_unload_minutes"))
        self._setting_combos["idle_unload_minutes"] = idle_combo
        tk.Label(settings_frame,
                 text="（0=不卸載；卸載後下次錄音結束自動重載）",
                 fg="gray").grid(row=2, column=2, columnspan=2,
                                 pady=4, sticky="w")
        tk.Label(settings_frame, text="主題：").grid(
            row=2, column=4, padx=(6, 0), pady=4, sticky="e")
        theme_combo = ttk.Combobox(
            settings_frame, state="readonly", width=15,
            values=list(THEME_OPTIONS))
        theme_combo.set(next(
            name for name, value in THEME_OPTIONS.items()
            if value == self._polish_settings["theme"]))
        theme_combo.grid(row=2, column=5, pady=4, sticky="w")
        theme_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._on_setting_changed("theme"))
        self._setting_combos["theme"] = theme_combo
        self._autostart_var = tk.BooleanVar(
            value=self._polish_settings["autostart"])
        tk.Checkbutton(settings_frame, text="開機自啟動",
                       variable=self._autostart_var,
                       command=self._on_autostart_changed).grid(
                           row=2, column=6, columnspan=2,
                           padx=(12, 6), pady=4, sticky="w")
        tk.Label(settings_frame, text="錄音按鍵：").grid(
            row=3, column=0, padx=(6, 0), pady=4, sticky="e")
        ptt_combo = ttk.Combobox(
            settings_frame, state="readonly", width=15,
            values=list(PTT_KEY_OPTIONS))
        ptt_combo.set(next(
            name for name, value in PTT_KEY_OPTIONS.items()
            if value == self._polish_settings["ptt_key"]))
        ptt_combo.grid(row=3, column=1, pady=4, sticky="w")
        ptt_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._on_setting_changed("ptt_key"))
        self._setting_combos["ptt_key"] = ptt_combo
        tk.Label(settings_frame,
                 text="（按住錄音、放開停止；改完即時生效不用重開）",
                 fg="gray").grid(row=3, column=2, columnspan=4,
                                 pady=4, sticky="w")
        self._mic_name = None
        self._refresh_mic_list()
        self._validate_saved_mic()
        self._refresh_mic_label()
        self.root.after(2000, self._mic_poll)

        tk.Label(root, text="對照（原始辨識 → 潤飾結果，一句一對）",
                 anchor="w").pack(fill="x", padx=10)
        self.pairs_view = tk.Text(root, wrap="word")
        self.pairs_view.pack(fill="both", expand=True, padx=10,
                             pady=(0, 10))
        self.pairs_view.tag_config("raw", foreground="gray")
        self.pairs_view.tag_config("polished",
                                   font=("Microsoft JhengHei", 11, "bold"))

        # 錄音圖標：無邊框置頂小視窗，跟隨滑鼠，紅=錄音、橘=處理中，
        # 不搶焦點（WS_EX_NOACTIVATE），放開/完成就隱藏。
        # 上方兩個三角形貓耳，跟 icon 的貓耳麥克風一套，
        # 耳色跟狀態色一致；本體是 Canvas 畫的圓角矩形，
        # 貓耳和圓角以外用透明色，透出桌面。
        self._overlay_bg = "#c0392b"
        self._overlay_text = "● 錄音中"
        self._overlay_size = (120, 48)
        self._overlay_transparent = "#010203"
        self._overlay = tk.Toplevel(root)
        self._overlay.overrideredirect(True)
        self._overlay.attributes("-topmost", True)
        self._overlay.config(bg=self._overlay_transparent)
        try:
            self._overlay.attributes(
                "-transparentcolor", self._overlay_transparent)
        except tk.TclError:
            pass  # 不支援透明色就照常顯示，不影響功能
        self._overlay_canvas = tk.Canvas(
            self._overlay, width=120, height=48,
            bg=self._overlay_transparent,
            highlightthickness=0, borderwidth=0)
        self._overlay_canvas.pack()
        self._draw_overlay()
        self._overlay.withdraw()
        self._overlay_visible = False

        self._apply_theme(self._polish_settings["theme"])
        root.bind("<space>", self._space)
        # 按 X 直接結束程式；只有「縮到系統匣」按鈕才縮系統匣，
        # 最小化按鈕維持一般最小化到工作列（不攔截 <Unmap>）
        root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self._start_ptt_listener()
        self._setup_tray()
        if self._polish_settings["autostart"]:
            # 設定開著就重寫一次登錄，程式搬家/換 python 路徑也跟得上
            try:
                set_autostart(True)
            except Exception:
                pass  # 寫不進去不擋使用，勾選狀態仍以設定檔為準
        if start_hidden:
            # 開機自啟動（--tray）：直接縮系統匣不跳視窗；
            # 系統匣失敗就把視窗叫回來，不要變成找不到的程式
            if self._tray is not None:
                self.hide_to_tray()
            else:
                self.root.deiconify()
        threading.Thread(target=self._preload_whisper, daemon=True).start()
        self.root.after(30000, self._whisper_idle_poll)

    # ----- 系統匣（只有「縮到系統匣」按鈕會縮到右下角）-----
    def _setup_tray(self):
        try:
            self._tray = WindowsTrayIcon(
                on_restore=self.restore_from_tray, on_exit=self.quit_app)
            self._hint_suffix = ("；按 X 直接結束，按「縮到系統匣」"
                                 "才縮到系統匣，點圖示還原")
        except Exception as e:
            self._tray = None
            self._hint_suffix = ("；系統匣啟動失敗（%s），「縮到系統匣」"
                                 "只會一般最小化，按 X 直接結束" % e)
        self._refresh_ptt_hint()

    def hide_to_tray(self):
        if self._quitting:
            return
        if self._tray is None:
            # 沒系統匣就退回一般最小化，不崩潰也不直接結束
            try:
                self.root.iconify()
            except Exception:
                pass
            self.set_status("系統匣不可用，已一般最小化；"
                            "要結束請按 X 或「結束程式」")
            return
        self._hidden_to_tray = True
        self.root.withdraw()  # 隱藏主視窗，工作列就不會顯示
        self.set_status(f"已縮到系統匣（右下角），按住 {self._ptt_label()} "
                        "照常錄音；點系統匣圖示還原")

    def restore_from_tray(self):
        self._hidden_to_tray = False
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.focus_force()
        except Exception:
            pass

    def quit_app(self):
        if self._quitting:
            return
        self._quitting = True
        try:
            if self._ptt_listener is not None:
                self._ptt_listener.stop()
        except Exception:
            pass
        if _keyboard_pkg is not None:
            for hook in self._ptt_keyboard_hooks:
                try:
                    _keyboard_pkg.unhook(hook)
                except Exception:
                    pass
            self._ptt_keyboard_hooks = []
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        try:
            if self._play_stream is not None:
                self._play_stream.stop()
                self._play_stream.close()
        except Exception:
            pass
        if self._tray is not None:
            self._tray.close()
            self._tray = None
        self.root.destroy()

    # ----- 全域按住 PTT 鍵錄音、放開停止（程式不在前景也有效）-----
    def _ptt_label(self):
        return ptt_key_label(self._polish_settings.get("ptt_key"))

    def _refresh_ptt_hint(self):
        """提示文字跟著目前選的 PTT 鍵走（換鍵即時更新）。"""
        label = self._ptt_label()
        if self._ptt_listener_error is not None:
            text = (f"{label} 監聽啟動失敗：{self._ptt_listener_error}；"
                    "先用按鈕/空白鍵")
        elif _pynput_keyboard is None and _keyboard_pkg is None:
            text = (f"{label} 按住錄音未啟用（pynput 載入失敗："
                    f"{_pynput_error}）；請 pip install pynput 再重開，"
                    "目前先用按鈕/空白鍵")
        else:
            text = (f"按住 {label} 錄音、放開停止（全域有效）；"
                    "潤飾中按一下取消用原文，短按兩下刪上一段、"
                    "三下重新潤飾上一句")
        try:
            self.hint.config(text=text + self._hint_suffix)
        except Exception:
            pass

    def _refresh_ptt_button(self):
        """錄音按鈕文字跟著 PTT 鍵走（錄音中不動，停止後自然換）。"""
        if self.recording:
            return
        try:
            state = self.btn.cget("state")
            self.btn.config(
                text=f"開始錄音（按住 {self._ptt_label()}）", state=state)
        except Exception:
            pass

    def _register_keyboard_fallback(self):
        """keyboard 退路：hook 綁特定鍵，換鍵時先拆舊 hook 再掛新的。"""
        for hook in self._ptt_keyboard_hooks:
            try:
                _keyboard_pkg.unhook(hook)
            except Exception:
                try:
                    _keyboard_pkg.unhook_all()
                except Exception:
                    pass
                break
        self._ptt_keyboard_hooks = []
        selected = self._polish_settings.get("ptt_key", "f9")
        name = _PTT_KEYBOARD_NAMES.get(selected, "f9")
        self._ptt_keyboard_hooks.append(_keyboard_pkg.on_press_key(
            name, lambda e, k=selected: self._ptt_press(k),
            suppress=False))
        self._ptt_keyboard_hooks.append(_keyboard_pkg.on_release_key(
            name, lambda e: self._ptt_release(), suppress=False))

    def _start_ptt_listener(self):
        # GUI 執行緒定時收監聽事件（tkinter 不是 thread-safe，
        # 從監聽執行緒直接 root.after 會默默沒反應，就是這次的 bug 之一）
        self.root.after(30, self._poll_ptt_events)
        if _pynput_keyboard is not None:
            def _key_desc(key):
                return "%s vk=%s" % (getattr(key, "name", key),
                                     getattr(key, "vk", None))

            def _on_press(key):
                # 每次事件都讀目前設定，設定區換鍵即時生效不用重開
                selected = self._polish_settings.get("ptt_key", "f9")
                if is_ptt_key(key, selected):
                    self._ptt_events.put(
                        ("debug", "按下 " + _key_desc(key)))
                    self._ptt_press(selected)

            def _on_release(key):
                selected = self._polish_settings.get("ptt_key", "f9")
                # 放開認目前選的鍵，也認這次按下時的那顆，
                # 中途換設定不會卡住放不開
                if (is_ptt_key(key, selected)
                        or (self._ptt_active_key
                            and is_ptt_key(key, self._ptt_active_key))):
                    self._ptt_release()

            try:
                self._ptt_listener = _pynput_keyboard.Listener(
                    on_press=_on_press, on_release=_on_release, daemon=True)
                self._ptt_listener.start()
            except Exception as e:
                self._ptt_listener_error = e
        elif _keyboard_pkg is not None:
            try:
                self._register_keyboard_fallback()
            except Exception as e:
                self._ptt_listener_error = e
        self._refresh_ptt_hint()

    def _poll_ptt_events(self):
        # 例外絕不能殺掉這個輪詢：之前開麥克風失敗的例外從這裡拋出，
        # after 不再排程，PTT 就整個沒反應了。
        try:
            while True:
                kind, payload = self._ptt_events.get_nowait()
                try:
                    if kind == "debug":
                        self.hint.config(text=f"偵測到 {self._ptt_label()} 鍵：" + payload)
                    elif kind == "press":
                        self._ptt_start(payload)
                    elif kind == "release":
                        self._ptt_stop(payload)
                except Exception as e:
                    self._reset_record_state()
                    self.set_status(f"錯誤: {e}")
        except queue.Empty:
            pass
        except Exception:
            pass
        finally:
            self.root.after(30, self._poll_ptt_events)

    def _reset_record_state(self):
        """任何失敗都把狀態復原：不卡 busy/recording、圖標隱藏、
        按鈕恢復，避免整個程式像死了一樣。"""
        self.recording = False
        self.busy = False
        self._ptt_recording = False
        if self.stream is not None:
            try:
                self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self._hide_overlay()
        try:
            self.btn.config(text=f"開始錄音（按住 {self._ptt_label()}）", state="normal")
        except Exception:
            pass

    def _ptt_press(self, key_id=None):
        # 監聽執行緒呼叫；按住時 key repeat 會連續觸發，用旗標擋掉。
        if self._ptt_down:
            return
        self._ptt_down = True
        self._ptt_active_key = key_id or self._polish_settings.get(
            "ptt_key", "f9")
        self._ptt_events.put(("press", time.monotonic()))

    def _ptt_start(self, press_at=None):
        self._ptt_press_at = press_at or time.monotonic()
        if self._tap_count and \
                self._ptt_press_at - self._tap_last_release_at \
                > TAP_GAP_SECONDS:
            self._tap_count = 0  # 間隔太久，連擊重新算
        # 新的一按先取消待執行的雙擊刪除：若這按是第三下，
        # 改走重新潤飾；若是按住錄音，連擊序列作廢不刪。
        self._tap_action_gen += 1
        if self.recording:
            self._ptt_press_kind = None
            return
        if self.busy:
            # 潤飾進行中再按一下PTT：取消等待、放開 PTT 後用辨識原文上字，
            # 這一下不開始錄音；放開後下一次按才錄。
            # 這一下若是短按，也算連擊的第一下（再短按一下就刪原文段）。
            if self._cancel_polish_with_raw():
                self._ptt_press_kind = "cancel"
                self.hint.config(
                    text=f"已取消潤飾；放開 {self._ptt_label()} 後打上原文，"
                         "下一次按住才開始錄音")
            else:
                self._ptt_press_kind = "busy"
                self.hint.config(
                    text=f"{self._ptt_label()} 有偵測到，但上一句已上字/處理中，"
                         "放開後下一次按住才開始錄音")
            return
        self._ptt_press_kind = "record"
        self._ptt_recording = True
        self.start_record()

    # ----- PTT 短按連擊：兩下刪上一段、三下重新潤飾 -----
    def _register_tap(self, release_at):
        """短按放開時登記連擊；兩下等間隔過了才刪（留給第三下），
        三下立刻重新潤飾。"""
        self._tap_count += 1
        self._tap_last_release_at = release_at
        self._tap_action_gen += 1
        gen = self._tap_action_gen
        if self._tap_count == 1:
            self.hint.config(
                text="短按一下（不錄音）：再短按一下刪上一段，"
                     "連按三下重新潤飾上一句；按住才是錄音")
            self.root.after(int(TAP_GAP_SECONDS * 1000),
                            lambda g=gen: self._tap_expire(g))
        elif self._tap_count == 2:
            self.hint.config(
                text="短按兩下：等一下沒第三下就刪掉剛打的那一段")
            self.root.after(int(TAP_GAP_SECONDS * 1000),
                            lambda g=gen: self._tap_double_action(g))
        else:
            self._tap_count = 0
            self._repolish_last()

    def _tap_expire(self, gen):
        if gen == self._tap_action_gen and self._tap_count == 1:
            self._tap_count = 0

    def _tap_double_action(self, gen):
        if gen != self._tap_action_gen or self._tap_count != 2:
            return  # 已有第三下/開始錄音，雙擊刪除作廢
        self._tap_count = 0
        self._delete_last_typed()

    def _reset_taps(self):
        self._tap_count = 0
        self._tap_action_gen += 1

    def _discard_short_recording(self):
        """短按不錄音：丟掉剛開的錄音串流，不送辨識。"""
        self._ptt_recording = False
        self.recording = False
        self.frames = []
        if self.stream is not None:
            try:
                self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self._hide_overlay()
        try:
            self.btn.config(text=f"開始錄音（按住 {self._ptt_label()}）", state="normal")
        except Exception:
            pass
        self.set_status("短按（不錄音）")

    def _last_typed_target_ok(self):
        """刪/重潤前確認游標還在剛打字那個程式，免得退格刪錯地方。"""
        last = self._last_typed
        if not last:
            self.set_status("沒有剛打的那一段可刪/重新潤飾")
            return None
        if not should_auto_paste(True, foreground_pid(), os.getpid()):
            self.set_status("前景是本程式，不刪/不重新潤飾")
            return None
        if last.get("fg_pid") is not None and \
                foreground_pid() != last["fg_pid"]:
            self.set_status("前景程式已換，不刪/不重新潤飾上一段")
            return None
        return last

    def _remove_last_pair(self, text):
        def _remove():
            if self.pairs and self.pairs[-1][1] == text:
                self.pairs = self.pairs[:-1]
                view = self.pairs_view
                view.delete("1.0", "end")
                for i, (r, a) in enumerate(self.pairs):
                    if i:
                        view.insert("end", "\n\n")
                    view.insert("end", "原始：", "raw")
                    view.insert("end", r + "\n", "raw")
                    view.insert("end", "潤飾：")
                    view.insert("end", a, "polished")
                view.see("end")
        self.root.after(0, _remove)

    def _delete_last_typed(self):
        if self._ptt_down:
            # PTT 還按著送退格會變 Alt+Backspace（復原），等放開再刪。
            self.root.after(50, self._delete_last_typed)
            return
        if self.busy or self.recording:
            return
        last = self._last_typed_target_ok()
        if last is None:
            return
        try:
            type_backspaces(last["count"])
        except Exception as e:
            self.set_status(f"刪上一段失敗: {e}")
            return
        with self._job_lock:
            self._last_typed = None
            if self.history and self.history[-1] == last["text"]:
                self.history = self.history[:-1]
        self._remove_last_pair(last["text"])
        self._show_overlay("已刪掉剛打的那一段", "#2e7d32",
                           notice_job_id=-1)
        self.root.after(1200, lambda: self._hide_overlay_notice(-1))
        self.set_status(f"已刪掉剛打的那一段（{last['count']} 字）")

    def _repolish_last(self):
        """連按三下：AI 重新潤飾上一句，成功才刪舊打新；
        失敗（沒網路等）保留舊段不動。"""
        if self.busy or self.recording:
            self.set_status("正在處理上一句，先等它完成再重新潤飾")
            return
        last = self._last_typed_target_ok()
        if last is None:
            return
        settings = self._settings_snapshot()
        job = self._new_job(settings, history=last["history"],
                            kind="repolish", old_text=last["text"])
        self._job_set_raw(job, last["raw"])
        self.busy = True
        try:
            self.btn.config(state="disabled")
        except Exception:
            pass
        self._show_overlay(
            f"● 重新潤飾中（按 {self._ptt_label()} 取消，保留上一段）\n{last['raw']}",
            "#d4820a")
        self.set_status(f"重新潤飾上一句中（按 {self._ptt_label()} 取消）...")
        threading.Thread(target=self._repolish_worker,
                         args=(job, last, settings), daemon=True).start()

    def _repolish_worker(self, job, last, settings):
        try:
            def _on_switch(label):
                if self._job_cancelled(job):
                    return
                self._show_overlay(
                    f"● 重新潤飾中\n{last['raw']}\n切換到 {label} 模型",
                    "#d4820a")
                self.set_status(f"切換到 {label} 模型...")
            old_versions = [v.strip() for v in
                            (last.get("versions") or [last["text"]])]
            answer, used = run_chain(
                build_prompt(last["raw"], last["history"], settings,
                             repolish_prev=old_versions),
                AUTO_CHAIN, ask_provider, read_key,
                notify=lambda m: self._job_status(job, m),
                on_switch=_on_switch,
                # 回任一舊版、或翻譯譯文語言不對，
                # 就切下一家模型重試，不直接放棄。
                reject_fn=lambda a: (
                    a in old_versions
                    or translate_result_wrong_language(last["raw"], a)),
                reject_reason=("回了舊版或譯文語言不對"
                               if is_translate_command(last["raw"])
                               else "回了舊版"))
        except Exception as e:
            if not self._job_cancelled(job):
                if "回了舊版" in str(e):
                    # 鏈內能試的都試了、還是舊版（或混著失敗）才保留。
                    msg = ("重新潤飾各家都回舊版，已保留上一段，"
                           "再連按三下試一次")
                else:
                    first = (str(e).splitlines()[0]
                             if str(e) else "未知錯誤")
                    msg = f"重新潤飾失敗（{first}），保留上一段"
                self._show_overlay(
                    f"{msg}\n{last['text']}",
                    "#2e7d32", notice_job_id=job["id"])
                self.root.after(1800, lambda jid=job["id"]:
                                self._hide_overlay_notice(jid))
                with self._job_lock:
                    job["notice"] = True
                self.set_status(msg)
            self._finish_job(job)
            return
        # 重潤只換字、不再送出：拆掉 <送出> 標記免得打進畫面。
        answer, _submit = split_submit_marker(answer)
        # AI 成功才動畫面：GUI 執行緒刪舊段、打新段，一次完成。
        done = threading.Event()
        def _swap():
            if self._ptt_down:
                # PTT 按著送退格/文字會被當組合鍵吞掉，等放開再換。
                self.root.after(50, _swap)
                return
            try:
                if not self._claim_job_output(job):
                    return  # 已取消，保留舊段
                if self._last_typed_target_ok() is None:
                    return
                if answer.strip() in [v.strip() for v in
                                      (last.get("versions")
                                       or [last["text"]])]:
                    # AI 又回舊版：不刪不打，免得看起來沒反應還亂動。
                    self.set_status(
                        "重新潤飾回了舊版，已保留上一段，再連按三下試一次")
                    return
                type_backspaces(last["count"])
                type_text_unicode(answer)
                with self._job_lock:
                    self._last_typed = {
                        "text": answer, "raw": last["raw"],
                        "versions": (list(last.get("versions")
                                          or [last["text"]])
                                     + [answer]),
                        "settings": settings,
                        "history": list(last["history"]),
                        "fg_pid": last.get("fg_pid"),
                        "count": typed_char_count(answer),
                    }
                    limit = normalize_settings(settings)["context_limit"]
                    hist = list(last["history"]) + [answer]
                    self.history = hist[-limit:] if limit else []
                self.add_pair(last["raw"], answer)
                self.set_status(f"已重新潤飾上一句（{used}）")
            except Exception as e:
                self.set_status(f"重新潤飾上字失敗: {e}")
            finally:
                done.set()
        self.root.after(0, _swap)
        done.wait(timeout=15)  # PTT 按著時 _swap 會等放開，給足時間
        self._finish_job(job)

    def _finish_job(self, job):
        """job 收尾：只有還是目前這句、且沒在錄下一句時才復原 UI；
        取消後才回來的舊 job 不准碰新一句的狀態。"""
        with self._job_lock:
            is_active = self._active_job is job
            if is_active:
                self._active_job = None
            notice = job["notice"]
        if is_active and not self.recording:
            self.busy = False
            def _finish_ui(_notice=notice, _jid=job["id"]):
                if self.recording or self.busy:
                    return
                try:
                    self.btn.config(state="normal")
                except Exception:
                    pass
                if not _notice and \
                        self._overlay_notice_job_id != _jid:
                    self._hide_overlay()
            self.root.after(0, _finish_ui)

    # ----- 每句 job：上字權、取消潤飾、AI 失敗用原文 -----
    def _new_job(self, settings=None, history=None, kind="dictation",
                 old_text=None):
        with self._job_lock:
            self._job_seq += 1
            job = {
                "id": self._job_seq,
                "raw": None,             # whisper 原文（標點照原文）
                "cancelled": False,      # 潤飾中按 PTT 要求取消
                "output_claimed": False, # 已搶到上字權，別人不得再上字
                "notice": False,         # 彈窗有說明文字，別馬上隱藏
                "settings": settings,
                "history": list(history or []),  # 這句之前的上下文
                "kind": kind,            # dictation / repolish
                "old_text": old_text,    # repolish 時已打在畫面上的舊段
            }
            self._active_job = job
            return job

    def _job_set_raw(self, job, raw):
        with self._job_lock:
            job["raw"] = raw

    def _job_cancelled(self, job):
        with self._job_lock:
            return bool(job["cancelled"] or job["output_claimed"])

    def _claim_job_output(self, job):
        """原子搶上字權：同一句只有第一個搶到的人能上字。"""
        with self._job_lock:
            if job["output_claimed"]:
                return False
            job["output_claimed"] = True
            return True

    def _job_status(self, job, text):
        # 已取消/已上字的舊 job 不准再改狀態列，免得蓋掉取消說明
        # 或下一句的狀態。
        if not self._job_cancelled(job):
            self.set_status(text)

    def _deliver_job_result(self, job, raw, answer, status_prefix,
                            notice_text=None, preclaimed=False,
                            record=True, ctrl_vk=None, backspace_count=0, key_vk=None,
                            submit_after=False):
        """上字一次：對照、上下文、打到游標處、狀態/彈窗說明。

        preclaimed=True 表示呼叫端已在 lock 內搶到上字權（取消路徑）。
        回 False 表示已被別人上字（例如取消後 AI 才回來），直接丟棄。
        """
        if not preclaimed and not self._claim_job_output(job):
            return False
        if record:  # 換行指令不記對照/上下文，上一段也保留給雙擊/三擊
            self.add_pair(raw, answer)
            limit = normalize_settings(job.get("settings"))["context_limit"]
            with self._job_lock:
                self.history = ((self.history + [answer])[-limit:]
                                if limit else [])
        if notice_text:
            with self._job_lock:
                job["notice"] = True
            self._show_overlay(notice_text, "#2e7d32",
                               notice_job_id=job["id"])
            self.root.after(1800, lambda jid=job["id"]:
                            self._hide_overlay_notice(jid))
        if threading.current_thread() is not threading.main_thread():
            # AI 剛好在使用者按著PTT（想取消）時回來：等 PTT 放開
            # 才上字，不然 SendInput 會被當 Alt 組合鍵吞掉。
            deadline = time.monotonic() + 15
            while self._ptt_down and time.monotonic() < deadline:
                time.sleep(0.02)
        fg_pid = foreground_pid()
        # ctrl_vk 有值是全選/複製/貼上指令：送組合鍵不打字；
        # backspace_count 有值是刪除指令：送退格；key_vk 有值是
        # 送出指令：送真的 Enter 鍵。其餘（上字權、等 PTT 放開、
        # 前景守衛）走同一條路。
        if key_vk is not None:
            send = lambda: self.send_key_to_cursor(key_vk)
        elif ctrl_vk is not None:
            send = lambda: self.send_ctrl_to_cursor(ctrl_vk)
        elif backspace_count:
            send = lambda: self.send_backspace_to_cursor(backspace_count)
        elif submit_after:
            # 句尾真送出：先打字，打成功才按真的 Enter（VK_RETURN，
            # 附掃描碼，搜尋框/聊天框才認）；打字沒成功就不送。
            def send():
                pasted = self.paste_to_cursor(answer)
                if pasted is True:
                    self.send_key_to_cursor(0x0D)
                return pasted
        else:
            send = lambda: self.paste_to_cursor(answer)
        if threading.current_thread() is threading.main_thread():
            pasted = send()
        else:
            pasted_box = []
            done = threading.Event()
            def _paste():
                pasted_box.append(send())
                done.set()
            self.root.after(0, _paste)
            done.wait(timeout=2)
            pasted = pasted_box[0] if pasted_box else None
        if pasted is True and record:
            # 記住剛打的這一段：短按兩下刪它、三下重新潤飾它。
            with self._job_lock:
                self._last_typed = {
                    "text": answer, "raw": raw,
                    "versions": [answer],
                    "settings": job.get("settings"),
                    "history": list(job.get("history") or []),
                    "fg_pid": fg_pid,
                    "count": typed_char_count(answer),
                }
            self.set_status(f"{status_prefix}，已輸入到游標處")
        elif pasted is True:
            self.set_status(f"{status_prefix}，已送出")
        elif pasted is False:
            self.set_status(
                f"{status_prefix}，前景是本程式，未自動輸入")
        elif pasted == "off":
            self.set_status(f"{status_prefix}（自動輸入已關）")
        else:
            self.set_status(status_prefix)
        return True

    def _cancel_polish_with_raw(self):
        """潤飾中按 PTT：放開後用原文上字，AI 回來後丟棄。

        原文還沒辨識出來（降噪/辨識/音訊直送中）就先記取消，
        辨識一完成 process 會跳過 AI 直接用原文。
        回 True 表示這一下 PTT 已被取消動作吃掉（不開始錄音）。
        """
        with self._job_lock:
            job = self._active_job
            if job is None or job["output_claimed"]:
                return False
            job["cancelled"] = True
            raw = job["raw"]
            if raw:
                job["output_claimed"] = True  # 先搶權，AI 回來只能丟棄
        if job.get("kind") == "repolish":
            # 重新潤飾中取消：舊段還在畫面上，保留不動、不重複上字。
            self.busy = False
            try:
                self.btn.config(text=f"開始錄音（按住 {self._ptt_label()}）",
                                state="normal")
            except Exception:
                pass
            with self._job_lock:
                job["notice"] = True
            self._show_overlay("已取消重新潤飾，保留上一段", "#2e7d32",
                               notice_job_id=job["id"])
            self.root.after(1800, lambda jid=job["id"]:
                            self._hide_overlay_notice(jid))
            self.set_status("已取消重新潤飾，保留上一段")
            return True
        if not raw:
            self._show_overlay("● 處理中\n已取消潤飾，辨識完成後使用原文",
                               "#d4820a")
            self.set_status("已取消潤飾，辨識完成後直接使用原文")
            return True
        # 這句就結束了：busy 先放掉，放開 PTT 後下一次按住可以錄
        # 下一句，不必等 AI 那邊逾時/回來。
        self.busy = False
        try:
            self.btn.config(text=f"開始錄音（按住 {self._ptt_label()}）", state="normal")
        except Exception:
            pass
        if self._ptt_down:
            # PTT 還按著：現在 SendInput 會被當 Alt 組合鍵吞掉，
            # 原文先排隊，放開 PTT 的瞬間才打（_ptt_stop/輪詢 flush）。
            self._pending_cancel_delivery = (job, raw)
            self._show_overlay(
                f"已取消潤飾，放開 {self._ptt_label()} 後打上原文\n{raw}", "#d4820a")
            self.set_status(f"已取消潤飾，放開 {self._ptt_label()} 後打上原文")
            self._schedule_pending_cancel_delivery()
        else:
            # 極短按：press 事件處理時 PTT 已放開，直接上字。
            self._deliver_job_result(
                job, raw, raw, "已取消潤飾，使用辨識原文",
                notice_text=f"已取消潤飾，使用原文\n{raw}",
                preclaimed=True)
        return True

    def _schedule_pending_cancel_delivery(self):
        if self._pending_delivery_scheduled:
            return
        self._pending_delivery_scheduled = True
        self.root.after(50, self._flush_pending_cancel_delivery)

    def _flush_pending_cancel_delivery(self):
        """PTT 放開後把取消排隊的原文打出去（只在 GUI 執行緒呼叫）。"""
        self._pending_delivery_scheduled = False
        pending = self._pending_cancel_delivery
        if pending is None:
            return
        if self._ptt_down:
            # 又按住了（例如馬上錄下一句/連擊第二下）：繼續等放開，
            # 原文順序仍在下一句之前，不會被吞也不會插隊。
            self._schedule_pending_cancel_delivery()
            return
        self._pending_cancel_delivery = None
        job, raw = pending
        self._deliver_job_result(
            job, raw, raw, "已取消潤飾，使用辨識原文",
            notice_text=f"已取消潤飾，使用原文\n{raw}",
            preclaimed=True)

    def _hide_overlay_notice(self, job_id):
        # 說明彈窗時間到才隱藏；已被下一句錄音/處理彈窗取代就不動。
        if self._overlay_notice_job_id != job_id:
            return
        if self.recording or self.busy:
            return
        self._overlay_notice_job_id = None
        self._hide_overlay()

    def _ptt_release(self):
        if not self._ptt_down:
            return
        self._ptt_down = False
        self._ptt_active_key = None
        self._ptt_events.put(("release", time.monotonic()))

    def _ptt_stop(self, release_at=None):
        release_at = release_at or time.monotonic()
        kind = self._ptt_press_kind
        self._ptt_press_kind = None
        # PTT 已放開：取消排隊的原文先打出去，再處理連擊/錄音結束，
        # 這樣短按第二下刪的正是剛打上的原文段。
        self._flush_pending_cancel_delivery()
        held = release_at - (self._ptt_press_at or release_at)
        short = held <= TAP_MAX_SECONDS
        if kind == "record":
            if short:
                # 短按連擊手勢，不錄音、不送辨識
                self._discard_short_recording()
                self._register_tap(release_at)
            else:
                self._reset_taps()  # 按住錄音，連擊序列作廢
                if self._ptt_recording and self.recording:
                    self._ptt_recording = False
                    self.stop_record()
                else:
                    self._ptt_recording = False
        elif kind == "cancel":
            # 取消那一下若是短按，算連擊第一下；
            # 原文還沒出來、還在忙就不算，免得跟辨識完成打架。
            if short and not self.busy:
                self._register_tap(release_at)
            elif not short:
                self._reset_taps()
        elif kind == "busy":
            if not short:
                self._reset_taps()
        # kind None（按鈕錄音中按 PTT 等）不做事，
        # 只停PTT 自己開始的錄音；按鈕開始的不受影響。

    # ----- 錄音圖標（跟隨滑鼠）-----
    def _cursor_pos(self):
        try:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return pt.x, pt.y
        except Exception:
            return self.root.winfo_pointerxy()

    def _draw_overlay(self):
        """畫圓角彈窗：上方貓耳、圓角本體、狀態/原文文字。

        先量文字換行後的尺寸，再依尺寸畫；四角和貓耳以外
        保持透明色，桌面會透出來。
        """
        canvas = self._overlay_canvas
        font = ("Microsoft JhengHei", 11, "bold")
        canvas.delete("all")
        probe = canvas.create_text(
            8, 20, text=self._overlay_text, anchor="nw", width=420,
            font=font, justify="left")
        bbox = canvas.bbox(probe) or (8, 20, 80, 40)
        text_width = bbox[2] - bbox[0]
        width = int(max(96, min(436, text_width + 16)))
        height = int(max(48, bbox[3] + 5))
        self._overlay_size = (width, height)
        canvas.config(width=width, height=height)
        canvas.delete("all")

        # 圓角本體（上緣留給貓耳，半徑 12）
        canvas.create_polygon(
            *rounded_rectangle_points(0, 17, width - 1, height - 1, 12),
            fill=self._overlay_bg, outline=self._overlay_bg)
        # 左耳、右耳（貼齊彈窗上緣，耳尖朝上，內耳粉色）
        for x0 in (8, width - 32):
            canvas.create_polygon(
                x0, 18, x0 + 8, 1, x0 + 24, 18,
                fill=self._overlay_bg, outline=self._overlay_bg)
            canvas.create_polygon(
                x0 + 7, 18, x0 + 10, 8, x0 + 17, 18,
                fill="#f4a7b9", outline="#f4a7b9")
        canvas.create_text(
            8, 20, text=self._overlay_text, anchor="nw", width=420,
            fill="white", font=font, justify="left")
        return width, height

    def _show_overlay(self, text, bg, notice_job_id=None):
        def _show():
            self._overlay_notice_job_id = notice_job_id
            self._overlay_bg = bg
            self._overlay_text = text
            self._overlay.config(bg=self._overlay_transparent)
            width, height = self._draw_overlay()
            x, y = self._cursor_pos()
            self._overlay.geometry(
                f"{width}x{height}+{x + 18}+{y + 18}")
            if not self._overlay_visible:
                self._overlay.deiconify()
                self._overlay_visible = True
                try:  # 不搶焦點、不進工作列
                    hwnd = ctypes.windll.user32.GetParent(
                        self._overlay.winfo_id())
                    GWL_EXSTYLE, WS_EX_NOACTIVATE = -20, 0x08000000
                    WS_EX_TOOLWINDOW = 0x00000080
                    style = ctypes.windll.user32.GetWindowLongW(
                        hwnd, GWL_EXSTYLE)
                    ctypes.windll.user32.SetWindowLongW(
                        hwnd, GWL_EXSTYLE,
                        style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
                except Exception:
                    pass
                self.root.after(50, self._follow_cursor)
        self.root.after(0, _show)

    def _follow_cursor(self):
        if not self._overlay_visible:
            return
        x, y = self._cursor_pos()
        self._overlay.geometry(f"+{x + 18}+{y + 18}")
        self.root.after(50, self._follow_cursor)

    def _hide_overlay(self):
        def _hide():
            self._overlay_visible = False
            self._overlay.withdraw()
        self.root.after(0, _hide)

    # ----- 小工具（工作執行緒用 after 回 GUI 執行緒）-----
    def set_status(self, text):
        self.root.after(0, lambda: self.status.config(text=text))

    def set_text(self, widget, text):
        def _set():
            widget.delete("1.0", "end")
            widget.insert("1.0", text)
        self.root.after(0, _set)

    def add_pair(self, raw, polished):
        """加一對（原始, 潤飾）並重繪對照區：原始灰字、潤飾粗體，
        一眼看出 AI 改了什麼。"""
        def _add():
            self.pairs = (self.pairs + [(raw, polished)])[-PAIR_LIMIT:]
            view = self.pairs_view
            view.delete("1.0", "end")
            for i, (r, a) in enumerate(self.pairs):
                if i:
                    view.insert("end", "\n\n")
                view.insert("end", "原始：", "raw")
                view.insert("end", r + "\n", "raw")
                view.insert("end", "潤飾：")
                view.insert("end", a, "polished")
            view.see("end")
        self.root.after(0, _add)

    def _space(self, event):
        # 焦點在文字區時空白鍵是打字，不觸發錄音
        if isinstance(event.widget, tk.Text):
            return
        self.toggle()
        return "break"

    def _copy(self, text, label):
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.set_status(f"已複製{label}到剪貼簿")

    def copy_result(self):
        self._copy(format_results(self.pairs), "結果")

    def copy_pairs(self):
        self._copy(format_pairs(self.pairs), "對照")

    def paste_to_cursor(self, text):
        """潤飾完用 SendInput 逐字打進前景程式游標處，
        完全不碰剪貼簿。前景是自己視窗就不輸入。"""
        if not self.auto_paste.get():
            return "off"
        if not should_auto_paste(True, foreground_pid(), os.getpid()):
            return False
        try:
            type_text_unicode(text)
        except Exception:
            return False
        return True

    def send_ctrl_to_cursor(self, vk):
        """全選/複製/貼上指令：SendInput 送 Ctrl+vk 到前景程式。
        守衛同 paste_to_cursor（自動輸入關/前景是自己就不送）。"""
        if not self.auto_paste.get():
            return "off"
        if not should_auto_paste(True, foreground_pid(), os.getpid()):
            return False
        try:
            send_ctrl_key(vk)
        except Exception:
            return False
        return True

    def send_backspace_to_cursor(self, count):
        """刪除指令：SendInput 送 count 次退格到前景程式。
        守衛同 paste_to_cursor（自動輸入關/前景是自己就不送）。"""
        if not self.auto_paste.get():
            return "off"
        if not should_auto_paste(True, foreground_pid(), os.getpid()):
            return False
        try:
            type_backspaces(count)
        except Exception:
            return False
        return True

    def send_key_to_cursor(self, vk):
        """送出指令：SendInput 送真的 Enter 鍵（VK_RETURN 按下+放開）
        到前景程式。守衛同 paste_to_cursor（自動輸入關/前景是自己
        就不送）。"""
        if not self.auto_paste.get():
            return "off"
        if not should_auto_paste(True, foreground_pid(), os.getpid()):
            return False
        try:
            send_key(vk)
        except Exception:
            return False
        return True

    def _deliver_edit_command(self, job, raw, cmd):
        """編輯指令送出：標點/空格打字元，全選/複製/貼上送組合鍵，
        刪除送退格，送出送真的 Enter 鍵；不記對照/上下文，
        上一段保留給雙擊刪、三下重潤。"""
        word, action = cmd
        if isinstance(action, tuple) and action[0] == "key":
            self._deliver_job_result(
                job, raw, "", f"{word}指令",
                notice_text=f"檢測到{word}指令",
                record=False, key_vk=action[1])
        elif isinstance(action, tuple) and action[0] == "backspace":
            self._deliver_job_result(
                job, raw, "", f"{word}指令",
                notice_text=f"檢測到{word}指令",
                record=False, backspace_count=action[1])
        elif isinstance(action, tuple):
            self._deliver_job_result(
                job, raw, "", f"{word}指令",
                notice_text=f"檢測到{word}指令",
                record=False, ctrl_vk=action[1])
        else:
            self._deliver_job_result(
                job, raw, action, f"{word}指令",
                notice_text=f"檢測到{word}指令，已打上",
                record=False)

    def _apply_theme(self, theme):
        """深/淺色套到全部元件：背景、文字、按鈕、下拉、輸入框、對照區。

        彈窗保留紅=錄音、橘=處理中的狀態色（白字），兩種主題都清楚。
        """
        c = THEMES.get(theme, THEMES["dark"])
        self.root.config(bg=c["bg"])
        # ttk 下拉選單（含展開清單）
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")  # clam 才吃自訂顏色
        except tk.TclError:
            pass
        style.configure(
            "TCombobox", fieldbackground=c["input"], background=c["surface"],
            foreground=c["text"], arrowcolor=c["text"],
            bordercolor=c["border"], lightcolor=c["border"],
            darkcolor=c["border"], selectbackground=c["select_bg"],
            selectforeground=c["select_fg"])
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", c["input"])],
            foreground=[("readonly", c["text"]),
                        ("disabled", c["disabled"])],
            background=[("readonly", c["surface"]),
                        ("active", c["active"])])
        self.root.option_add("*TCombobox*Listbox.background", c["input"])
        self.root.option_add("*TCombobox*Listbox.foreground", c["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground",
                             c["select_bg"])
        self.root.option_add("*TCombobox*Listbox.selectForeground",
                             c["select_fg"])

        def walk(widget):
            for child in widget.winfo_children():
                walk(child)
                cls = child.winfo_class()
                try:
                    if cls in ("Frame", "Labelframe"):
                        child.config(bg=c["bg"])
                        if cls == "Labelframe":
                            child.config(fg=c["text"])
                    elif cls == "Label":
                        if not hasattr(child, "_vp_muted"):
                            child._vp_muted = child.cget("fg") == "gray"
                        child.config(
                            bg=c["bg"],
                            fg=c["muted"] if child._vp_muted else c["text"])
                    elif cls == "Button":
                        child.config(
                            bg=c["surface"], fg=c["text"],
                            activebackground=c["active"],
                            activeforeground=c["text"],
                            disabledforeground=c["disabled"],
                            highlightbackground=c["bg"],
                            relief="flat", borderwidth=1)
                    elif cls == "Checkbutton":
                        child.config(
                            bg=c["bg"], fg=c["text"],
                            activebackground=c["bg"],
                            activeforeground=c["text"],
                            selectcolor=c["surface"],
                            highlightbackground=c["bg"])
                    elif cls == "Spinbox":
                        child.config(
                            bg=c["input"], fg=c["text"],
                            insertbackground=c["text"],
                            buttonbackground=c["surface"],
                            readonlybackground=c["input"],
                            highlightbackground=c["bg"])
                    elif cls == "Text":
                        child.config(
                            bg=c["input"], fg=c["text"],
                            insertbackground=c["text"],
                            selectbackground=c["select_bg"],
                            selectforeground=c["select_fg"],
                            highlightbackground=c["bg"])
                except tk.TclError:
                    pass

        walk(self.root)
        self.pairs_view.tag_config("raw", foreground=c["muted"])
        self.pairs_view.tag_config("polished", foreground=c["text"])

    def _on_setting_changed(self, key):
        options = {"punctuation_style": PUNCTUATION_STYLES,
                   "end_punctuation": END_PUNCTUATION_STYLES,
                   "polish_level": POLISH_LEVELS,
                   "idle_unload_minutes": IDLE_UNLOAD_OPTIONS,
                   "theme": THEME_OPTIONS,
                   "ptt_key": PTT_KEY_OPTIONS}[key]
        value = options.get(self._setting_combos[key].get())
        if value is not None:
            self._polish_settings[key] = value
            save_polish_settings(self._polish_settings)
            self.set_status("設定已存檔，下一句生效")
            if key == "theme":
                self._apply_theme(value)
                self.set_status("主題已切換並存檔")
            if key == "idle_unload_minutes":
                # 若模型早就空閒超過新設定，馬上檢查，不用再等輪詢。
                self._check_whisper_idle()
            if key == "ptt_key":
                # pynput 每次事件讀設定，本來就即時生效；
                # keyboard 退路的 hook 綁特定鍵，要重掛。
                self._tap_count = 0
                if _pynput_keyboard is None and _keyboard_pkg is not None:
                    try:
                        self._register_keyboard_fallback()
                        self._ptt_listener_error = None
                    except Exception as e:
                        self._ptt_listener_error = e
                self._refresh_ptt_hint()
                self._refresh_ptt_button()
                self.set_status(
                    f"錄音按鍵已改為 {self._ptt_label()}，即時生效")

    def _on_context_changed(self):
        try:
            value = int(self._context_var.get())
        except (tk.TclError, ValueError):
            return
        value = max(0, min(10, value))
        if value != self._polish_settings["context_limit"]:
            self._polish_settings["context_limit"] = value
            save_polish_settings(self._polish_settings)
            self.history = self.history[-value:] if value else []
            self.set_status("設定已存檔，下一句生效")

    def _on_autostart_changed(self):
        enabled = bool(self._autostart_var.get())
        try:
            set_autostart(enabled)
        except Exception as e:
            # 登錄寫不進去就把勾選還原，不要假裝設定成功
            self._autostart_var.set(not enabled)
            self.set_status("開機自啟動設定失敗：%s" % e)
            return
        self._polish_settings["autostart"] = enabled
        save_polish_settings(self._polish_settings)
        if enabled:
            self.set_status("已開啟開機自啟動：下次登入 Windows 會自動"
                            f"啟動並縮到系統匣，按住 {self._ptt_label()} 就能用")
        else:
            self.set_status("已取消開機自啟動")

    def _on_toggle_changed(self, key, var):
        # 自動輸入/音訊直送/降噪勾選即存檔，重開記住
        self._polish_settings[key] = bool(var.get())
        save_polish_settings(self._polish_settings)
        self.set_status("設定已存檔，下一句生效")

    def _settings_snapshot(self):
        return dict(self._polish_settings)

    def clear(self):
        self.pairs_view.delete("1.0", "end")
        self.pairs = []
        self.history = []
        self.set_status("已清空")

    def open_keys(self):
        path = ensure_keys_json()
        try:
            os.startfile(path)  # Windows 預設編輯器
        except (AttributeError, OSError):
            self.set_status(f"keys.json 在：{path}")

    # ----- whisper 載入 / 空閒卸載 -----
    def _ensure_whisper(self, show_overlay=False):
        """確保 whisper 已載入並回傳模型；已卸載就自動重載。

        載入在呼叫端執行緒（預載或 process）做，錄音 audio 由呼叫端
        持有，不會因為重載遺失。鎖同時保護載入、辨識與卸載，
        避免卸載跟 transcribe 同時碰模型。"""
        with self._whisper_lock:
            if self.whisper is not None:
                return self.whisper
            self._whisper_loading = True
            self._whisper_ready.clear()
            if show_overlay:
                self._show_overlay(
                    "● 處理中\n載入 whisper 模型中...", "#d4820a")
            self.set_status("載入 whisper 模型中...")
            try:
                from faster_whisper import WhisperModel
                self.whisper = WhisperModel(
                    WHISPER_MODEL, device="cuda", compute_type="float16")
                self._whisper_error = None
                self._whisper_last_used = time.monotonic()
                self.set_status("就緒（whisper 已載入）")
                return self.whisper
            except Exception as e:
                self.whisper = None
                self._whisper_error = e
                self.set_status(f"whisper 載入失敗: {e}")
                raise RuntimeError(f"whisper 載入失敗: {e}") from e
            finally:
                self._whisper_loading = False
                self._whisper_ready.set()

    def _preload_whisper(self):
        try:
            self._ensure_whisper()
        except Exception:
            pass  # 狀態列已顯示原因；下次辨識會再試載入

    def _check_whisper_idle(self):
        """空閒超過設定分鐘就卸載 whisper，釋放 RAM/VRAM。"""
        idle_minutes = self._polish_settings.get(
            "idle_unload_minutes", 0)
        if not should_unload_whisper(
                time.monotonic(), self._whisper_last_used, idle_minutes,
                loaded=self.whisper is not None, busy=self.busy,
                recording=self.recording, loading=self._whisper_loading):
            return False
        # GUI 執行緒執行：錄音/處理狀態不會在檢查與卸載之間被改掉；
        # 再用 lock 擋住 process 執行緒正在 transcribe 的情況。
        if not self._whisper_lock.acquire(blocking=False):
            return False
        try:
            # 拿到鎖後再驗一次，避免剛辨識完 last_used 已更新還誤卸。
            if not should_unload_whisper(
                    time.monotonic(), self._whisper_last_used,
                    idle_minutes, loaded=self.whisper is not None,
                    busy=self.busy, recording=self.recording,
                    loading=self._whisper_loading):
                return False
            model, self.whisper = self.whisper, None
            self._whisper_ready.clear()
            del model
        finally:
            self._whisper_lock.release()
        gc.collect()
        self.set_status(
            f"whisper 已卸載（空閒 {idle_minutes} 分鐘），"
            "下次錄音結束會自動重載")
        return True

    def _whisper_idle_poll(self):
        try:
            if not self._quitting:
                self._check_whisper_idle()
        except Exception:
            pass  # 輪詢出錯不能拖垮主程式
        finally:
            if not self._quitting:
                self.root.after(30000, self._whisper_idle_poll)

    # ----- 麥克風選擇 -----
    def _default_mic_name(self):
        try:
            idx = sd.default.device[0]
            if idx is None or idx < 0:
                return None
            return sd.query_devices(idx)["name"]
        except Exception:
            try:
                return sd.query_devices(kind="input")["name"]
            except Exception:
                return None

    def _refresh_mic_list(self):
        """更新下拉清單（裝置插拔時）；保留目前選擇，
        選的裝置暫時不見也留著，插回來自動再用。"""
        self._mic_devices = list_input_devices()
        names = [name for _, name in self._mic_devices]
        values = [SYSTEM_DEFAULT_MIC] + names
        if self._mic_choice and self._mic_choice not in values:
            values.append(self._mic_choice)
        if list(self.mic_combo["values"]) != values:
            self.mic_combo["values"] = values
        want = self._mic_choice or SYSTEM_DEFAULT_MIC
        if self.mic_combo.get() != want:
            self.mic_combo.set(want)

    def _on_mic_selected(self, event=None):
        picked = self.mic_combo.get()
        self._mic_choice = None if picked == SYSTEM_DEFAULT_MIC else picked
        save_mic_setting(self._mic_choice)
        self._mic_name = None  # 強制重繪目前使用
        name = self._refresh_mic_label()
        self.set_status(f"麥克風已切換：{name}（已記住，下次啟動沿用）")

    def _resolve_mic(self):
        """回 (device_index 或 None, 顯示名)。選了指定裝置就找它的 index，
        找不到（被拔掉）退回系統預設並在顯示名註明。"""
        self._mic_devices = list_input_devices()
        if self._mic_choice:
            for idx, name in self._mic_devices:
                if name == self._mic_choice:
                    return idx, name
            default = self._default_mic_name() or "找不到輸入裝置"
            return None, f"{default}（選的「{self._mic_choice}」未連接，暫用系統預設）"
        return None, self._default_mic_name() or "找不到輸入裝置"

    def _refresh_mic_label(self):
        _, name = self._resolve_mic()
        if name != self._mic_name:
            self._mic_name = name
            self.mic_label.config(text=f"目前使用：{name}")
        return name

    def _mic_poll(self):
        # 裝置插拔/切換預設時更新清單與顯示（錄音中不打擾）；
        # 例外不能殺掉輪詢，finally 一律重新排程。
        try:
            if not self.recording:
                self._refresh_mic_list()
                self._refresh_mic_label()
        except Exception:
            pass
        finally:
            self.root.after(2000, self._mic_poll)

    def _validate_saved_mic(self):
        """啟動驗證存的麥克風：裝置在清單裡但開不起來（壞裝置）
        就清掉設定改用系統預設，免得每次重開都卡在壞裝置上。
        裝置只是沒插（不在清單）保留設定，暫用預設、插回再用。"""
        if not self._mic_choice:
            return
        for idx, name in self._mic_devices:
            if name == self._mic_choice:
                if not mic_openable(idx):
                    bad = self._mic_choice
                    self._mic_choice = None
                    save_mic_setting(None)
                    self._refresh_mic_list()
                    self.set_status(
                        f"存的麥克風「{bad}」開不起來，已清掉改用系統預設")
                return

    # ----- 錄音 -----
    def toggle(self):
        if self.busy:
            return
        try:
            if self.recording:
                self.stop_record()
            else:
                self.start_record()
        except Exception as e:
            self._reset_record_state()
            self.set_status(f"錯誤: {e}")

    # ----- 播放上一段錄音（檢查是不是錄音本身的問題）-----
    def toggle_play(self):
        if self.playing:
            self._stop_playback()
            self.set_status("已停止播放")
            return
        if self.recording:
            self.set_status(f"錄音中不能播放，先放開 {self._ptt_label()}")
            return
        if self.last_audio is None or len(self.last_audio) == 0:
            self.set_status("還沒有錄音可以播放（先講一句再按）")
            return
        device, out_name, native = default_output_info()
        # 依序試：預設輸出原生率 -> 48000 -> 44100 -> 系統預設 48000。
        # 不再 sd.play(audio, 16000)：WASAPI 輸出不吃 16000 會默默無聲，
        # sd.play/sd.stop/sd.wait 的全域串流也會跟錄音串流互相干擾。
        candidates = []
        for cand in ((device, native), (device, 48000),
                     (device, 44100), (None, 48000), (None, 44100)):
            if cand not in candidates:
                candidates.append(cand)
        last_error = None
        for dev, rate in candidates:
            data, peak = prepare_playback_audio(self.last_audio, rate)
            pos = [0]
            gen = self._play_gen + 1

            def _callback(outdata, frames, time_info, status,
                          data=data, pos=pos):
                chunk = data[pos[0]:pos[0] + frames]
                outdata[:len(chunk), 0] = chunk
                if len(chunk) < frames:
                    outdata[len(chunk):, 0] = 0
                    pos[0] += len(chunk)
                    raise sd.CallbackStop
                pos[0] += frames

            def _finished(gen=gen):
                # PortAudio 執行緒呼叫，不能直接碰 tkinter
                self.root.after(0, lambda: self._playback_done(gen))

            stream = None
            try:
                stream = sd.OutputStream(
                    samplerate=rate, channels=1, dtype="float32",
                    device=dev, callback=_callback,
                    finished_callback=_finished)
                stream.start()
            except Exception as e:
                last_error = e
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                continue
            self._play_gen = gen
            self._play_stream = stream
            self.playing = True
            self.play_btn.config(text="停止播放")
            seconds = len(self.last_audio) / SAMPLE_RATE
            note = "（錄音音量很小，已放大）" if 0 < peak < 3000 else ""
            if peak == 0:
                note = "（這段錄音完全沒聲音，麥克風可能沒收到音）"
            kind = "降噪後" if self.last_audio_denoised else "原始"
            self.set_status(
                f"播放上一段錄音中（{kind}，輸出：{out_name}，"
                f"{seconds:.1f} 秒）{note}")
            return
        self.playing = False
        self._play_stream = None
        self.play_btn.config(text="播放上一段錄音")
        self.set_status(
            f"播放失敗（輸出：{out_name}）: {last_error}；"
            "檢查 Windows 預設輸出裝置是不是你要聽的那個")

    def _playback_done(self, gen):
        if gen != self._play_gen or not self.playing:
            return  # 舊串流/已被停止的完成回呼，忽略
        self.playing = False
        stream, self._play_stream = self._play_stream, None
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        self.play_btn.config(text="播放上一段錄音")
        self.set_status("播放完成")

    def _stop_playback(self):
        self._play_gen += 1  # 讓這次播放的完成回呼失效
        stream, self._play_stream = self._play_stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self.playing = False
        self.play_btn.config(text="播放上一段錄音")

    def _open_input_stream(self, device):
        """開錄音串流，回 (stream, 實際取樣率)。先試 16000，
        裝置不支援（藍牙 WASAPI 常見）改用原生取樣率，之後重取樣。
        都開不起來就 raise，呼叫端退回系統預設。"""
        rates = [SAMPLE_RATE]
        native = device_default_rate(device)
        if native != SAMPLE_RATE:
            rates.append(native)
        last_error = None
        for rate in rates:
            stream = None
            try:
                stream = sd.InputStream(samplerate=rate, channels=1,
                                        dtype="int16", device=device,
                                        callback=self._on_audio)
                stream.start()
                return stream, rate
            except Exception as e:
                last_error = e
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        raise last_error

    def start_record(self):
        if self.playing:
            self._stop_playback()
        # 不再每次錄音前 sd._terminate/_initialize：反覆重啟 PortAudio
        # 會弄壞既有串流/播放，也可能是卡死來源。裝置清單靠輪詢更新，
        # 只有開流全失敗時才重啟一次 PortAudio 再試預設裝置。
        self._refresh_mic_list()
        device, mic = self._resolve_mic()
        self.frames = []
        note = None
        try:
            self.stream, self._record_rate = \
                self._open_input_stream(device)
        except Exception as e:
            if device is None:
                self._reset_record_state()
                self.set_status(f"麥克風開不起來: {e}")
                return
            # 選的裝置開不起來：清掉壞設定，自動退回系統預設重試，
            # 不要卡住、不要讓重開也一直壞。
            bad = self._mic_choice or mic
            self._mic_choice = None
            save_mic_setting(None)
            self._refresh_mic_list()
            try:
                self.stream, self._record_rate = \
                    self._open_input_stream(None)
                mic = self._default_mic_name() or "系統預設"
                note = f"「{bad}」開不起來，已退回系統預設（{mic}）錄音中..."
            except Exception:
                # 連預設都開不起來：重啟 PortAudio 一次再試，
                # 還不行就復原狀態顯示錯誤，不卡 busy。
                try:
                    if not self.playing:
                        sd._terminate()
                        sd._initialize()
                    self.stream, self._record_rate = \
                        self._open_input_stream(None)
                    mic = self._default_mic_name() or "系統預設"
                except Exception as e2:
                    self._reset_record_state()
                    self.set_status(f"麥克風開不起來: {e2}")
                    return
        self._mic_name = mic
        self.mic_label.config(text=f"目前使用：{mic}")
        self.recording = True
        self._show_overlay("● 錄音中", "#c0392b")
        self.btn.config(text=f"停止錄音（放開 {self._ptt_label()}）")
        self.set_status(note or
                        f"錄音中（{mic}）... 講完放開 {self._ptt_label()}（或按停止）")

    def _on_audio(self, indata, frames, time_info, status):
        self.frames.append(indata.copy())

    def stop_record(self):
        try:
            if self.stream is not None:
                try:
                    self.stream.stop()
                except Exception:
                    pass
                try:
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
            self.recording = False
            self.busy = True
            self._show_overlay("● 處理中", "#d4820a")
            self.btn.config(text=f"開始錄音（按住 {self._ptt_label()}）", state="disabled")
            audio = np.concatenate(self.frames).flatten() if self.frames \
                else np.zeros(0, dtype="int16")
            self.frames = []
            # 原生取樣率錄的先重取樣成 16000，whisper/播放都吃這個率
            audio = resample_to_16k(audio, self._record_rate)
            if len(audio) > 0:
                self.last_audio = audio.copy()
                self.last_audio_denoised = False
                self.play_btn.config(state="normal")
            gc.collect()
            settings = self._settings_snapshot()
            history = list(self.history)
            job = self._new_job(settings, history=history)
            threading.Thread(
                target=self.process,
                args=(audio, self.denoise.get(), self.audio_direct.get(),
                      settings, history, job),
                daemon=True).start()
        except Exception as e:
            self._reset_record_state()
            self.set_status(f"錯誤: {e}")

    def _set_last_audio(self, audio, denoised):
        """播放按鈕播實際送出的版本：降噪開時是降噪後，關時是原始。"""
        self.last_audio = audio.copy()
        self.last_audio_denoised = denoised
        self.play_btn.config(state="normal")

    # ----- 辨識 + 潤飾 -----
    def process(self, audio, denoise_enabled=True,
                audio_direct=False, settings=None, history=None,
                job=None):
        if job is None:
            job = self._new_job(settings)
        raw = None
        try:
            if denoise_enabled and len(audio) >= 1024:
                self._job_status(job, "降噪中...")
                try:
                    audio = denoise_audio(audio)
                except Exception:
                    denoise_enabled = False  # 降噪失敗就用原始錄音，不中斷
            # 降噪後把小聲錄音放大到目標音量再解析（靜音不放大雜音）。
            try:
                audio = normalize_gain_audio(audio)
            except Exception:
                pass  # 正規化失敗就用原音量，不中斷
            self.root.after(
                0, lambda a=audio, d=denoise_enabled:
                self._set_last_audio(a, d))
            answer = used = None
            if audio_direct:
                # 音訊直送：wav 直接給 Gemini 聽寫+潤飾，跳過 whisper；
                # 失敗/額度滿自動退回原本 whisper+潤飾鏈。
                try:
                    if len(audio) < SAMPLE_RATE // 3:
                        raise RuntimeError("錄音太短")
                    key = read_key("gemini_key.txt")
                    if not key:
                        raise RuntimeError("沒有 Gemini key")
                    self._job_status(job, "音訊直送 Gemini 中...")
                    answer = ask_gemini_audio(
                        audio, build_audio_prompt(history or [], settings), key)
                    if self._job_cancelled(job):
                        # 直送中按了PTT 取消：丟棄直送結果，
                        # 改走 whisper 拿原文直接上字。
                        raise RuntimeError("已取消潤飾")
                    raw = "（音訊直送）"
                    used = "Gemini 3.5 Flash-Lite（音訊直送）"
                except Exception as e:
                    cancelled = self._job_cancelled(job)
                    answer = used = raw = None
                    if not cancelled:
                        self._show_overlay(
                            "● 處理中\n切換到 whisper 辨識+潤飾模型",
                            "#d4820a")
                        self.set_status(
                            f"音訊直送失敗（{e}），退回 whisper+潤飾...")
            if answer is None:
                # 模型若已空閒卸載，在這裡自動重載；audio 還在手上，
                # 彈窗顯示載入中，錄音不會丟。
                self._ensure_whisper(show_overlay=True)
                self._job_status(job, "辨識中...")
                with self._whisper_lock:
                    model = self.whisper
                    if model is None:  # 理論上不會發生，保險再載一次
                        raise RuntimeError("whisper 模型未載入")
                    # 語言只可能是中文或英文：長錄音自動偵測若猜成
                    # 韓文等其他語言，強制中文重辨（transcribe_zh_en）。
                    # generator 在鎖內消費完，空閒卸載才不會同時碰模型。
                    recognized, _retried = transcribe_zh_en(
                        model, audio.astype(np.float32) / 32768.0,
                        len(audio))
                    self._whisper_last_used = time.monotonic()
                raw = strip_hint_leak(dedupe_repeated(recognized))
                if not raw:
                    self._job_status(job, "沒聽到聲音")
                    return
                self._job_set_raw(job, raw)
                if is_newline_command(raw):
                    # 只說「換行」：直接送 Enter，不送 AI、不打字，
                    # 也不記對照/上下文（answer 的 \n 會轉 VK_RETURN）。
                    self._deliver_job_result(
                        job, raw, "\n", "換行指令",
                        notice_text="檢測到換行指令，已換行",
                        record=False)
                    return
                cmd = edit_command(raw)
                if cmd:
                    # 只說句號/空格/全選等指令詞：直接執行，不送 AI。
                    self._deliver_edit_command(job, raw, cmd)
                    return
                # 辨識完成前就按了PTT 取消：跳過 AI，原文直接上字
                # （標點照 whisper 原文）。
                with self._job_lock:
                    cancelled = job["cancelled"]
                if cancelled:
                    self._deliver_job_result(
                        job, raw, raw, "已取消潤飾，使用辨識原文",
                        notice_text=f"已取消潤飾，使用原文\n{raw}")
                    return
                # 彈窗先顯示辨識原文，潤飾完才打進輸入框並隱藏；
                # 潤飾中按PTT 可取消，放開後用原文上字。
                # 原文以「翻譯」開頭時彈窗多一行提示是指令
                # （音訊直送沒有原文，不顯示這行）。
                translate_notice = ("檢測到翻譯指令\n"
                                    if is_translate_command(raw) else "")
                self._show_overlay(
                    f"● 處理中（按 {self._ptt_label()} 取消潤飾用原文）\n"
                    f"{translate_notice}{raw}",
                    "#d4820a")
                self._job_status(job, f"潤飾中（按 {self._ptt_label()} 取消，用原文）...")
                def _on_switch(label, _raw=raw, _job=job,
                               _notice=translate_notice):
                    if self._job_cancelled(_job):
                        return
                    self._show_overlay(
                        f"● 處理中\n{_notice}{_raw}\n切換到 {label} 模型",
                        "#d4820a")
                    self.set_status(f"切換到 {label} 模型...")
                def _notify(msg, _job=job):
                    self._job_status(_job, msg)
                try:
                    answer, used = run_chain(
                        build_prompt(raw, history or [], settings),
                        AUTO_CHAIN, ask_provider, read_key,
                        notify=_notify, on_switch=_on_switch,
                        # 翻譯譯文語言不對（中翻英回中文、
                        # 英翻中回英文）就切下一家重試。
                        reject_fn=lambda a, _raw=raw:
                            translate_result_wrong_language(_raw, a),
                        reject_reason="譯文語言不對")
                except Exception as e:
                    # 沒網路/全部 AI 失敗：不丟掉這句，
                    # whisper 原文（標點照原文）直接上字。
                    # 若同時已被PTT 取消上字，claim 會擋下不重複。
                    first = str(e).splitlines()[0] if str(e) else "未知錯誤"
                    self._deliver_job_result(
                        job, raw, raw,
                        f"AI 潤飾失敗（{first}），使用辨識原文",
                        notice_text=f"AI 潤飾失敗，使用原文\n{raw}")
                    return
            # AI 判斷句尾「送出」是真送出：文字帶 <送出> 標記，
            # 先拆掉標記，打完字後再按真的 Enter。
            answer, submit_after = split_submit_marker(answer)
            # AI 回來了；若潤飾中已按PTT 用原文上字，
            # claim 搶不到，這份潤飾結果直接丟棄，不重複上字。
            # 原文被聽成別的詞、AI 潤飾後剛好只剩「換行」兩字，
            # 一樣是換行指令：送 Enter 不打字。句中含換行不觸發
            # （is_newline_command 要求去標點後剛好等於換行）。
            if is_newline_command(answer):
                self._deliver_job_result(
                    job, raw, "\n", "換行指令",
                    notice_text="檢測到換行指令，已換行",
                    record=False)
                return
            cmd = edit_command(answer)
            if cmd:
                # AI 潤飾後剛好只剩指令詞，一樣執行指令不打字。
                self._deliver_edit_command(job, raw, cmd)
                return
            self._deliver_job_result(
                job, raw, answer, f"完成（{used}）",
                submit_after=submit_after)
        except Exception as e:
            if self._job_cancelled(job):
                return  # 已取消/已用原文上字，舊錯誤不再吵使用者
            if raw and raw != "（音訊直送）":
                # 辨識有原文但後段出錯，一樣原文上字不丟句。
                self._deliver_job_result(
                    job, raw, raw, f"潤飾失敗（{e}），使用辨識原文",
                    notice_text=f"潤飾失敗，使用原文\n{raw}")
            else:
                self.set_status(f"錯誤: {e}")
        finally:
            del audio
            gc.collect()
            self._finish_job(job)


if __name__ == "__main__":
    root = tk.Tk()
    start_hidden = AUTOSTART_ARG in sys.argv[1:]
    if start_hidden:
        root.withdraw()  # 先藏起來，開機啟動不要閃一下視窗
    App(root, start_hidden=start_hidden)
    root.mainloop()
