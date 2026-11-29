#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SL_vox.py
言語聴覚評価ツール（SL_vox）7課題統合スクリプト
収録課題順:
  1. Naming（呼称課題）
  2. ActionDescription（動作説明課題）
  3. Description（情景画説明課題）
  4. ReadAloud（音読課題）
  5. Repetition（復唱課題）
  6. WordFluency（語想起課題：動物）
  7. Diadochokinesis（ディアドココキネシス）

起動例:
  python SL_vox.py
  python SL_vox.py 001 山田太郎
  python SL_vox.py Naming 001 山田太郎
  python SL_vox.py ActionDescription 001 山田太郎
  python SL_vox.py Description 001 山田太郎
  python SL_vox.py ReadAloud 001 山田太郎
  python SL_vox.py Repetition 001 山田太郎
  python SL_vox.py WordFluency 001 山田太郎
  python SL_vox.py Diadochokinesis 001 山田太郎
"""

from collections import Counter
import csv
import ctypes
import datetime
import difflib
import json
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
import winsound

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf
from PIL import Image, ImageTk
from scipy.signal import find_peaks

# オプション依存ライブラリ
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    whisper = None
    WHISPER_AVAILABLE = False

try:
    from janome.tokenizer import Tokenizer
    JANOME_AVAILABLE = True
except ImportError:
    Tokenizer = None
    JANOME_AVAILABLE = False

try:
    import pykakasi
    KAKASI_CONVERTER = pykakasi.kakasi()
    PYKAKASI_AVAILABLE = True
except ImportError:
    KAKASI_CONVERTER = None
    PYKAKASI_AVAILABLE = False

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    PYTTSX3_AVAILABLE = False

try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False

try:
    import parselmouth
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    parselmouth = None
    PARSELMOUTH_AVAILABLE = False


def load_animal_dict_json(json_path):
    if not json_path or not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"[警告] animal_dict.json の形式が不正です（辞書型が必要）: {json_path}")
            return None
        loaded = {}
        for k, vals in data.items():
            if not isinstance(k, str) or not k.strip():
                continue
            key = k.strip()
            if isinstance(vals, list):
                cleaned_vals = [v.strip() for v in vals if isinstance(v, str) and v.strip()]
            elif isinstance(vals, str) and vals.strip():
                cleaned_vals = [vals.strip()]
            else:
                cleaned_vals = []
            loaded[key] = cleaned_vals
        return loaded
    except Exception as e:
        print(f"[警告] animal_dict.json 読み込み失敗: {e}")
        return None


try:
    from animal_dict import animal_dict as PYTHON_ANIMAL_DICT
except ImportError:
    PYTHON_ANIMAL_DICT = None


# ============================================================
# 共通定数・パス設定
# ============================================================

FS = 44100
DEFAULT_WHISPER_MODEL_NAME = "turbo"

TASK_DEFINITIONS = [
    ("Naming", "1. Naming（呼称課題）", "画面の絵を見て名前を答える課題"),
    ("ActionDescription", "2. ActionDescription（動作説明課題）", "絵の人物や動物の動作を文で説明する課題"),
    ("Description", "3. Description（情景画説明課題）", "情景画を見て詳しく説明する談話課題"),
    ("ReadAloud", "4. ReadAloud（音読課題）", "画面の文章または画像を声に出して読む課題"),
    ("Repetition", "5. Repetition（復唱課題）", "提示された音声を聞いて復唱する課題"),
    ("WordFluency", "6. WordFluency（語想起課題）", "1分間で動物の名前をできるだけ多く挙げる課題"),
    ("Diadochokinesis", "7. Diadochokinesis（ディアドココキネシス）", "パ・タ・カ・パタカの反復構音速度を計測する課題"),
]

TASK_ALIASES = {
    "naming": "Naming",
    "1": "Naming",
    "actiondescription": "ActionDescription",
    "action_description": "ActionDescription",
    "2": "ActionDescription",
    "description": "Description",
    "3": "Description",
    "readaloud": "ReadAloud",
    "read_aloud": "ReadAloud",
    "4": "ReadAloud",
    "repetition": "Repetition",
    "5": "Repetition",
    "wordfluency": "WordFluency",
    "word_fluency": "WordFluency",
    "6": "WordFluency",
    "diadochokinesis": "Diadochokinesis",
    "ddk": "Diadochokinesis",
    "7": "Diadochokinesis",
}


def get_app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


APP_DIR = get_app_dir()
# 親フォルダが SL_vox 構成かどうかに応じて柔軟にルートを決定
_PARENT_DIR = os.path.dirname(APP_DIR)
if os.path.isdir(os.path.join(APP_DIR, "stimuli")):
    SL_VOX_DIR = APP_DIR
else:
    SL_VOX_DIR = _PARENT_DIR

RESULTS_DIR = os.path.join(SL_VOX_DIR, "results")
MODEL_DIR = os.path.join(SL_VOX_DIR, "whisper_model")
STIMULI_ROOT_DIR = os.path.join(SL_VOX_DIR, "stimuli")

os.environ["PATH"] = SL_VOX_DIR + os.pathsep + os.environ.get("PATH", "")


def transcribe_audio_with_whisper(whisper_model, audio_path, **kwargs):
    """Load audio via soundfile and resample to 16kHz mono float32 so ffmpeg is not required."""
    data_a, sr_a = sf.read(audio_path, dtype="float32")
    if data_a is None or len(data_a) == 0:
        return {"text": "", "segments": []}
    if data_a.ndim > 1:
        data_a = np.mean(data_a, axis=1)
    data_a = np.asarray(data_a, dtype=np.float32)

    if sr_a != 16000:
        if LIBROSA_AVAILABLE:
            audio_16k = librosa.resample(data_a, orig_sr=sr_a, target_sr=16000).astype(np.float32)
        else:
            duration_sec = len(data_a) / float(sr_a)
            target_len = max(1, int(round(duration_sec * 16000)))
            old_x = np.linspace(0.0, duration_sec, num=len(data_a), endpoint=False)
            new_x = np.linspace(0.0, duration_sec, num=target_len, endpoint=False)
            audio_16k = np.interp(new_x, old_x, data_a).astype(np.float32)
    else:
        audio_16k = data_a

    return whisper_model.transcribe(audio_16k, **kwargs)


# Whisper モデルキャッシュ（同一セッションで再ロードを防止）
_LOADED_WHISPER_MODELS = {}


def load_whisper_cached(model_name):
    if not WHISPER_AVAILABLE:
        raise RuntimeError("whisper ライブラリがインストールされていません。")
    if model_name not in _LOADED_WHISPER_MODELS:
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"Whisper [{model_name}] モデルをロード中... ({MODEL_DIR})")
        _LOADED_WHISPER_MODELS[model_name] = whisper.load_model(model_name, download_root=MODEL_DIR)
    return _LOADED_WHISPER_MODELS[model_name]


# ============================================================
# 共通ウィンドウ・ユーティリティ
# ============================================================

def force_window_focus(root):
    try:
        root.deiconify()
        root.lift()
        root.attributes("-topmost", True)
        root.update_idletasks()
        hwnd = root.winfo_id()
        user32 = ctypes.windll.user32
        user32.ShowWindow(hwnd, 9)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        root.focus_force()
        root.focus_set()
    except Exception:
        pass


def safe_filename_part(text):
    invalid_chars = r'\/:*?"<>|'
    cleaned = "".join(ch for ch in str(text) if ch not in invalid_chars).strip()
    return cleaned if cleaned else "unknown"


def katakana_to_hiragana_basic(text):
    return "".join(
        chr(ord(c) - 96) if 0x30A1 <= ord(c) <= 0x30F6 else c
        for c in text
    )


def to_hiragana(text):
    if not text:
        return ""
    if PYKAKASI_AVAILABLE and KAKASI_CONVERTER is not None:
        try:
            converted = KAKASI_CONVERTER.convert(text)
            hira_parts = []
            for item in converted:
                if item.get("hira"):
                    hira_parts.append(item["hira"])
                elif item.get("kana"):
                    hira_parts.append(katakana_to_hiragana_basic(item["kana"]))
                elif item.get("orig"):
                    hira_parts.append(item["orig"])
            return katakana_to_hiragana_basic("".join(hira_parts))
        except Exception:
            pass
    if JANOME_AVAILABLE:
        try:
            parts = []
            for tok in Tokenizer().tokenize(text):
                rd = tok.reading
                if rd and rd != "*":
                    parts.append(katakana_to_hiragana_basic(rd))
                else:
                    parts.append(katakana_to_hiragana_basic(tok.surface))
            return "".join(parts)
        except Exception:
            pass
    return katakana_to_hiragana_basic(text)


# ============================================================
# 共通 GUI：被験者情報入力 ＆ 課題ランチャー
# ============================================================

def gui_input_participant_info(default_id="1", default_name=""):
    root = tk.Tk()
    root.title("SL_vox - 被験者情報の入力")
    root.configure(bg="lightblue")
    root.attributes("-topmost", True)
    root.attributes("-fullscreen", True)

    id_var = tk.StringVar(value=default_id)
    name_var = tk.StringVar(value=default_name)
    result = [None]

    container = tk.Frame(root, bg="lightblue")
    container.pack(expand=True)

    tk.Label(
        container,
        text="【被験者情報の入力】",
        font=("Meiryo", 34, "bold"),
        bg="lightblue",
        fg="black"
    ).pack(pady=(0, 15))

    tk.Label(
        container,
        text="被験者IDと名前（イニシャル等）を入力してください。\n（Enterキーで決定 / Escキーで終了）",
        font=("Meiryo", 16),
        bg="lightblue",
        fg="darkblue",
        justify="center"
    ).pack(pady=(0, 30))

    form_frame = tk.Frame(container, bg="white", padx=50, pady=35)
    form_frame.pack(pady=10)

    row1 = tk.Frame(form_frame, bg="white")
    row1.pack(fill="x", pady=12)
    tk.Label(row1, text="被験者 ID :", font=("Meiryo", 20, "bold"), bg="white", width=12, anchor="e").pack(side="left", padx=(0, 15))
    entry_id = tk.Entry(row1, textvariable=id_var, font=("Meiryo", 20), width=18)
    entry_id.pack(side="left")

    row2 = tk.Frame(form_frame, bg="white")
    row2.pack(fill="x", pady=12)
    tk.Label(row2, text="被験者名 :", font=("Meiryo", 20, "bold"), bg="white", width=12, anchor="e").pack(side="left", padx=(0, 15))
    entry_name = tk.Entry(row2, textvariable=name_var, font=("Meiryo", 20), width=18)
    entry_name.pack(side="left")

    button_frame = tk.Frame(container, bg="lightblue")
    button_frame.pack(pady=40)

    def submit(event=None):
        p_id = id_var.get().strip()
        p_name = name_var.get().strip()
        if not p_id:
            messagebox.showerror("入力エラー", "被験者IDを入力してください。")
            return "break"
        safe_id = safe_filename_part(p_id)
        safe_name = safe_filename_part(p_name) if p_name else ""
        result[0] = (safe_id, safe_name)
        try:
            root.destroy()
        except Exception:
            pass
        return "break"

    def cancel(event=None):
        result[0] = None
        try:
            root.destroy()
        except Exception:
            pass
        return "break"

    root.protocol("WM_DELETE_WINDOW", cancel)
    root.bind_all("<Return>", submit)
    root.bind_all("<KP_Enter>", submit)
    root.bind_all("<Escape>", cancel)

    tk.Button(
        button_frame,
        text="決定して課題選択へ (Enter)",
        command=submit,
        font=("Meiryo", 16, "bold"),
        width=26,
        height=2,
        bg="white"
    ).pack(side="left", padx=15)

    tk.Button(
        button_frame,
        text="終了 (Esc)",
        command=cancel,
        font=("Meiryo", 16),
        width=18,
        height=2,
        bg="white"
    ).pack(side="left", padx=15)

    entry_id.focus_set()
    force_window_focus(root)
    root.after(100, lambda: force_window_focus(root))
    root.mainloop()

    return result[0]


def gui_select_task(subject_id, subject_name):
    root = tk.Tk()
    root.title("SL_vox - 課題選択メニュー")
    root.configure(bg="lightblue")
    root.attributes("-topmost", True)
    root.attributes("-fullscreen", True)

    selected_task = tk.StringVar(value=TASK_DEFINITIONS[0][0])
    result = [None]
    task_keys = [t[0] for t in TASK_DEFINITIONS]

    subj_display = f"{subject_id} {subject_name}".strip()

    tk.Label(
        root,
        text="【SL_vox 言語課題メニュー】",
        font=("Meiryo", 34, "bold"),
        bg="lightblue",
        fg="black"
    ).pack(pady=(40, 8))

    tk.Label(
        root,
        text=f"被験者: {subj_display}   （↑↓キー / 1〜7キーで選択、Enterキーで開始 / Escキーで終了）",
        font=("Meiryo", 16),
        bg="lightblue",
        fg="darkblue"
    ).pack(pady=(0, 20))

    card = tk.Frame(root, bg="white", padx=45, pady=25)
    card.pack(pady=5)

    for task_key, label_text, desc_text in TASK_DEFINITIONS:
        row = tk.Frame(card, bg="white")
        row.pack(fill="x", pady=7)

        tk.Radiobutton(
            row,
            text=label_text,
            variable=selected_task,
            value=task_key,
            font=("Meiryo", 18, "bold"),
            bg="white",
            activebackground="white",
            width=36,
            anchor="w"
        ).pack(side="left", padx=(0, 15))

        tk.Label(
            row,
            text=desc_text,
            font=("Meiryo", 14),
            bg="white",
            fg="gray",
            anchor="w"
        ).pack(side="left")

    btn_frame = tk.Frame(root, bg="lightblue")
    btn_frame.pack(pady=30)

    def confirm(event=None):
        result[0] = selected_task.get()
        try:
            root.destroy()
        except Exception:
            pass
        return "break"

    def cancel(event=None):
        result[0] = None
        try:
            root.destroy()
        except Exception:
            pass
        return "break"

    def move_sel(direction):
        curr = selected_task.get()
        idx = task_keys.index(curr) if curr in task_keys else 0
        selected_task.set(task_keys[(idx + direction) % len(task_keys)])
        return "break"

    root.bind_all("<Up>", lambda e: move_sel(-1))
    root.bind_all("<Down>", lambda e: move_sel(1))
    for i, t_key in enumerate(task_keys, start=1):
        root.bind_all(str(i), lambda e, k=t_key: selected_task.set(k))

    root.bind_all("<Return>", confirm)
    root.bind_all("<KP_Enter>", confirm)
    root.bind_all("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)

    tk.Button(
        btn_frame,
        text="選択した課題を開始 (Enter)",
        command=confirm,
        font=("Meiryo", 18, "bold"),
        width=28,
        height=2,
        bg="white"
    ).pack(side="left", padx=15)

    tk.Button(
        btn_frame,
        text="アプリケーション終了 (Esc)",
        command=cancel,
        font=("Meiryo", 16),
        width=22,
        height=2,
        bg="white"
    ).pack(side="left", padx=15)

    force_window_focus(root)
    root.after(100, lambda: force_window_focus(root))
    root.mainloop()

    return result[0]


# ==============================================================================
# 1. Naming（呼称課題）
# ==============================================================================

def run_naming_task(subject_id, subject_name):
    task_aborted = threading.Event()
    threshold = 0.08
    threshold_options = [
        (0.02, "0.02（低：感度高・小声やマイクが遠い場合）"),
        (0.08, "0.08（中：標準・現行のデフォルト値）"),
        (0.12, "0.12（高：感度低・環境音や雑音を拾いにくくする場合）"),
    ]
    max_duration = 15
    pre_roll_sec = 0.0
    click_duration = 0.03
    click_frequency = 1000
    click_volume = 0.70

    base_img_folder = os.path.join(STIMULI_ROOT_DIR, "Naming")
    synonyms_json_path = os.path.join(APP_DIR, "synonyms.json")
    cue_json_path = os.path.join(APP_DIR, "cue.json")

    default_common_synonyms = {
        "みかん": ["オレンジ", "柑子", "橙"],
        "オレンジ": ["みかん", "橙"],
        "いちご": ["ストロベリー"],
        "ストロベリー": ["いちご"],
        "ぶどう": ["グレープ"],
        "グレープ": ["ぶどう"],
        "もも": ["ピーチ"],
        "ピーチ": ["もも"],
        "すいか": ["ウォーターメロン"],
        "なし": ["ペアー", "梨"],
        "かき": ["パーシモン", "柿"]
    }

    def load_common_synonyms():
        synonyms = {k: list(v) for k, v in default_common_synonyms.items()}
        if os.path.exists(synonyms_json_path):
            try:
                with open(synonyms_json_path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for k, vals in data.items():
                        if isinstance(k, str) and isinstance(vals, list):
                            synonyms[k.strip()] = [x.strip() for x in vals if isinstance(x, str) and x.strip()]
            except Exception as e:
                print(f"[警告] synonyms.json 読み込み失敗: {e}")
        return synonyms

    def load_cues():
        if not os.path.exists(cue_json_path):
            return {}
        try:
            with open(cue_json_path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {
                    k.strip(): v.strip()
                    for k, v in data.items()
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
                }
        except Exception as e:
            print(f"[警告] cue.json 読み込み失敗: {e}")
        return {}

    common_synonyms = load_common_synonyms()
    cues = load_cues()

    def get_initial_sound(word):
        word = word.strip()
        if not word:
            return ""
        hira = to_hiragana(word)
        return hira[0] if hira else ""

    def get_cue(answer_word):
        aw = answer_word.strip()
        if aw in cues:
            return "word", cues[aw]
        return "initial", get_initial_sound(aw)

    def check_answer(recognized_text, answer_word):
        if not recognized_text:
            return False
        clean_rec = recognized_text.strip().replace(" ", "").replace(" ", "").replace("。", "").replace("、", "")
        clean_ans = answer_word.strip().replace(" ", "").replace(" ", "").replace("。", "").replace("、", "")
        if clean_ans in clean_rec:
            return True
        rec_hira = to_hiragana(clean_rec)
        ans_hira = to_hiragana(clean_ans)
        if ans_hira and ans_hira in rec_hira:
            return True
        for syn in common_synonyms.get(answer_word.strip(), []):
            clean_syn = syn.replace(" ", "").replace(" ", "").replace("。", "").replace("、", "")
            if clean_syn in clean_rec:
                return True
            syn_hira = to_hiragana(clean_syn)
            if syn_hira and syn_hira in rec_hira:
                return True
        return False

    def generate_tts_wav(text, output_path):
        output_path = os.path.abspath(output_path)
        tts_text = f"{text}。" if len(text) <= 1 else text
        q_path = "'" + output_path.replace("'", "''") + "'"
        q_text = "'" + tts_text.replace("'", "''") + "'"
        success = False
        if PYTTSX3_AVAILABLE:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 170)
                engine.setProperty("volume", 1.0)
                engine.save_to_file(tts_text, output_path)
                engine.runAndWait()
                if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
                    data_chk, _ = sf.read(output_path, dtype="float32")
                    if len(data_chk) > 0 and float(np.abs(data_chk).max()) > 1e-4:
                        success = True
            except Exception as e:
                print(f"[pyttsx3エラー] {e}")

        if not success:
            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except Exception:
                    pass
            ps_script = (
                "Add-Type -AssemblyName System.Speech;"
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                "$synth.Volume = 100;"
                "$synth.Rate = -1;"
                "$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
                "44100, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
                "[System.Speech.AudioFormat.AudioChannel]::Mono);"
                f"$synth.SetOutputToWaveFile({q_path}, $format);"
                f"$synth.Speak({q_text});"
                "$synth.Dispose();"
            )
            try:
                subprocess.run(
                    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
                    capture_output=True, text=True, check=True, timeout=15
                )
                if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
                    success = True
            except Exception as e:
                print(f"[TTSエラー] {e}")

        if success:
            try:
                data, fs = sf.read(output_path, dtype="float32")
                data = np.clip(data * 2.5, -1.0, 1.0)
                sf.write(output_path, data, fs, subtype="PCM_16")
            except Exception as e:
                print(f"[音量増幅エラー] {e}")
        return success

    def create_click_audio():
        click_samples = max(1, int(FS * click_duration))
        t = np.arange(click_samples) / FS
        click = click_volume * np.sin(2 * np.pi * click_frequency * t)
        envelope = np.linspace(1.0, 0.0, click_samples)
        return (click * envelope).astype(np.float32).reshape(-1, 1)

    def get_image_files(folder_path):
        files = []
        if not os.path.exists(folder_path):
            return files
        for filename in os.listdir(folder_path):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")) or "_" not in filename:
                continue
            num_part, rest = filename.split("_", 1)
            if not num_part.isdigit():
                continue
            ans = None
            for ext in (".jpg", ".jpeg", ".png"):
                if rest.lower().endswith(ext):
                    ans = rest[:-len(ext)]
                    break
            if ans and ans.strip():
                files.append((int(num_part), filename, ans.strip()))
        files.sort(key=lambda item: item[0])
        return files

    def select_stimulus_directory(base_dir):
        if not os.path.isdir(base_dir):
            return base_dir, ""
        subdirs = sorted(
            [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and not d.startswith(".")],
            key=lambda s: s.lower()
        )
        if not subdirs:
            return base_dir, ""

        root = tk.Tk()
        root.title("Naming - 刺激ディレクトリ選択")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        selected_dir = tk.StringVar(value=subdirs[0])
        result = [None]

        tk.Label(root, text="刺激ディレクトリを選択してください", font=("Meiryo", 36), bg="lightblue").pack(pady=(50, 15))
        tk.Label(root, text=f"基準フォルダ: {base_dir}", font=("Meiryo", 16), bg="lightblue", fg="darkblue").pack(pady=(0, 20))

        outer_frame = tk.Frame(root, bg="lightblue")
        outer_frame.pack(fill=tk.BOTH, expand=True, padx=220, pady=5)
        canvas = tk.Canvas(outer_frame, bg="lightblue", highlightthickness=0)
        scrollbar = tk.Scrollbar(outer_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="lightblue")
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for idx, folder_name in enumerate(subdirs, start=1):
            img_count = len(get_image_files(os.path.join(base_dir, folder_name)))
            tk.Radiobutton(
                scrollable_frame,
                text=f"{idx}. {folder_name}  （刺激画像: {img_count}枚）",
                variable=selected_dir,
                value=folder_name,
                font=("Meiryo", 22),
                bg="lightblue",
                selectcolor="white",
                anchor="w",
                padx=25,
                pady=12
            ).pack(fill=tk.X, pady=4)

        def confirm(e=None):
            result[0] = (os.path.join(base_dir, selected_dir.get()), selected_dir.get())
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            curr = selected_dir.get()
            idx = subdirs.index(curr) if curr in subdirs else 0
            selected_dir.set(subdirs[max(0, min(idx + d, len(subdirs) - 1))])
            return "break"

        tk.Button(root, text="次へ", font=("Meiryo", 28), bg="white", command=confirm, padx=70, pady=10).pack(pady=(5, 25))
        root.bind("<Return>", confirm)
        root.bind("<KP_Enter>", confirm)
        root.bind("<Escape>", cancel)
        root.bind("<Up>", lambda e: move_sel(-1))
        root.bind("<Down>", lambda e: move_sel(1))
        for n_key in range(1, min(len(subdirs), 9) + 1):
            root.bind(str(n_key), lambda e, t=subdirs[n_key - 1]: selected_dir.set(t))

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_threshold_setting():
        root = tk.Tk()
        root.title("Naming - 音声閾値選択")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        selected_val = tk.DoubleVar(value=threshold)
        result = [None]
        val_order = [opt[0] for opt in threshold_options]

        tk.Label(root, text="音声検知閾値を選択してください", font=("Meiryo", 36), bg="lightblue").pack(pady=(60, 25))
        for val, label_text in threshold_options:
            tk.Radiobutton(
                root, text=label_text, variable=selected_val, value=val,
                font=("Meiryo", 24), bg="lightblue", selectcolor="white", anchor="w", padx=30, pady=15
            ).pack(fill=tk.X, padx=220, pady=5)

        def confirm(e=None):
            result[0] = float(selected_val.get())
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            curr = float(selected_val.get())
            idx = min(range(len(val_order)), key=lambda i: abs(val_order[i] - curr))
            selected_val.set(val_order[max(0, min(idx + d, len(val_order) - 1))])
            return "break"

        tk.Button(root, text="次へ", font=("Meiryo", 28), bg="white", command=confirm, padx=70, pady=12).pack(pady=15)
        root.bind("<Return>", confirm)
        root.bind("<KP_Enter>", confirm)
        root.bind("<Escape>", cancel)
        root.bind("<Up>", lambda e: move_sel(-1))
        root.bind("<Down>", lambda e: move_sel(1))
        root.bind("1", lambda e: selected_val.set(0.02))
        root.bind("2", lambda e: selected_val.set(0.08))
        root.bind("3", lambda e: selected_val.set(0.12))

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_whisper_model():
        root = tk.Tk()
        root.title("Naming - Whisperモデル選択")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        selected_model = tk.StringVar(value=DEFAULT_WHISPER_MODEL_NAME)
        result = [None]
        model_order = ["small", "turbo", "large"]

        tk.Label(root, text="音声認識モデルを選択してください", font=("Meiryo", 36), bg="lightblue").pack(pady=(60, 25))
        opts = [
            ("small", "Small\n標準モード：比較的高速で実用的な認識精度"),
            ("turbo", "Turbo\n高速モード：Enter後の待機時間を短くしたい場合"),
            ("large", "Large\n高精度モード：待ち時間が長くても精度を優先"),
        ]
        for m_val, m_txt in opts:
            tk.Radiobutton(
                root, text=m_txt, variable=selected_model, value=m_val,
                font=("Meiryo", 24), bg="lightblue", selectcolor="white", justify="left", anchor="w", padx=30, pady=15
            ).pack(fill=tk.X, padx=250, pady=5)

        def confirm(e=None):
            result[0] = selected_model.get()
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            curr = selected_model.get()
            idx = model_order.index(curr) if curr in model_order else 1
            selected_model.set(model_order[max(0, min(idx + d, len(model_order) - 1))])
            return "break"

        tk.Button(root, text="次へ", font=("Meiryo", 28), bg="white", command=confirm, padx=70, pady=12).pack(pady=15)
        root.bind("<Return>", confirm)
        root.bind("<KP_Enter>", confirm)
        root.bind("<Escape>", cancel)
        root.bind("<Up>", lambda e: move_sel(-1))
        root.bind("<Down>", lambda e: move_sel(1))
        root.bind("1", lambda e: selected_model.set("small"))
        root.bind("2", lambda e: selected_model.set("turbo"))
        root.bind("3", lambda e: selected_model.set("large"))

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_cue_setting():
        root = tk.Tk()
        root.title("Naming - ヒント設定選択")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        selected_cue = tk.BooleanVar(value=True)
        result = [None]

        tk.Label(root, text="ヒントのありなしを選択してください", font=("Meiryo", 36), bg="lightblue").pack(pady=(80, 40))
        tk.Radiobutton(
            root, text="ヒントあり\n不正解時にヒント音声を提示して2回目の試行を行います",
            variable=selected_cue, value=True, font=("Meiryo", 24), bg="lightblue",
            selectcolor="white", justify="left", anchor="w", padx=30, pady=20
        ).pack(fill=tk.X, padx=250, pady=10)
        tk.Radiobutton(
            root, text="ヒントなし\n不正解時もヒント音声を提示せず、1回のみ（またはヒントなしで進行）",
            variable=selected_cue, value=False, font=("Meiryo", 24), bg="lightblue",
            selectcolor="white", justify="left", anchor="w", padx=30, pady=20
        ).pack(fill=tk.X, padx=250, pady=10)

        def confirm(e=None):
            result[0] = selected_cue.get()
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        tk.Button(root, text="次へ", font=("Meiryo", 28), bg="white", command=confirm, padx=70, pady=12).pack(pady=15)
        root.bind("<Return>", confirm)
        root.bind("<KP_Enter>", confirm)
        root.bind("<Escape>", cancel)
        root.bind("<Up>", lambda e: selected_cue.set(True))
        root.bind("<Down>", lambda e: selected_cue.set(False))
        root.bind("1", lambda e: selected_cue.set(True))
        root.bind("2", lambda e: selected_cue.set(False))

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_duration_setting():
        root = tk.Tk()
        root.title("Naming - 制限時間設定")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        duration_var = tk.StringVar(value=str(max_duration))
        result = [None]

        tk.Label(root, text="課題制限時間の設定", font=("Meiryo", 36), bg="lightblue").pack(pady=(80, 40))
        input_frame = tk.Frame(root, bg="white", padx=50, pady=30)
        input_frame.pack(pady=10)
        tk.Entry(input_frame, textvariable=duration_var, font=("Meiryo", 24), width=8, justify="center").pack(side=tk.LEFT, padx=(0, 15))
        tk.Label(input_frame, text="秒", font=("Meiryo", 22, "bold"), bg="white").pack(side=tk.LEFT)

        def confirm(e=None):
            try:
                val = int(duration_var.get().strip())
                if val <= 0:
                    raise ValueError
                result[0] = val
                root.destroy()
            except ValueError:
                messagebox.showerror("入力エラー", "制限時間は正の整数で入力してください。")
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        tk.Button(root, text="課題開始", font=("Meiryo", 28), bg="white", command=confirm, padx=70, pady=12).pack(pady=15)
        root.bind("<Return>", confirm)
        root.bind("<KP_Enter>", confirm)
        root.bind("<Escape>", cancel)

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def show_instruction(text, font_size=36):
        root = tk.Tk()
        root.title("インストラクション")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")
        tk.Label(root, text=text, font=("Meiryo", font_size), bg="lightblue", justify="center").pack(expand=True)
        closed = [False]

        def close(e=None):
            if not closed[0]:
                closed[0] = True
                root.destroy()
            return "break"

        def abort(e=None):
            task_aborted.set()
            closed[0] = True
            root.destroy()
            return "break"

        root.bind("<Return>", close)
        root.bind("<KP_Enter>", close)
        root.bind("<space>", close)
        root.bind("<Escape>", abort)
        force_window_focus(root)
        root.mainloop()
        return not task_aborted.is_set()

    class PersistentAudioRecorder:
        def __init__(self, th):
            self.th = th
            self.detected_event = threading.Event()
            self.recording_active = threading.Event()
            self.stop_stream = threading.Event()
            self.stream_ready = threading.Event()
            self.audio_buffer = []
            self.pre_roll_buffer = []
            self.buffer_lock = threading.Lock()
            self.pre_roll_samples = max(1, int(FS * pre_roll_sec))
            self.reaction_time = None
            self.start_time = None
            self.audio_error = None
            self.audio_thread = None

        def _audio_monitor(self):
            def callback(indata, frames, time_info, status):
                block = indata.copy()
                with self.buffer_lock:
                    self.pre_roll_buffer.append(block)
                    total = sum(len(b) for b in self.pre_roll_buffer)
                    while self.pre_roll_buffer and total > self.pre_roll_samples:
                        rem = self.pre_roll_buffer.pop(0)
                        total -= len(rem)
                    if self.recording_active.is_set():
                        self.audio_buffer.append(block)
                if self.recording_active.is_set() and not self.detected_event.is_set() and self.start_time is not None:
                    if float(np.abs(block).max()) > self.th:
                        self.reaction_time = time.perf_counter() - self.start_time
                        self.detected_event.set()

            try:
                with sd.InputStream(samplerate=FS, channels=1, callback=callback, blocksize=256, dtype="float32"):
                    self.stream_ready.set()
                    while not self.stop_stream.is_set():
                        time.sleep(0.002)
            except Exception as e:
                self.audio_error = e
                self.stream_ready.set()

        def start(self):
            self.audio_thread = threading.Thread(target=self._audio_monitor, daemon=True)
            self.audio_thread.start()
            self.stream_ready.wait(timeout=3)
            return self.audio_error is None

        def begin_attempt(self):
            if self.audio_error is not None:
                return False
            with self.buffer_lock:
                self.audio_buffer = [b.copy() for b in self.pre_roll_buffer]
                self.detected_event.clear()
                self.reaction_time = None
                self.start_time = time.perf_counter()
                self.recording_active.set()
            return True

        def end_attempt(self):
            self.recording_active.clear()
            with self.buffer_lock:
                if not self.audio_buffer:
                    return None
                try:
                    return np.concatenate(self.audio_buffer, axis=0)
                except Exception:
                    return None

        def close(self):
            self.recording_active.clear()
            self.stop_stream.set()
            if self.audio_thread:
                self.audio_thread.join(timeout=3)

    # --- 設定フロー ---
    dir_res = select_stimulus_directory(base_img_folder)
    if dir_res is None or task_aborted.is_set():
        return
    img_folder, selected_subdir_name = dir_res

    th_res = select_threshold_setting()
    if th_res is None or task_aborted.is_set():
        return
    threshold = th_res

    model_name = select_whisper_model()
    if model_name is None or task_aborted.is_set():
        return

    has_cue = select_cue_setting()
    if has_cue is None or task_aborted.is_set():
        return

    dur_res = select_duration_setting()
    if dur_res is None or task_aborted.is_set():
        return
    max_duration = dur_res

    image_files = get_image_files(img_folder)
    if not image_files:
        messagebox.showerror("エラー", f"刺激画像が見つかりません:\n{img_folder}")
        return

    if not show_instruction(
        "【 呼称課題 】\n\n"
        "画面に画像が表示されたら、名前を声を出して答えてください。\n"
        "回答が終わったら Enter キー または スペースキー を押してください。\n\n"
        "準備ができたら Enter キー を押して開始します。"
    ):
        return

    whisper_model = load_whisper_cached(model_name)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    subject_folder = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, subject_folder, datetime.datetime.now().strftime("%Y%m%d"))
    os.makedirs(date_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hint_str = "hintON" if has_cue else "hintOFF"
    subdir_tag = f"_{safe_filename_part(selected_subdir_name)}" if selected_subdir_name else ""
    output_dir = os.path.join(date_dir, f"Naming{subdir_tag}_{hint_str}_{timestamp}_{subject_folder}")
    os.makedirs(output_dir, exist_ok=True)
    file_prefix = f"Naming{subdir_tag}_{timestamp}_{subject_folder}"

    def recognize_file(fn):
        res = transcribe_audio_with_whisper(
            whisper_model, fn, language="ja", task="transcribe",
            temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False,
            no_speech_threshold=0.6, compression_ratio_threshold=2.0
        )
        return res["text"].strip()

    results = []
    correct_count = 0

    for index, (trial_num, filename, answer_word) in enumerate(image_files):
        if task_aborted.is_set():
            break
        image_path = os.path.join(img_folder, filename)
        print(f"\n--- [Naming] 試行 {index + 1}/{len(image_files)}: {answer_word} ({filename}) ---")

        row = {
            "trial_num": trial_num,
            "stimulus_dir": selected_subdir_name,
            "image_file": filename,
            "answer_word": answer_word,
            "threshold": threshold,
            "has_cue": "あり" if has_cue else "なし",
            "max_duration_sec": max_duration,
            "attempt1_rt_sec": "", "attempt1_result": "", "attempt1_recognized": "", "attempt1_timeout": "",
            "cue_type": "", "cue_text": "",
            "attempt2_rt_sec": "", "attempt2_result": "", "attempt2_recognized": "", "attempt2_timeout": "",
            "final_result": "", "final_recognized": "", "audio_file": ""
        }

        rec_msg = f"【録音中】名前を声に出してお答えください。終わったら Enter / Space キーを押してください（制限時間: {max_duration}秒 / Escで終了）。"
        asy_msg = "【音声認識中】音声認識中です。しばらくお待ちください..."

        root = tk.Tk()
        root.title("Naming - 刺激画像")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="white")

        status_label = tk.Label(root, text=rec_msg, font=("Meiryo", 20, "bold"), fg="white", bg="red", pady=16)
        status_label.pack(fill=tk.X, side=tk.BOTTOM)

        def set_status(txt, bg="gray"):
            try:
                if root.winfo_exists() and status_label.winfo_exists():
                    status_label.config(text=txt, bg=bg)
                    root.update_idletasks()
                    root.update()
            except Exception:
                pass

        try:
            with Image.open(image_path) as im:
                im_copy = im.copy()
                im_copy.thumbnail((root.winfo_screenwidth() - 60, max(200, root.winfo_screenheight() - 120)), Image.Resampling.LANCZOS)
                tk_im = ImageTk.PhotoImage(im_copy)
                lbl = tk.Label(root, image=tk_im, bg="white")
                lbl.image = tk_im
                lbl.pack(expand=True, fill=tk.BOTH)
        except Exception as e:
            print(f"[画像エラー] {e}")
            row["attempt1_result"] = "画像エラー"
            row["final_result"] = "画像エラー"
            results.append(row)
            root.destroy()
            continue

        root.update()
        force_window_focus(root)

        recorder = PersistentAudioRecorder(threshold)
        if not recorder.start():
            row["attempt1_result"] = "音声入力エラー"
            row["final_result"] = "音声入力エラー"
            results.append(row)
            root.destroy()
            continue

        def run_attempt_loop():
            finished = [False]
            to_flag = [False]

            def finish(reason):
                if finished[0]:
                    return
                finished[0] = True
                recorder.recording_active.clear()
                if reason in ("key", "timeout"):
                    set_status(asy_msg, "gray")

            def on_key(e=None):
                if recorder.start_time and time.perf_counter() - recorder.start_time >= 0.2:
                    finish("key")
                return "break"

            def on_esc(e=None):
                task_aborted.set()
                finish("abort")
                return "break"

            for seq in ("<Return>", "<KP_Enter>", "<space>"):
                root.bind_all(seq, on_key)
            root.bind_all("<Escape>", on_esc)
            force_window_focus(root)

            while not finished[0] and root.winfo_exists() and not task_aborted.is_set():
                root.update()
                root.update_idletasks()
                if recorder.start_time and time.perf_counter() - recorder.start_time >= max_duration:
                    to_flag[0] = True
                    finish("timeout")
                    break
                time.sleep(0.01)

            return recorder.end_attempt(), recorder.reaction_time, to_flag[0], False

        def record_once():
            if not recorder.begin_attempt():
                return None, None, False, True
            set_status(rec_msg, "red")
            return run_attempt_loop()

        audio1, rt1, to1, err1 = record_once()
        if task_aborted.is_set():
            recorder.close()
            root.destroy()
            break

        row["attempt1_rt_sec"] = f"{rt1:.3f}" if rt1 is not None else ""
        row["attempt1_timeout"] = to1
        safe_ans = safe_filename_part(answer_word)
        tmp1 = os.path.join(output_dir, f"_temp_{trial_num:02d}_attempt1.wav")
        rec1_txt = ""

        if err1:
            res1 = "音声入力エラー"
        elif to1:
            res1 = "タイムアウト"
        elif audio1 is None:
            res1 = "反応なし"
        elif float(np.abs(audio1).max()) < threshold:
            res1 = "無音"
        else:
            sf.write(tmp1, audio1, FS)
            try:
                rec1_txt = recognize_file(tmp1)
                res1 = "正解" if check_answer(rec1_txt, answer_word) else "不正解"
            except Exception:
                res1 = "音声認識エラー"

        row["attempt1_result"] = res1
        row["attempt1_recognized"] = rec1_txt
        final_wav = os.path.join(output_dir, f"{file_prefix}_{trial_num:02d}_{safe_ans}.wav")

        if res1 == "正解" or not has_cue:
            if audio1 is not None:
                sf.write(final_wav, audio1, FS)
                row["audio_file"] = final_wav
            row["final_result"] = res1
            row["final_recognized"] = rec1_txt
            if os.path.exists(tmp1):
                os.remove(tmp1)
            recorder.close()
            root.destroy()
            results.append(row)
            if res1 == "正解":
                correct_count += 1
            continue

        # --- ヒントありの場合の2回目処理（ヒント再生と同時に2回目録音開始） ---
        cue_type, cue_text = get_cue(answer_word)
        row["cue_type"] = cue_type
        row["cue_text"] = cue_text
        cue_wav = os.path.join(output_dir, f"_temp_cue_{trial_num:02d}.wav")
        made = generate_tts_wav(cue_text, cue_wav)

        if not recorder.begin_attempt():
            audio2, rt2, to2, err2 = None, None, False, True
        else:
            if made and os.path.exists(cue_wav):
                try:
                    winsound.PlaySound(cue_wav, winsound.SND_ASYNC | winsound.SND_FILENAME)
                except Exception:
                    try:
                        c_data, c_fs = sf.read(cue_wav, dtype="float32")
                        sd.play(c_data, c_fs)
                    except Exception as e:
                        print(f"[ヒント再生エラー] {e}")
            else:
                print("[警告] ヒント音声ファイルがありません。")

            set_status(rec_msg, "red")
            audio2, rt2, to2, err2 = run_attempt_loop()

        if task_aborted.is_set():
            recorder.close()
            root.destroy()
            break

        row["attempt2_rt_sec"] = f"{rt2:.3f}" if rt2 is not None else ""
        row["attempt2_timeout"] = to2
        tmp2 = os.path.join(output_dir, f"_temp_{trial_num:02d}_attempt2.wav")
        rec2_txt = ""

        if err2 or recorder.audio_error is not None:
            res2 = "音声入力エラー"
        elif to2:
            res2 = "タイムアウト"
        elif audio2 is None or len(audio2) == 0:
            res2 = "反応なし"
        elif float(np.abs(audio2).max()) < threshold:
            res2 = "無音"
        else:
            sf.write(tmp2, audio2, FS)
            try:
                rec2_txt = recognize_file(tmp2)
                res2 = "正解" if check_answer(rec2_txt, answer_word) else "不正解"
            except Exception:
                res2 = "音声認識エラー"

        row["attempt2_result"] = res2
        row["attempt2_recognized"] = rec2_txt
        row["final_recognized"] = rec2_txt

        if audio1 is not None and audio2 is not None:
            merged = np.concatenate([audio1.flatten(), create_click_audio().flatten(), audio2.flatten()], axis=0)
            sf.write(final_wav, merged, FS)
            row["audio_file"] = final_wav

        for tf in (tmp1, tmp2, cue_wav):
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass

        row["final_result"] = "cue後正解" if res2 == "正解" else f"cue後{res2}"
        if res2 == "正解":
            correct_count += 1

        recorder.close()
        root.destroy()
        results.append(row)

    csv_filename = os.path.join(output_dir, f"{file_prefix}_results.csv")
    fieldnames = [
        "trial_num", "stimulus_dir", "image_file", "answer_word", "threshold", "has_cue", "max_duration_sec",
        "attempt1_rt_sec", "attempt1_result", "attempt1_recognized", "attempt1_timeout",
        "cue_type", "cue_text",
        "attempt2_rt_sec", "attempt2_result", "attempt2_recognized", "attempt2_timeout",
        "final_result", "final_recognized", "audio_file"
    ]
    with open(csv_filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    show_instruction(
        f"全試行が終了しました。\n\n正解数: {correct_count} / {len(image_files)}\n\nEnter キーを押してメニューへ戻ります。",
        font_size=32
    )


# ==============================================================================
# 2. ActionDescription（動作説明課題）
# ==============================================================================

def run_action_description_task(subject_id, subject_name):
    task_aborted = threading.Event()
    threshold_presets = {
        "low": ("低", 0.02, "低 (感度高・小声やマイクが遠い場合 / ノイズに注意)"),
        "medium": ("中", 0.08, "中 (標準・現行のデフォルト値)"),
        "high": ("高", 0.12, "高 (感度低・周囲の環境音や雑音を拾いにくくする場合)")
    }
    base_img_folder = os.path.join(STIMULI_ROOT_DIR, "ActionDescription")
    click_duration = 0.03
    click_frequency = 1000
    click_volume = 0.70

    def images(folder_path):
        if not os.path.exists(folder_path):
            return []
        z = []
        for f in os.listdir(folder_path):
            n, e = os.path.splitext(f)
            if e.lower() in (".jpg", ".jpeg", ".png") and "_" in n:
                a, b = n.split("_", 1)
                if a.isdigit() and b.strip():
                    z.append((int(a), f, b.strip()))
        return sorted(z)

    def select_stimulus_directory(base_dir):
        if not os.path.isdir(base_dir):
            return base_dir, ""
        subdirs = sorted(
            [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and not d.startswith(".")],
            key=lambda s: s.lower()
        )
        if not subdirs:
            return base_dir, ""

        root = tk.Tk()
        root.title("ActionDescription - 刺激ディレクトリ選択")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="lightblue")

        selected_dir = tk.StringVar(value=subdirs[0])
        result = [None]

        tk.Label(root, text="刺激ディレクトリを選択してください", font=("Meiryo", 36, "bold"), bg="lightblue").pack(pady=(50, 12))
        tk.Label(root, text=f"基準フォルダ: {base_dir}\n（↑↓キーで選択変更、Enterキーで決定 / Escキーで終了）", font=("Meiryo", 18), bg="lightblue", fg="darkblue").pack(pady=(0, 20))

        list_card = tk.Frame(root, bg="white", padx=40, pady=20)
        list_card.pack(fill=tk.BOTH, expand=True, padx=160, pady=5)
        canvas = tk.Canvas(list_card, bg="white", highlightthickness=0)
        scrollbar = tk.Scrollbar(list_card, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="white")
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for idx, folder_name in enumerate(subdirs, start=1):
            img_count = len(images(os.path.join(base_dir, folder_name)))
            prefix_num = f"{idx}. " if idx <= 9 else ""
            tk.Radiobutton(
                scrollable_frame,
                text=f"{prefix_num}{folder_name}  （刺激画像: {img_count}枚）",
                variable=selected_dir,
                value=folder_name,
                font=("Meiryo", 20),
                bg="white",
                activebackground="white",
                anchor="w"
            ).pack(anchor="w", padx=20, pady=6)

        def confirm(e=None):
            result[0] = (os.path.join(base_dir, selected_dir.get()), selected_dir.get())
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            curr = selected_dir.get()
            idx = subdirs.index(curr) if curr in subdirs else 0
            selected_dir.set(subdirs[(idx + d) % len(subdirs)])
            return "break"

        tk.Button(root, text="決定して次へ", font=("Meiryo", 24, "bold"), bg="white", command=confirm, padx=50, pady=10).pack(pady=25)
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        for n_key in range(1, min(len(subdirs), 9) + 1):
            root.bind_all(str(n_key), lambda e, t=subdirs[n_key - 1]: selected_dir.set(t))

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_threshold():
        root = tk.Tk()
        root.title("ActionDescription - 音声検知閾値選択")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="lightblue")

        selected_key = tk.StringVar(value="medium")
        result = [None]
        preset_keys = ["low", "medium", "high"]

        tk.Label(root, text="音声検知の閾値を選択してください", font=("Meiryo", 36, "bold"), bg="lightblue").pack(pady=(60, 20))
        th_frame = tk.Frame(root, bg="white", padx=50, pady=30)
        th_frame.pack(pady=10)
        for key in preset_keys:
            _, val, desc = threshold_presets[key]
            tk.Radiobutton(
                th_frame, text=f"{desc}  [閾値: {val}]", variable=selected_key, value=key,
                font=("Meiryo", 20), bg="white", activebackground="white", anchor="w"
            ).pack(anchor="w", padx=20, pady=8)

        def confirm(e=None):
            k = selected_key.get()
            lbl, val, _ = threshold_presets[k]
            result[0] = (lbl, val)
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            idx = preset_keys.index(selected_key.get())
            selected_key.set(preset_keys[(idx + d) % len(preset_keys)])
            return "break"

        tk.Button(root, text="決定して次へ", font=("Meiryo", 24, "bold"), bg="white", command=confirm, padx=50, pady=10).pack(pady=30)
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_whisper_model():
        root = tk.Tk()
        root.title("ActionDescription - Whisperモデル選択")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="lightblue")

        selected_model = tk.StringVar(value=DEFAULT_WHISPER_MODEL_NAME)
        result = [None]
        model_names = ["small", "turbo", "large"]

        tk.Label(root, text="音声認識モデルを選択してください", font=("Meiryo", 36, "bold"), bg="lightblue").pack(pady=(60, 20))
        model_frame = tk.Frame(root, bg="white", padx=50, pady=30)
        model_frame.pack(pady=10)
        for m_name, l_txt in [
            ("small", "Small (標準モード：比較的高速で実用的な認識精度)"),
            ("turbo", "Turbo (高速モード：Enter後の待機時間を短くしたい場合)"),
            ("large", "Large (高精度モード：待ち時間が長くても精度を優先)")
        ]:
            tk.Radiobutton(
                model_frame, text=l_txt, variable=selected_model, value=m_name,
                font=("Meiryo", 20), bg="white", activebackground="white", anchor="w"
            ).pack(anchor="w", padx=20, pady=8)

        def confirm(e=None):
            result[0] = selected_model.get()
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        def move_sel(d):
            idx = model_names.index(selected_model.get())
            selected_model.set(model_names[(idx + d) % len(model_names)])
            return "break"

        tk.Button(root, text="決定して次へ", font=("Meiryo", 24, "bold"), bg="white", command=confirm, padx=50, pady=10).pack(pady=30)
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_hint_settings():
        root = tk.Tk()
        root.title("ActionDescription - ヒント・制限時間設定")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="lightblue")

        has_hint = tk.BooleanVar(value=True)
        time_var = tk.StringVar(value="15")
        result = [None]

        tk.Label(root, text="ヒント機能および制限時間の設定", font=("Meiryo", 36, "bold"), bg="lightblue").pack(pady=(40, 10))
        settings_frame = tk.Frame(root, bg="white", padx=50, pady=25)
        settings_frame.pack(pady=10)

        for val, lbl in [
            (True, "ヒントあり (1回目不正解時に聴覚ヒントを提示し再録音を実施)"),
            (False, "ヒントなし (各試行1回のみの回答で完了)")
        ]:
            tk.Radiobutton(
                settings_frame, text=lbl, variable=has_hint, value=val,
                font=("Meiryo", 18), bg="white", activebackground="white", anchor="w"
            ).pack(anchor="w", padx=40, pady=5)

        tk.Frame(settings_frame, height=2, bg="lightgray").pack(fill="x", pady=20)
        time_entry_frame = tk.Frame(settings_frame, bg="white")
        time_entry_frame.pack(anchor="w", padx=40, pady=5)
        tk.Entry(time_entry_frame, textvariable=time_var, font=("Meiryo", 20), width=6, justify="center").pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(time_entry_frame, text="秒（制限時間）", font=("Meiryo", 18), bg="white").pack(side=tk.LEFT)

        def confirm(e=None):
            try:
                sec = int(time_var.get().strip())
                if sec <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("入力エラー", "制限時間は正の整数で入力してください。")
                return "break"
            result[0] = (has_hint.get(), sec)
            root.destroy()
            return "break"

        def cancel(e=None):
            task_aborted.set()
            root.destroy()
            return "break"

        tk.Button(root, text="課題を開始", font=("Meiryo", 24, "bold"), bg="white", command=confirm, padx=50, pady=10).pack(pady=20)
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        root.bind_all("<Up>", lambda e: has_hint.set(True))
        root.bind_all("<Down>", lambda e: has_hint.set(False))
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def instruction(text):
        if task_aborted.is_set():
            return False
        r = tk.Tk()
        r.title("インストラクション")
        r.attributes("-fullscreen", True)
        r.attributes("-topmost", True)
        r.configure(bg="lightblue")
        closed = [False]
        tk.Label(r, text=text, font=("Meiryo", 42), bg="lightblue", justify="center").pack(expand=True)

        def close(e=None):
            closed[0] = True
            r.destroy()
            return "break"

        def abort_inst(e=None):
            task_aborted.set()
            closed[0] = False
            r.destroy()
            return "break"

        r.bind_all("<Return>", close)
        r.bind_all("<KP_Enter>", close)
        r.bind_all("<space>", close)
        r.bind_all("<Escape>", abort_inst)
        force_window_focus(r)
        r.mainloop()
        return closed[0] and not task_aborted.is_set()

    def kana(s):
        return "".join(chr(ord(c) - 96) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s.strip()).replace("ー", "")

    def action_verb(s):
        if not JANOME_AVAILABLE:
            return s.strip()
        try:
            ts = list(Tokenizer().tokenize(s.strip()))
            main_verbs = []
            for t in ts:
                pos = t.part_of_speech.split(",")
                if pos[0] == "動詞" and (pos[1] if len(pos) > 1 else "") != "非自立":
                    main_verbs.append(t.base_form)
            if main_verbs:
                return main_verbs[-1]
            vs = [t for t in ts if t.part_of_speech.split(",")[0] == "動詞"]
            return vs[-1].base_form if vs else (ts[-1].base_form if ts else s.strip())
        except Exception:
            return s.strip()

    def verb_reading(v):
        if not JANOME_AVAILABLE:
            return kana(v)
        try:
            ts = list(Tokenizer().tokenize(v))
            t = next((x for x in ts if x.part_of_speech.split(",")[0] == "動詞"), ts[0] if ts else None)
            return kana(t.reading if t else v)
        except Exception:
            return kana(v)

    def pre_verb_hint(s):
        if not JANOME_AVAILABLE:
            return kana(s)
        try:
            s = s.strip().rstrip(".").rstrip("。")
            tokens = list(Tokenizer().tokenize(s))
            target_verb = action_verb(s)
            last_verb_idx = -1
            for idx, t in enumerate(tokens):
                if t.base_form == target_verb or t.surface == target_verb:
                    last_verb_idx = idx
                    break
            target_tokens = tokens if last_verb_idx == -1 else tokens[:last_verb_idx]
            hint_parts = []
            current = []
            for t in target_tokens:
                pos = t.part_of_speech.split(",")
                reading = t.reading if (t.reading and t.reading != "*") else t.surface
                current.append(kana(reading))
                if pos[0] == "助詞" and (pos[1] if len(pos) > 1 else "") in ["格助詞", "副助詞", "係助詞"]:
                    hint_parts.append("".join(current))
                    current = []
            if current:
                hint_parts.append("".join(current))
            hint_text = " ".join(x for x in hint_parts if x)
            return hint_text if hint_text else kana(s)
        except Exception:
            return s.strip()

    def correct(text, target, answer):
        if not text.strip() or not target.strip():
            return False
        negative_keywords = ["ない", "なかった", "ません", "ませんでした", "ず", "ぬ", "ん"]
        if not any(n in answer for n in negative_keywords) and any(n in text for n in negative_keywords):
            return False
        b = kana(target)
        rd = verb_reading(target)
        if JANOME_AVAILABLE:
            try:
                for t in Tokenizer().tokenize(text.strip()):
                    x = [kana(t.surface), kana(t.base_form), kana(t.reading)]
                    if t.base_form == target or b in x or (rd and rd in x):
                        return True
                return False
            except Exception:
                pass
        x = kana(text)
        return b in x or rd in x

    def tts(text, path):
        q = lambda x: "'" + os.path.abspath(x).replace("'", "''") + "'"
        ps = f"Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;$s.SetOutputToWaveFile({q(path)});$s.Speak('{text.replace(chr(39), chr(39)*2)}');$s.Dispose();"
        try:
            subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], capture_output=True, text=True, check=True, timeout=15)
            return os.path.exists(path) and os.path.getsize(path) > 100
        except Exception:
            return False

    def click():
        n = max(1, int(FS * click_duration))
        t = np.arange(n) / FS
        return (click_volume * np.sin(2 * np.pi * click_frequency * t) * np.linspace(1, 0, n)).astype(np.float32)

    class Recorder:
        def __init__(self, th):
            self.th = th
            self.buf = []
            self.active = threading.Event()
            self.stop = threading.Event()
            self.ready = threading.Event()
            self.start_time = None
            self.rt = None
            self.thread = None

        def start(self):
            def cb(x, f, ti, status):
                a = x.copy()
                if self.active.is_set():
                    self.buf.append(a)
                if self.rt is None and self.start_time and float(np.abs(a).max()) > self.th:
                    self.rt = time.perf_counter() - self.start_time

            def mon():
                try:
                    with sd.InputStream(samplerate=FS, channels=1, callback=cb, blocksize=256, dtype="float32"):
                        self.ready.set()
                        while not self.stop.is_set():
                            time.sleep(0.005)
                except Exception:
                    self.ready.set()

            self.thread = threading.Thread(target=mon, daemon=True)
            self.thread.start()
            self.ready.wait(3)

        def begin(self):
            self.buf = []
            self.rt = None
            self.start_time = time.perf_counter()
            self.active.set()

        def end(self):
            self.active.clear()
            try:
                return np.concatenate(self.buf, axis=0) if self.buf else None
            except Exception:
                return None

        def close(self):
            self.active.clear()
            self.stop.set()
            if self.thread:
                self.thread.join(3)

    # --- 設定画面 ---
    dir_result = select_stimulus_directory(base_img_folder)
    if dir_result is None or task_aborted.is_set():
        return
    img_folder, selected_subdir_name = dir_result

    th_result = select_threshold()
    if th_result is None or task_aborted.is_set():
        return
    threshold_level, threshold_val = th_result

    model_name = select_whisper_model()
    if model_name is None or task_aborted.is_set():
        return

    settings_result = select_hint_settings()
    if settings_result is None or task_aborted.is_set():
        return
    enable_hint, task_duration = settings_result

    files = images(img_folder)
    if not files:
        messagebox.showerror("エラー", f"刺激画像が見つかりません:\n{img_folder}")
        return

    whisper_model = load_whisper_cached(model_name)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, folder, datetime.datetime.now().strftime("%Y%m%d"))
    os.makedirs(date_dir, exist_ok=True)

    hint_tag = "hintON" if enable_hint else "hintOFF"
    subdir_tag = f"_{selected_subdir_name}" if selected_subdir_name else ""
    prefix = f"Action_Description{subdir_tag}_{hint_tag}_{stamp}_{folder}"
    out = os.path.join(date_dir, prefix)
    os.makedirs(out, exist_ok=True)

    def recognize(p):
        return transcribe_audio_with_whisper(whisper_model, p, language="ja", task="transcribe", temperature=[0.0, 0.2, 0.4])["text"].strip()

    results = []
    for i, (n, f, a) in enumerate(files, start=1):
        if task_aborted.is_set():
            break
        if not instruction(f"Enterキーを押してください\n\n（試行 {i}/{len(files)}）"):
            break
        if task_aborted.is_set():
            break

        path = os.path.join(img_folder, f)
        target = action_verb(a)
        r = {
            "stimulus_dir": selected_subdir_name,
            "threshold_level": threshold_level,
            "threshold_value": threshold_val,
            "hint_enabled": enable_hint,
            "max_duration_sec": task_duration,
            "trial_num": n,
            "image_file": os.path.basename(path),
            "answer_sentence": a,
            "target_action_verb": target,
            "attempt1_rt_sec": "", "attempt1_result": "", "attempt1_recognized": "", "attempt1_timeout": "",
            "cue_type": "", "cue_text": "",
            "attempt2_rt_sec": "", "attempt2_result": "", "attempt2_recognized": "", "attempt2_timeout": "",
            "final_result": "", "final_recognized": "", "audio_file": ""
        }

        rec_msg = f"【録音中】画面の動作を声に出して説明してください。終わったら Enter / Space キーを押してください（制限時間: {task_duration}秒 / Escで終了）。"
        asy_msg = "【音声認識中】音声認識中です。しばらくお待ちください..."
        tmp1 = os.path.join(out, f"_temp_trial{n:02d}_attempt1.wav")
        tmp2 = os.path.join(out, f"_temp_trial{n:02d}_attempt2.wav")
        cuefile = os.path.join(out, f"_temp_trial{n:02d}_cue.wav")
        rec = None

        try:
            root = tk.Tk()
            root.title("Action Description")
            root.attributes("-fullscreen", True)
            root.attributes("-topmost", True)
            root.configure(bg="white")

            status_label = tk.Label(root, text=rec_msg, font=("Meiryo", 20, "bold"), fg="white", bg="red", pady=16)
            status_label.pack(fill=tk.X, side=tk.BOTTOM)

            def set_status(txt, bg="gray"):
                try:
                    if root.winfo_exists() and status_label.winfo_exists():
                        status_label.config(text=txt, bg=bg)
                        root.update_idletasks()
                        root.update()
                except Exception:
                    pass

            im = Image.open(path)
            im.thumbnail((root.winfo_screenwidth() - 60, max(200, root.winfo_screenheight() - 120)), Image.Resampling.LANCZOS)
            x = ImageTk.PhotoImage(im)
            lab = tk.Label(root, image=x, bg="white")
            lab.image = x
            lab.pack(expand=True, fill=tk.BOTH)
            root.update()
            force_window_focus(root)

            rec = Recorder(threshold_val)
            rec.start()

            def rec_attempt(play_cue=False):
                rec.begin()
                set_status(rec_msg, "red")
                if play_cue:
                    winsound.PlaySound(cuefile, winsound.SND_ASYNC | winsound.SND_FILENAME)
                done = [False]
                to_f = [False]

                def fin(reason):
                    if not done[0]:
                        done[0] = True
                        rec.active.clear()
                        if reason in ("key", "timeout"):
                            set_status(asy_msg, "gray")

                def on_k(e=None):
                    if time.perf_counter() - rec.start_time >= 0.2:
                        fin("key")
                    return "break"

                def on_e(e=None):
                    task_aborted.set()
                    fin("abort")
                    return "break"

                for seq in ("<Return>", "<KP_Enter>", "<space>"):
                    root.bind_all(seq, on_k)
                root.bind_all("<Escape>", on_e)
                force_window_focus(root)

                while not done[0] and root.winfo_exists() and not task_aborted.is_set():
                    root.update()
                    root.update_idletasks()
                    if time.perf_counter() - rec.start_time >= task_duration:
                        to_f[0] = True
                        fin("timeout")
                        break
                    time.sleep(0.01)
                return rec.end(), rec.rt, to_f[0]

            a1, rt1, to1 = rec_attempt(False)
            if task_aborted.is_set():
                root.destroy()
                break

            r["attempt1_rt_sec"] = f"{rt1:.3f}" if rt1 is not None else ""
            r["attempt1_timeout"] = to1
            text1 = ""
            if to1:
                res1 = "タイムアウト"
            elif a1 is None:
                res1 = "反応なし"
            elif float(np.abs(a1).max()) < threshold_val:
                res1 = "無音"
            else:
                sf.write(tmp1, a1, FS)
                try:
                    text1 = recognize(tmp1)
                    res1 = "正解" if correct(text1, target, a) else "不正解"
                except Exception:
                    res1 = "音声認識エラー"

            r["attempt1_result"] = res1
            r["attempt1_recognized"] = text1
            safe = safe_filename_part(a)
            final = os.path.join(out, f"{prefix}_{n:02d}_{safe}.wav")

            if res1 == "正解" or not enable_hint:
                if a1 is not None:
                    sf.write(final, a1, FS)
                r.update(audio_file=final, final_result=res1, final_recognized=text1)
                root.destroy()
                results.append(r)
                continue

            cue = pre_verb_hint(a)
            r["cue_type"] = "pre_verb_bunsetsu_reading"
            r["cue_text"] = cue
            made = tts(cue, cuefile)

            a2, rt2, to2 = rec_attempt(made)
            if task_aborted.is_set():
                root.destroy()
                break

            r["attempt2_rt_sec"] = f"{rt2:.3f}" if rt2 is not None else ""
            r["attempt2_timeout"] = to2
            text2 = ""
            if to2:
                res2 = "タイムアウト"
            elif a2 is None:
                res2 = "反応なし"
            elif float(np.abs(a2).max()) < threshold_val:
                res2 = "無音"
            else:
                sf.write(tmp2, a2, FS)
                try:
                    text2 = recognize(tmp2)
                    res2 = "正解" if correct(text2, target, a) else "不正解"
                except Exception:
                    res2 = "音声認識エラー"

            r["attempt2_result"] = res2
            r["attempt2_recognized"] = text2
            if a1 is not None and a2 is not None:
                sf.write(final, np.concatenate([a1.flatten(), click(), a2.flatten()]), FS)
                r["audio_file"] = final
            elif a2 is not None:
                sf.write(final, a2, FS)
                r["audio_file"] = final

            r["final_result"] = "cue後正解" if res2 == "正解" else f"cue後{res2}"
            r["final_recognized"] = text2
            root.destroy()
            results.append(r)
        finally:
            if rec:
                rec.close()
            for p in (tmp1, tmp2, cuefile):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

    fields = [
        "stimulus_dir",
        "threshold_level", "threshold_value",
        "hint_enabled", "max_duration_sec",
        "trial_num", "image_file", "answer_sentence", "target_action_verb",
        "attempt1_rt_sec", "attempt1_result", "attempt1_recognized", "attempt1_timeout",
        "cue_type", "cue_text",
        "attempt2_rt_sec", "attempt2_result", "attempt2_recognized", "attempt2_timeout",
        "final_result", "final_recognized", "audio_file"
    ]
    csvfile = os.path.join(out, f"{prefix}_action_description_results.csv")
    with open(csvfile, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


# ==============================================================================
# 3. Description（情景画説明課題）
# ==============================================================================

def run_description_task(subject_id, subject_name):
    base_img_folder = os.path.join(STIMULI_ROOT_DIR, "Description")
    silence_threshold_options = [
        (0.02, "0.02（低：感度高・小声やマイクが遠い場合）"),
        (0.08, "0.08（中：標準・初期選択）"),
        (0.12, "0.12（高：感度低・環境音や雑音を拾いにくくする場合）"),
    ]
    pos_order = [
        "名詞", "動詞", "形容詞", "形容動詞", "副詞", "連体詞",
        "接続詞", "助詞", "助動詞", "感動詞", "接頭詞", "フィラー", "その他"
    ]

    def get_description_images(folder_path):
        image_files = []
        if not os.path.exists(folder_path):
            return image_files
        for filename in os.listdir(folder_path):
            name, ext = os.path.splitext(filename)
            if ext.lower() not in (".jpg", ".jpeg", ".png") or "_" not in name:
                continue
            num_part, stimulus_name = name.split("_", 1)
            if num_part.isdigit():
                image_files.append((int(num_part), filename, stimulus_name))
        image_files.sort(key=lambda x: x[0])
        return image_files

    def select_stimulus_directory(base_dir):
        if not os.path.isdir(base_dir):
            return base_dir, ""
        subdirs = sorted(
            [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and not d.startswith(".")],
            key=lambda s: s.lower()
        )
        if not subdirs:
            return base_dir, ""

        root = tk.Tk()
        root.title("Description - 刺激ディレクトリ選択")
        root.configure(bg="lightgreen")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)

        selected_dir = tk.StringVar(value=subdirs[0])
        result = [None]

        container = tk.Frame(root, bg="lightgreen")
        container.pack(fill=tk.BOTH, expand=True, padx=80, pady=40)
        tk.Label(container, text="【刺激ディレクトリの選択】", font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=(0, 10))
        tk.Label(container, text=f"基準フォルダ: {base_dir}", font=("Meiryo", 15), bg="lightgreen", fg="darkgreen").pack(pady=(0, 20))

        list_card = tk.Frame(container, bg="white", padx=30, pady=20)
        list_card.pack(fill=tk.BOTH, expand=True, padx=120, pady=5)
        canvas = tk.Canvas(list_card, bg="white", highlightthickness=0)
        scrollbar = tk.Scrollbar(list_card, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="white")
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for idx, folder_name in enumerate(subdirs, start=1):
            img_count = len(get_description_images(os.path.join(base_dir, folder_name)))
            prefix_num = f"{idx}. " if idx <= 9 else ""
            tk.Radiobutton(
                scrollable_frame,
                text=f"{prefix_num}{folder_name}   （情景画: {img_count}枚）",
                variable=selected_dir,
                value=folder_name,
                font=("Meiryo", 18, "bold"),
                bg="white",
                activebackground="white",
                anchor="w"
            ).pack(anchor="w", padx=10, pady=6)

        btn_frame = tk.Frame(container, bg="lightgreen")
        btn_frame.pack(pady=(20, 10))

        def confirm(e=None):
            result[0] = (os.path.join(base_dir, selected_dir.get()), selected_dir.get())
            root.destroy()
            return "break"

        def cancel(e=None):
            result[0] = None
            root.destroy()
            return "break"

        def move_sel(d):
            idx = subdirs.index(selected_dir.get())
            selected_dir.set(subdirs[(idx + d) % len(subdirs)])
            return "break"

        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        for n_key in range(1, min(len(subdirs), 9) + 1):
            root.bind_all(str(n_key), lambda e, t=subdirs[n_key - 1]: selected_dir.set(t))
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)

        tk.Button(btn_frame, text="決定して次へ (Enter)", command=confirm, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_frame, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_silence_threshold():
        root = tk.Tk()
        root.title("Description - 無音判定閾値 選択")
        root.configure(bg="lightgreen")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)

        selected_val = tk.DoubleVar(value=0.08)
        result = [None]
        preset_vals = [opt[0] for opt in silence_threshold_options]

        container = tk.Frame(root, bg="lightgreen")
        container.pack(expand=True)
        tk.Label(container, text="【無音判定閾値の選択】", font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=(0, 15))
        th_frame = tk.Frame(container, bg="white", padx=40, pady=30)
        th_frame.pack(pady=10)
        for val, lbl in silence_threshold_options:
            tk.Radiobutton(
                th_frame, text=lbl, variable=selected_val, value=val,
                font=("Meiryo", 18, "bold"), bg="white", activebackground="white", anchor="w"
            ).pack(anchor="w", padx=10, pady=10)

        def confirm(e=None):
            result[0] = float(selected_val.get())
            root.destroy()
            return "break"

        def cancel(e=None):
            result[0] = None
            root.destroy()
            return "break"

        def move_sel(d):
            idx = min(range(len(preset_vals)), key=lambda i: abs(preset_vals[i] - float(selected_val.get())))
            selected_val.set(preset_vals[(idx + d) % len(preset_vals)])
            return "break"

        btn_frame = tk.Frame(container, bg="lightgreen")
        btn_frame.pack(pady=40)
        tk.Button(btn_frame, text="決定して次へ (Enter)", command=confirm, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_frame, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_model():
        root = tk.Tk()
        root.title("Description - Whisper モデル選択")
        root.configure(bg="lightgreen")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)

        selected_model = tk.StringVar(value=DEFAULT_WHISPER_MODEL_NAME)
        result = [None]
        model_values = ["small", "turbo", "large"]

        container = tk.Frame(root, bg="lightgreen")
        container.pack(expand=True)
        tk.Label(container, text="【Whisper 音声認識モデルの選択】", font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=(0, 15))
        model_frame = tk.Frame(container, bg="white", padx=40, pady=30)
        model_frame.pack(pady=10)
        for m_name, lbl, desc in [
            ("small", "Small", "速度と精度のバランスを重視"),
            ("turbo", "Turbo", "高速処理向け（初期選択）"),
            ("large", "Large", "高精度、処理時間・必要メモリは大きい"),
        ]:
            f = tk.Frame(model_frame, bg="white")
            f.pack(fill="x", pady=10)
            tk.Radiobutton(f, text=lbl, variable=selected_model, value=m_name, font=("Meiryo", 18, "bold"), bg="white", width=12, anchor="w").pack(side="left", padx=(0, 20))
            tk.Label(f, text=desc, font=("Meiryo", 14), bg="white", fg="gray").pack(side="left")

        def confirm(e=None):
            result[0] = selected_model.get()
            root.destroy()
            return "break"

        def cancel(e=None):
            result[0] = None
            root.destroy()
            return "break"

        def move_sel(d):
            idx = model_values.index(selected_model.get())
            selected_model.set(model_values[(idx + d) % len(model_values)])
            return "break"

        btn_frame = tk.Frame(container, bg="lightgreen")
        btn_frame.pack(pady=40)
        tk.Button(btn_frame, text="このモデルで開始 (Enter)", command=confirm, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_frame, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Up>", lambda e: move_sel(-1))
        root.bind_all("<Down>", lambda e: move_sel(1))
        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def select_duration():
        root = tk.Tk()
        root.title("Description - 制限時間設定")
        root.configure(bg="lightgreen")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)

        duration_var = tk.StringVar(value="300")
        result = [None]

        container = tk.Frame(root, bg="lightgreen")
        container.pack(expand=True)
        tk.Label(container, text="【課題制限時間の設定】", font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=(0, 15))
        input_frame = tk.Frame(container, bg="white", padx=50, pady=30)
        input_frame.pack(pady=10)
        tk.Entry(input_frame, textvariable=duration_var, font=("Meiryo", 24), width=8, justify="center").pack(side=tk.LEFT, padx=(0, 15))
        tk.Label(input_frame, text="秒", font=("Meiryo", 22, "bold"), bg="white").pack(side=tk.LEFT)

        def confirm(e=None):
            try:
                val = int(duration_var.get().strip())
                if val <= 0:
                    raise ValueError
                result[0] = val
                root.destroy()
            except ValueError:
                messagebox.showerror("入力エラー", "制限時間は正の整数で入力してください。")
            return "break"

        def cancel(e=None):
            result[0] = None
            root.destroy()
            return "break"

        btn_frame = tk.Frame(container, bg="lightgreen")
        btn_frame.pack(pady=40)
        tk.Button(btn_frame, text="決定して次へ (Enter)", command=confirm, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_frame, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Return>", confirm)
        root.bind_all("<KP_Enter>", confirm)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return result[0]

    def show_start_instruction():
        root = tk.Tk()
        root.title("開始インストラクション")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightgreen")
        tk.Label(
            root,
            text=(
                "【情景画説明課題】\n\n"
                "表示される絵を見て、\n"
                "できるだけ詳しく説明してください。\n\n"
                "話し終わったら Enter キーを押してください。\n"
                "（途中で終了する場合は Esc キーを押してください）\n\n"
                "準備ができたら Enter キーを押してください。"
            ),
            font=("Meiryo", 36, "bold"),
            bg="lightgreen",
            justify="center"
        ).pack(expand=True)
        started = [False]

        def start_task(e=None):
            started[0] = True
            root.destroy()
            return "break"

        def cancel_task(e=None):
            started[0] = False
            root.destroy()
            return "break"

        root.bind_all("<Return>", start_task)
        root.bind_all("<KP_Enter>", start_task)
        root.bind_all("<Escape>", cancel_task)
        force_window_focus(root)
        root.mainloop()
        return started[0]

    def analyze_discourse(transcription_result, rec_sec):
        full_text = transcription_result.get("text", "").strip()
        utterances = transcription_result.get("utterances", [])
        rec_min = rec_sec / 60.0 if rec_sec > 0 else 0.0
        empty_counts = {pos: 0 for pos in pos_order}
        empty_ratios = {pos: 0.0 for pos in pos_order}

        if not full_text or not JANOME_AVAILABLE:
            return {
                "全文": full_text if full_text else "（無音または認識結果なし）",
                "総発話数": len(utterances) if full_text else 0,
                "総単語数": 0, "異なり単語数": 0, "平均発話長": 0,
                "TTR": 0, "Brunet": 0,
                "録音時間_s": round(rec_sec, 3),
                "録音時間_min": round(rec_min, 4),
                "発話速度_words_per_min": 0,
                "発話速度_words_per_sec": 0,
                "品詞別語数": empty_counts,
                "品詞別割合": empty_ratios
            }

        tokens = list(Tokenizer().tokenize(full_text))
        content_tokens = [t for t in tokens if t.part_of_speech.split(",")[0] != "記号"]
        words = [t.surface for t in content_tokens]
        pos_tags = [t.part_of_speech.split(",")[0] for t in content_tokens]
        base_forms = [t.base_form for t in content_tokens]

        total_words = len(words)
        unique_words = len(set(base_forms))
        pos_counts = {pos: 0 for pos in pos_order}
        for pos in pos_tags:
            pos_counts[pos if pos in pos_counts else "その他"] += 1

        pos_ratios = {
            pos: round((cnt / total_words) * 100, 1) if total_words > 0 else 0.0
            for pos, cnt in pos_counts.items()
        }
        total_utt = len(utterances) if utterances else 1
        avg_len = total_words / total_utt if total_utt > 0 else 0
        ttr = unique_words / total_words if total_words > 0 else 0
        brunet = total_words ** (unique_words ** -0.165) if total_words > 0 and unique_words > 0 else 0

        return {
            "全文": full_text,
            "総発話数": total_utt,
            "総単語数": total_words,
            "異なり単語数": unique_words,
            "平均発話長": round(avg_len, 2),
            "TTR": round(ttr, 4),
            "Brunet": round(brunet, 4),
            "録音時間_s": round(rec_sec, 3),
            "録音時間_min": round(rec_min, 4),
            "発話速度_words_per_min": round(total_words / rec_min, 2) if rec_min > 0 else 0,
            "発話速度_words_per_sec": round(total_words / rec_sec, 3) if rec_sec > 0 else 0,
            "品詞別語数": pos_counts,
            "品詞別割合": pos_ratios
        }

    # --- 設定フロー ---
    dir_info = select_stimulus_directory(base_img_folder)
    if dir_info is None:
        return
    img_folder, selected_subdir_name = dir_info

    silence_threshold = select_silence_threshold()
    if silence_threshold is None:
        return

    model_name = select_model()
    if model_name is None:
        return

    max_duration = select_duration()
    if max_duration is None:
        return

    image_files = get_description_images(img_folder)
    if not image_files:
        messagebox.showerror("エラー", f"情景画が見つかりませんでした:\n{img_folder}")
        return

    whisper_model = load_whisper_cached(model_name)
    if not show_start_instruction():
        return

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    subdir_tag = f"_{selected_subdir_name}" if selected_subdir_name else ""
    subject_folder = f"{subject_id}_{subject_name}" if subject_name else subject_id
    file_prefix = f"Description{subdir_tag}_{timestamp}_{subject_folder}"
    date_dir = os.path.join(RESULTS_DIR, subject_folder, datetime.datetime.now().strftime("%Y%m%d"))
    output_dir = os.path.join(date_dir, file_prefix)
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    for index, (trial_number, image_filename, stimulus_name) in enumerate(image_files, start=1):
        image_path = os.path.join(img_folder, image_filename)
        audio_file = os.path.join(output_dir, f"{file_prefix}_trial{trial_number:02d}_recorded_speech.wav")
        txt_file = os.path.join(output_dir, f"{file_prefix}_trial{trial_number:02d}_analysis_result.txt")

        audio_buffer = []
        rec_active = threading.Event()
        stream_ready = threading.Event()
        stop_rec = threading.Event()
        aborted = [False]
        timed_out = [False]

        def audio_mon():
            def cb(indata, frames, ti, st):
                if rec_active.is_set():
                    audio_buffer.append(indata.copy())
            try:
                with sd.InputStream(samplerate=FS, channels=1, callback=cb, blocksize=512, dtype="float32"):
                    stream_ready.set()
                    while not stop_rec.is_set():
                        time.sleep(0.005)
            except Exception:
                stream_ready.set()

        th_thread = threading.Thread(target=audio_mon, daemon=True)
        th_thread.start()
        stream_ready.wait(timeout=3)

        root = tk.Tk()
        root.title("情景画説明課題")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="white")

        pil_im = Image.open(image_path)
        tk_im = ImageTk.PhotoImage(pil_im)
        lbl = tk.Label(root, image=tk_im, bg="white")
        lbl.image = tk_im
        lbl.pack(expand=True, fill=tk.BOTH)

        status_label = tk.Label(
            root,
            text="【録音中】絵をできるだけ詳しく説明してください。\n終了時は Enter キー、中断時は Esc キーを押してください。",
            font=("Meiryo", 22, "bold"), fg="white", bg="red", pady=18
        )
        status_label.pack(fill=tk.X, side=tk.BOTTOM)
        root.update()
        rec_active.set()

        def close_w():
            stop_rec.set()
            try:
                root.destroy()
            except Exception:
                pass

        def end_rec(e=None):
            if not stop_rec.is_set():
                close_w()

        def abort_t(e=None):
            if not stop_rec.is_set():
                aborted[0] = True
                close_w()

        def on_to():
            if not stop_rec.is_set():
                timed_out[0] = True
                close_w()

        root.bind_all("<Return>", end_rec)
        root.bind_all("<KP_Enter>", end_rec)
        root.bind_all("<Escape>", abort_t)
        root.after(int(max_duration * 1000), on_to)
        force_window_focus(root)
        root.mainloop()

        stop_rec.set()
        th_thread.join(timeout=2)

        if aborted[0]:
            break
        if not audio_buffer:
            continue

        sf.write(audio_file, np.concatenate(audio_buffer, axis=0), FS)

        # 無音チェック＆文字起こし（完全無音 1e-4 以下のみスキップし、微小音でも文字起こしを試行）
        data_chk, _ = sf.read(audio_file, dtype="float32")
        peak_amp = float(np.abs(data_chk).max()) if data_chk is not None and len(data_chk) > 0 else 0.0
        if peak_amp <= 1e-4:
            trans = {"text": "", "utterances": []}
            trans_status = f"無音スキップ（最大振幅 {peak_amp:.6f} <= 1e-4）"
        else:
            if peak_amp < silence_threshold:
                trans_status = f"閾値未満だが文字起こし実行（最大振幅 {peak_amp:.5f} < 閾値 {silence_threshold}）"
            else:
                trans_status = "正常"
            res = transcribe_audio_with_whisper(
                whisper_model, audio_file, language="ja", task="transcribe",
                temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False,
                no_speech_threshold=0.6, compression_ratio_threshold=2.0
            )
            utts = [s["text"].strip() for s in res.get("segments", []) if s.get("text", "").strip()]
            ft = " ".join(utts).strip() or res.get("text", "").strip()
            for ph in ["ご視聴ありがとうございました", "ご清聴ありがとうございました", "ありがとうございました", "ご視聴", "Thank you for watching", "Thanks for watching"]:
                ft = ft.replace(ph, "")
            trans = {"text": ft.strip(), "utterances": utts if utts else ([ft.strip()] if ft.strip() else [])}

        info = sf.info(audio_file)
        rec_sec = round(info.frames / info.samplerate, 3) if info.samplerate > 0 else 0.0
        analysis = analyze_discourse(trans, rec_sec)

        trial_res = {
            "trial": trial_number,
            "image": image_filename,
            "audio": audio_file,
            "timed_out": timed_out[0],
            "peak_amplitude": peak_amp,
            "transcription_status": trans_status,
            "analysis": analysis
        }
        all_results.append(trial_res)

        with open(txt_file, "w", encoding="utf-8") as f:
            m_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            an = analysis
            f.write("==================================================\n")
            f.write("          情景画説明課題 分析結果\n")
            f.write("==================================================\n\n")
            f.write(f"被験者ID: {subject_id}\n")
            f.write(f"被験者名: {subject_name}\n")
            f.write(f"測定日時: {m_time}\n")
            f.write(f"刺激ディレクトリ: {selected_subdir_name}\n")
            f.write(f"Whisperモデル: {model_name}\n")
            f.write(f"最大制限時間_s: {max_duration}\n")
            f.write(f"無音判定閾値: {silence_threshold}\n")
            f.write(f"録音最大振幅: {peak_amp:.6f}\n")
            f.write(f"文字起こし状態: {trans_status}\n")
            f.write(f"試行番号: {trial_number}\n")
            f.write(f"刺激名: {stimulus_name}\n")
            f.write(f"刺激画像: {image_filename}\n")
            f.write(f"タイムアウト: {'はい' if timed_out[0] else 'いいえ'}\n\n")
            f.write("■ 全文\n")
            f.write(f"{an['全文']}\n\n")
            f.write("■ 基本指標・発話指標\n")
            f.write(f"総発話数: {an['総発話数']}\n")
            f.write(f"総単語数: {an['総単語数']}\n")
            f.write(f"異なり単語数: {an['異なり単語数']}\n")
            f.write(f"平均発話長: {an['平均発話長']}\n")
            f.write(f"TTR: {an['TTR']}\n")
            f.write(f"Brunet: {an['Brunet']}\n")
            f.write(f"録音時間_s: {an['録音時間_s']}\n")
            f.write(f"録音時間_min: {an['録音時間_min']}\n")
            f.write(f"発話速度_words_per_min: {an['発話速度_words_per_min']}\n")
            f.write(f"発話速度_words_per_sec: {an['発話速度_words_per_sec']}\n\n")
            f.write("■ 品詞別語数・割合\n")
            for pos in pos_order:
                cnt = an["品詞別語数"].get(pos, 0)
                ratio = an["品詞別割合"].get(pos, 0.0)
                f.write(f"  {pos}: {cnt} 語 ({ratio}%)\n")

    # 統合CSV保存
    total_csv = os.path.join(output_dir, f"{file_prefix}_total.csv")
    headers = [
        "被験者ID", "被験者名", "測定日時", "刺激ディレクトリ", "Whisperモデル",
        "最大制限時間_s", "無音判定閾値", "試行番号", "刺激名", "刺激画像ファイル",
        "タイムアウト", "被験者録音名", "全文", "総発話数", "総単語数", "異なり単語数",
        "平均発話長", "TTR", "Brunet", "録音時間_s", "録音時間_min",
        "発話速度_words_per_min", "発話速度_words_per_sec"
    ] + [f"{p}_語数" for p in pos_order] + [f"{p}_割合(%)" for p in pos_order]

    m_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(total_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for res in all_results:
            an = res["analysis"]
            row = [
                subject_id, subject_name, m_time, selected_subdir_name, model_name,
                max_duration, silence_threshold, res["trial"], os.path.splitext(res["image"])[0], res["image"],
                "はい" if res["timed_out"] else "いいえ", os.path.basename(res["audio"]),
                an["全文"], an["総発話数"], an["総単語数"], an["異なり単語数"],
                an["平均発話長"], an["TTR"], an["Brunet"], an["録音時間_s"], an["録音時間_min"],
                an["発話速度_words_per_min"], an["発話速度_words_per_sec"]
            ]
            row.extend(an["品詞別語数"].get(p, 0) for p in pos_order)
            row.extend(an["品詞別割合"].get(p, 0.0) for p in pos_order)
            writer.writerow(row)


# ==============================================================================
# 4. ReadAloud（音読課題）
# ==============================================================================

def run_read_aloud_task(subject_id, subject_name):
    text_folder = os.path.join(STIMULI_ROOT_DIR, "ReadAloud")
    voice_threshold_options = [
        (0.02, "0.02（低：感度高・小声やマイクが遠い場合）"),
        (0.08, "0.08（中：標準・現行のデフォルト値）"),
        (0.12, "0.12（高：感度低・環境音や雑音を拾いにくくする場合）"),
    ]
    reading_correction_map = {
        "ようしいちめくり": "ようしひとめくり",
        "よーしいちめくり": "ようしひとめくり",
        "よーしひとめくり": "ようしひとめくり",
        "いちめくり": "ひとめくり",
        "りょじん": "たびびと",
        "ぬがせたかたが": "ぬがせたほうが",
        "だんだんいいこころもち": "だんだんよいこころもち",
        "いいこころもち": "よいこころもち",
        "ぬるかな": "あたたかな",
        "ぬるい": "あたたかい",
        "おんかな": "あたたかな",
        "あったかな": "あたたかな",
        "あったかい": "あたたかい",
        "ひさし": "ひざし",
        "いちにん": "ひとり",
        "ににん": "ふたり",
    }

    def clean_ruby_notation(text):
        return re.sub(r"([^［］\[\]]+)[［\[]([^［］\[\]]+)[］\]]", lambda m: m.group(2), text or "")

    def normalize_eval(text):
        if not text:
            return ""
        clean = re.sub(r"[、。！？「」『』（）\(\)・\s｜|／/]", "", clean_ruby_notation(text))
        hira = to_hiragana(clean)
        for wr in sorted(reading_correction_map.keys(), key=len, reverse=True):
            hira = hira.replace(wr, reading_correction_map[wr])
        return hira

    def get_mora_list(hira_text):
        moras = []
        comb = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
        i = 0
        while i < len(hira_text):
            if i + 1 < len(hira_text) and hira_text[i + 1] in comb:
                moras.append(hira_text[i] + hira_text[i + 1])
                i += 2
            else:
                moras.append(hira_text[i])
                i += 1
        return moras

    def count_moras(text):
        clean_t = clean_ruby_notation(text).replace("｜", "").replace("|", "").replace("／", "").replace("/", "")
        return max(1, len(get_mora_list(normalize_eval(clean_t))))

    def evaluate_single_text(stim_txt, trans_txt):
        norm_stim = normalize_eval(stim_txt)
        if not norm_stim:
            return "不正解", 0.0
        clean_tr = trans_txt.replace(" ", "").replace("。", "").replace("、", "")
        if not clean_tr or "（無音" in clean_tr:
            return "不正解", 0.0
        norm_tr = normalize_eval(trans_txt)
        judg = "正解" if (norm_stim == norm_tr) else "不正解"
        t_moras = get_mora_list(norm_stim)
        r_moras = get_mora_list(norm_tr)
        matcher = difflib.SequenceMatcher(None, t_moras, r_moras)
        m_len = sum(tr[2] for tr in matcher.get_matching_blocks())
        acc = min(100.0, round((m_len / len(t_moras)) * 100.0, 1))
        return judg, acc

    def analyze_and_plot_formants(audio_path, out_img):
        if not LIBROSA_AVAILABLE or not PARSELMOUTH_AVAILABLE or not os.path.exists(audio_path):
            return 0.0, ""
        try:
            y, sr = librosa.load(audio_path, sr=FS)
            if len(y) == 0:
                return 0.0, ""
            y_trim, _ = librosa.effects.trim(y, top_db=30)
            if len(y_trim) == 0:
                y_trim = y
            stft = np.abs(librosa.stft(y_trim))
            freqs = librosa.fft_frequencies(sr=sr)
            hf_ratio = round((np.sum(stft[freqs >= 3000, :]) / (np.sum(stft) + 1e-10)) * 100, 2)

            S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
            plt.figure(figsize=(10, 4))
            img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="hz", cmap="viridis", vmin=-80, vmax=0)
            plt.ylim(0, 8000)
            snd = parselmouth.Sound(audio_path)
            formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
            xs = formant.xs()
            f1 = [formant.get_value_at_time(1, t) for t in xs]
            f2 = [formant.get_value_at_time(2, t) for t in xs]
            f3 = [formant.get_value_at_time(3, t) for t in xs]
            plt.scatter(xs, f1, color="red", s=4, label="F1")
            plt.scatter(xs, f2, color="blue", s=4, label="F2")
            plt.scatter(xs, f3, color="green", s=4, label="F3")
            plt.colorbar(img, format="%+2.0f dB")
            plt.title(f"Speech Spectrogram with Formants (High-Freq Ratio: {hf_ratio}%)")
            plt.xlabel("Time (s)")
            plt.ylabel("Frequency (Hz)")
            plt.legend(loc="upper right")
            plt.tight_layout()
            plt.savefig(out_img, dpi=200, bbox_inches="tight")
            plt.close()
            return hf_ratio, os.path.basename(out_img)
        except Exception:
            return 0.0, ""

    def find_sources():
        os.makedirs(text_folder, exist_ok=True)
        files = sorted(os.listdir(text_folder))
        txt_files = [f for f in files if f.lower().endswith(".txt")]
        jpg_files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        jpg_bases = {os.path.splitext(f)[0].lower() for f in jpg_files}
        sources = []
        for f in jpg_files:
            sources.append({"type": "jpg", "filename": f, "label": f"【画像(JPG)】 {f}", "path": os.path.join(text_folder, f)})
        for f in txt_files:
            if os.path.splitext(f)[0].lower() not in jpg_bases:
                sources.append({"type": "txt", "filename": f, "label": f"【テキスト】 {f}", "path": os.path.join(text_folder, f)})
        return sources

    def gui_choice(title, subtitle, items, default_idx=0):
        root = tk.Tk()
        root.title(title)
        root.configure(bg="lightgreen")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        sel = tk.IntVar(value=default_idx)
        res = [None]

        container = tk.Frame(root, bg="lightgreen")
        container.pack(expand=True)
        tk.Label(container, text=title, font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=(0, 15))
        tk.Label(container, text=subtitle, font=("Meiryo", 16), bg="lightgreen", fg="darkgreen").pack(pady=(0, 30))

        card = tk.Frame(container, bg="white", padx=40, pady=25)
        card.pack(pady=10)
        for i, lbl in enumerate(items):
            tk.Radiobutton(card, text=lbl, variable=sel, value=i, font=("Meiryo", 18, "bold"), bg="white", anchor="w").pack(fill="x", pady=8)

        def ok(e=None):
            res[0] = sel.get() if items else None
            root.destroy()
            return "break"

        def cancel(e=None):
            res[0] = None
            root.destroy()
            return "break"

        def mv(d):
            if items:
                sel.set((sel.get() + d) % len(items))
            return "break"

        btn_f = tk.Frame(container, bg="lightgreen")
        btn_f.pack(pady=35)
        tk.Button(btn_f, text="決定して次へ (Enter)", command=ok, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_f, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Up>", lambda e: mv(-1))
        root.bind_all("<Down>", lambda e: mv(1))
        root.bind_all("<Return>", ok)
        root.bind_all("<KP_Enter>", ok)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return res[0]

    th_idx = gui_choice(
        "【音声検知閾値の選択】",
        "発話開始検知に使用する閾値を選択してください。",
        [opt[1] for opt in voice_threshold_options],
        default_idx=1
    )
    if th_idx is None:
        return
    voice_threshold = voice_threshold_options[th_idx][0]

    m_idx = gui_choice(
        "【Whisper 音声認識モデルの選択】",
        "文字起こしに使用するモデルを選択してください。",
        ["Small（標準）", "Turbo（高速・初期選択）", "Large（高精度）"],
        default_idx=1
    )
    if m_idx is None:
        return
    model_name = ["small", "turbo", "large"][m_idx]

    sources = find_sources()
    if not sources:
        messagebox.showerror("エラー", f"stimuli/ReadAloud に刺激ファイルがありません:\n{text_folder}")
        return
    src_idx = gui_choice(
        "【音読課題 刺激ファイルの選択】",
        "使用する刺激ファイルを選択してください。",
        [s["label"] for s in sources],
        default_idx=0
    )
    if src_idx is None:
        return
    selected_source = sources[src_idx]

    if selected_source["type"] == "jpg":
        enable_hints = False
        base_dir = os.path.dirname(selected_source["path"])
        base_name, _ = os.path.splitext(os.path.basename(selected_source["path"]))
        comp_txt = os.path.join(base_dir, base_name + ".txt")
        eval_text = ""
        if os.path.exists(comp_txt):
            with open(comp_txt, "r", encoding="utf-8-sig") as f:
                eval_text = " ".join(l.strip() for l in f if l.strip() and not l.startswith("#"))
        stimuli = [{"type": "jpg", "path": selected_source["path"], "eval_text": eval_text or base_name}]
        default_dur = 300
    else:
        mode_idx = gui_choice(
            "【実験モードの選択】",
            "誤答時の再試行有無を選択してください。",
            ["再試行あり（刺激表示継続）", "1回のみ（再試行なし）"],
            default_idx=0
        )
        if mode_idx is None:
            return
        enable_hints = (mode_idx == 0)
        stimuli = []
        with open(selected_source["path"], "r", encoding="utf-8-sig") as f:
            cur_lines = []
            cur_pref = None
            for raw in f:
                line = raw.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"^(\d+)[_：:\s\t]+(.*)$", line)
                if m:
                    if cur_lines and cur_pref is not None:
                        ft = "\n".join(cur_lines).strip()
                        if ft:
                            stimuli.append({"type": "txt", "path": ft, "eval_text": ft})
                    cur_pref = m.group(1)
                    cur_lines = [m.group(2)]
                else:
                    if cur_lines is not None:
                        cur_lines.append(line)
            if cur_lines and cur_pref is not None:
                ft = "\n".join(cur_lines).strip()
                if ft:
                    stimuli.append({"type": "txt", "path": ft, "eval_text": ft})
        if not stimuli:
            stimuli = [{"type": "txt", "path": "でんしゃ", "eval_text": "でんしゃ"}]
        default_dur = 15

    # 制限時間設定
    dur_root = tk.Tk()
    dur_root.title("制限時間設定")
    dur_root.configure(bg="lightgreen")
    dur_root.attributes("-topmost", True)
    dur_root.attributes("-fullscreen", True)
    dur_var = tk.StringVar(value=str(default_dur))
    dur_res = [None]
    c_f = tk.Frame(dur_root, bg="lightgreen")
    c_f.pack(expand=True)
    tk.Label(c_f, text="【課題制限時間の設定】", font=("Meiryo", 32, "bold"), bg="lightgreen").pack(pady=15)
    in_f = tk.Frame(c_f, bg="white", padx=40, pady=25)
    in_f.pack(pady=10)
    tk.Entry(in_f, textvariable=dur_var, font=("Meiryo", 24), width=8, justify="center").pack(side="left", padx=10)
    tk.Label(in_f, text="秒", font=("Meiryo", 22, "bold"), bg="white").pack(side="left")

    def ok_dur(e=None):
        try:
            v = int(dur_var.get().strip())
            if v <= 0:
                raise ValueError
            dur_res[0] = v
            dur_root.destroy()
        except ValueError:
            messagebox.showerror("エラー", "正の整数を入力してください。")
        return "break"

    def cancel_dur(e=None):
        dur_root.destroy()
        return "break"

    tk.Button(c_f, text="決定して開始 (Enter)", command=ok_dur, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(pady=25)
    dur_root.bind_all("<Return>", ok_dur)
    dur_root.bind_all("<Escape>", cancel_dur)
    force_window_focus(dur_root)
    dur_root.mainloop()
    if dur_res[0] is None:
        return
    max_duration = dur_res[0]

    whisper_model = load_whisper_cached(model_name)

    timestamp_run = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hint_tag = "retryON" if enable_hints else "retryOFF"
    subject_dir_name = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, subject_dir_name, datetime.datetime.now().strftime("%Y%m%d"))
    session_dir_name = f"ReadAloud_{hint_tag}_{timestamp_run}_{subject_dir_name}"
    session_output_dir = os.path.join(date_dir, session_dir_name)
    os.makedirs(session_output_dir, exist_ok=True)
    csv_filename = os.path.join(session_output_dir, f"{session_dir_name}.csv")

    csv_headers = [
        "試行番号", "刺激文", "音声検知閾値", "1回目認識結果", "1回目正誤", "1回目モーラ正答率(%)",
        "1回目音声入力時間(秒)", "再提示有無", "2回目認識結果", "2回目正誤", "2回目モーラ正答率(%)",
        "2回目音声入力時間(秒)", "最終判定", "試行ステータス", "統合録音ファイル",
        "高周波成分比率(%)", "スペクトログラム画像",
        "録音時間_s", "録音時間_min", "発話速度_moras_per_min",
        "発話速度_moras_per_sec", "最大制限時間_s"
    ]

    def transcribe_wav(wav_p):
        data_a, _ = sf.read(wav_p, dtype="float32")
        if len(data_a) == 0 or float(np.sqrt(np.mean(data_a ** 2))) < 0.002:
            return ""
        res = transcribe_audio_with_whisper(whisper_model, wav_p, language="ja", task="transcribe", temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False, no_speech_threshold=0.4)
        ft = " ".join(s["text"].strip() for s in res.get("segments", []) if s.get("text", "").strip()).strip()
        for ph in ["ご視聴ありがとうございました", "ありがとうございました", "ご視聴", "Thank you for watching", "Thanks for watching"]:
            ft = ft.replace(ph, "")
        return ft.strip()

    with open(csv_filename, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()

        for idx, stimulus_item in enumerate(stimuli, start=1):
            output_wav = os.path.join(session_output_dir, f"trial_{idx:03d}_{timestamp_run}.wav")
            is_image = stimulus_item["type"] == "jpg"
            eval_text_content = stimulus_item["eval_text"]
            display_path = stimulus_item["path"]

            exit_req = [False]
            buf1 = []
            rec1_act = threading.Event()
            stop1 = threading.Event()
            shown_t = [None]
            speech_t = [None]
            to1_flag = [False]
            metrics_box = {}

            def mon1():
                def cb(indata, frames, ti, st):
                    if rec1_act.is_set():
                        buf1.append(indata.copy())
                        if speech_t[0] is None and shown_t[0] is not None and np.max(np.abs(indata)) > voice_threshold:
                            speech_t[0] = time.perf_counter()
                with sd.InputStream(samplerate=FS, channels=1, callback=cb, blocksize=512, dtype="float32"):
                    while not stop1.is_set():
                        time.sleep(0.005)

            t1_thread = threading.Thread(target=mon1, daemon=True)
            t1_thread.start()

            root = tk.Tk()
            root.title("音読課題")
            root.attributes("-fullscreen", True)
            root.attributes("-topmost", True)
            root.configure(bg="white")

            content_frame = tk.Frame(root, bg="white")
            content_frame.pack(expand=True, fill=tk.BOTH, padx=15, pady=10)
            if is_image:
                pil_img = Image.open(display_path)
                ratio = min((root.winfo_screenwidth() - 60) / pil_img.width, (root.winfo_screenheight() - 140) / pil_img.height, 1.5)
                pil_img = pil_img.resize((max(1, int(pil_img.width * ratio)), max(1, int(pil_img.height * ratio))), Image.Resampling.LANCZOS)
                tk_im = ImageTk.PhotoImage(pil_img)
                lbl = tk.Label(content_frame, image=tk_im, bg="white")
                lbl.image = tk_im
                lbl.pack(expand=True)
            else:
                disp_txt = display_path.replace("｜", "").replace("|", "").replace("／", " ").replace("/", " ")
                f_sz = 32 if len(disp_txt) > 40 else (40 if len(disp_txt) > 25 else 50)
                tk.Label(content_frame, text=disp_txt, font=("Meiryo", f_sz, "bold"), fg="black", bg="white", wraplength=root.winfo_screenwidth() - 150).pack(expand=True)

            status_label = tk.Label(
                root,
                text=f"【録音中】お話し（音読）が終わったら Enter キーを押してください（制限時間: {max_duration}秒 / Escで終了）。",
                font=("Meiryo", 22, "bold"), fg="white", bg="red", pady=18
            )
            status_label.pack(fill=tk.X, side=tk.BOTTOM)
            root.update()
            shown_t[0] = time.perf_counter()
            rec1_act.set()

            def cancel_all(e=None):
                exit_req[0] = True
                stop1.set()
                root.quit()

            def finish_1(timed_out=False):
                if stop1.is_set():
                    return
                stop1.set()
                to1_flag[0] = timed_out
                status_label.config(text="【解析中】音声を評価しています...", bg="gray")
                root.update()

                t1_dur = "" if timed_out else (round(speech_t[0] - shown_t[0], 3) if speech_t[0] else 0.0)
                if not buf1:
                    root.quit()
                    return
                rec_a1 = np.concatenate(buf1, axis=0)
                tmp1 = output_wav.replace(".wav", "_temp1.wav")
                t1_txt = ""
                try:
                    sf.write(tmp1, rec_a1, FS)
                    t1_txt = transcribe_wav(tmp1)
                except Exception as e:
                    print(f"[ReadAloud 1回目音声認識エラー] {e}")
                    t1_txt = ""
                finally:
                    if os.path.exists(tmp1):
                        try:
                            os.remove(tmp1)
                        except Exception:
                            pass

                if timed_out or not t1_txt:
                    t1_j = "タイムアウト" if timed_out else "不正解"
                    _, t1_acc = evaluate_single_text(eval_text_content, "")
                    t1_txt = t1_txt or "（無音または認識結果なし）"
                else:
                    t1_j, t1_acc = evaluate_single_text(eval_text_content, t1_txt)

                if t1_j == "正解" or not enable_hints:
                    sf.write(output_wav, rec_a1, FS)
                    rec_sec = round(len(rec_a1) / FS, 3)
                    mc = count_moras(eval_text_content)
                    hf_r, sp_f = analyze_and_plot_formants(output_wav, output_wav.replace(".wav", "_spectrogram.png"))
                    metrics_box["m"] = {
                        "音声検知閾値": voice_threshold,
                        "1回目認識結果": t1_txt,
                        "1回目正誤": "タイムアウト" if timed_out else t1_j,
                        "1回目モーラ正答率(%)": t1_acc,
                        "1回目音声入力時間(秒)": t1_dur,
                        "再提示有無": "なし",
                        "2回目認識結果": "", "2回目正誤": "", "2回目モーラ正答率(%)": "", "2回目音声入力時間(秒)": "",
                        "最終判定": "正解" if t1_j == "正解" else ("タイムアウト" if timed_out else "不正解"),
                        "試行ステータス": "一発正解" if t1_j == "正解" else ("一発タイムアウト" if timed_out else "一発不正解"),
                        "統合録音ファイル": os.path.basename(output_wav),
                        "高周波成分比率(%)": hf_r,
                        "スペクトログラム画像": sp_f,
                        "録音時間_s": rec_sec,
                        "録音時間_min": round(rec_sec / 60.0, 4),
                        "発話速度_moras_per_min": round((mc / rec_sec) * 60.0, 2) if rec_sec > 0 else 0.0,
                        "発話速度_moras_per_sec": round(mc / rec_sec, 2) if rec_sec > 0 else 0.0,
                        "最大制限時間_s": max_duration
                    }
                    root.quit()
                else:
                    buf2 = []
                    rec2_act = threading.Event()
                    stop2 = threading.Event()
                    t2_sp = [None]

                    def mon2():
                        def cb2(indata, frames, ti, st):
                            if rec2_act.is_set():
                                buf2.append(indata.copy())
                                if t2_sp[0] is None and np.max(np.abs(indata)) > voice_threshold:
                                    t2_sp[0] = time.perf_counter()
                        with sd.InputStream(samplerate=FS, channels=1, callback=cb2, blocksize=512, dtype="float32"):
                            while not stop2.is_set():
                                time.sleep(0.005)

                    threading.Thread(target=mon2, daemon=True).start()
                    t2_st = time.perf_counter()
                    rec2_act.set()
                    status_label.config(text=f"【再録音中】もう一度お読みください（制限時間: {max_duration}秒）。", bg="red")
                    root.update()

                    def finish_2(to2=False):
                        if stop2.is_set():
                            return
                        stop2.set()
                        t2_dur = "" if to2 else round(time.perf_counter() - (t2_sp[0] or t2_st), 3)
                        rec_a2 = np.concatenate(buf2, axis=0) if buf2 else np.zeros((0, 1), dtype="float32")
                        tmp2 = output_wav.replace(".wav", "_temp2.wav")
                        t2_txt = ""
                        try:
                            sf.write(tmp2, rec_a2, FS)
                            t2_txt = transcribe_wav(tmp2)
                        except Exception as e:
                            print(f"[ReadAloud 2回目音声認識エラー] {e}")
                            t2_txt = ""
                        finally:
                            if os.path.exists(tmp2):
                                try:
                                    os.remove(tmp2)
                                except Exception:
                                    pass
                        if to2 or not t2_txt:
                            t2_j = "タイムアウト" if to2 else "不正解"
                            _, t2_acc = evaluate_single_text(eval_text_content, "")
                            t2_txt = t2_txt or "（無音または認識結果なし）"
                        else:
                            t2_j, t2_acc = evaluate_single_text(eval_text_content, t2_txt)

                        t_clk = np.linspace(0, 0.05, int(FS * 0.05), endpoint=False)
                        clk = (0.3 * np.sin(2 * np.pi * 1000 * t_clk) * np.exp(-t_clk * 20)).astype(np.float32)[:, np.newaxis]
                        sf.write(output_wav, np.concatenate([rec_a1, clk, rec_a2], axis=0), FS)

                        rec_sec = round(len(rec_a1) / FS, 3)
                        mc = count_moras(eval_text_content)
                        hf_r, sp_f = analyze_and_plot_formants(output_wav, output_wav.replace(".wav", "_spectrogram.png"))
                        metrics_box["m"] = {
                            "音声検知閾値": voice_threshold,
                            "1回目認識結果": t1_txt,
                            "1回目正誤": "タイムアウト" if is_timeout_1 else t1_j,
                            "1回目モーラ正答率(%)": t1_acc,
                            "1回目音声入力時間(秒)": t1_dur,
                            "再提示有無": "あり",
                            "2回目認識結果": t2_txt,
                            "2回目正誤": t2_j,
                            "2回目モーラ正答率(%)": t2_acc,
                            "2回目音声入力時間(秒)": t2_dur,
                            "最終判定": "正解" if t2_j == "正解" else ("タイムアウト" if t2_j == "タイムアウト" else "不正解"),
                            "試行ステータス": f"再試行後{t2_j}",
                            "統合録音ファイル": os.path.basename(output_wav),
                            "高周波成分比率(%)": hf_r,
                            "スペクトログラム画像": sp_f,
                            "録音時間_s": rec_sec,
                            "録音時間_min": round(rec_sec / 60.0, 4),
                            "発話速度_moras_per_min": round((mc / rec_sec) * 60.0, 2) if rec_sec > 0 else 0.0,
                            "発話速度_moras_per_sec": round(mc / rec_sec, 2) if rec_sec > 0 else 0.0,
                            "最大制限時間_s": max_duration
                        }
                        root.quit()

                    is_timeout_1 = to1_flag[0]
                    root.after(int(max_duration * 1000), lambda: finish_2(True))
                    root.bind_all("<Return>", lambda e: finish_2(False))
                    root.bind_all("<KP_Enter>", lambda e: finish_2(False))

            root.after(int(max_duration * 1000), lambda: finish_1(True))
            root.bind_all("<Return>", lambda e: finish_1(False))
            root.bind_all("<KP_Enter>", lambda e: finish_1(False))
            root.bind_all("<Escape>", cancel_all)
            force_window_focus(root)
            root.mainloop()
            root.destroy()

            if exit_req[0] or "m" not in metrics_box:
                break
            row_data = {"試行番号": idx, "刺激文": eval_text_content}
            row_data.update(metrics_box["m"])
            writer.writerow(row_data)
            f.flush()


# ==============================================================================
# 5. Repetition（復唱課題）
# ==============================================================================

def run_repetition_task(subject_id, subject_name):
    stimuli_audio_folder = os.path.join(STIMULI_ROOT_DIR, "Repetition")
    voice_threshold_options = [
        (0.02, "0.02（低：感度高・小声やマイクが遠い場合）"),
        (0.08, "0.08（中：標準・現行のデフォルト値）"),
        (0.12, "0.12（高：感度低・環境音や雑音を拾いにくくする場合）"),
    ]

    def speak_text_tts(text):
        try:
            clean_text = re.sub(r"[｜|／/]", "", text)
            escaped = clean_text.replace("'", "''")
            cmd = (
                f"powershell -NoProfile -ExecutionPolicy Bypass -Command "
                f"\"Add-Type -AssemblyName System.Speech; "
                f"$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$synth.Volume = 100; $synth.Speak('{escaped}'); $synth.Dispose()\""
            )
            subprocess.run(cmd, shell=True)
        except Exception as e:
            print(f"[警告] 機械音声再生エラー: {e}")

    def normalize_eval(text):
        if not text:
            return ""
        clean = re.sub(r"[、。！？\s｜|／/]", "", text)
        return to_hiragana(clean)

    def get_mora_list(hira_text):
        moras = []
        comb = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
        i = 0
        while i < len(hira_text):
            if i + 1 < len(hira_text) and hira_text[i + 1] in comb:
                moras.append(hira_text[i] + hira_text[i + 1])
                i += 2
            else:
                moras.append(hira_text[i])
                i += 1
        return moras

    def count_moras(text):
        clean_t = text.replace("｜", "").replace("|", "").replace("／", "").replace("/", "")
        return max(1, len(get_mora_list(normalize_eval(clean_t))))

    def evaluate_single_text(stim_txt, trans_txt):
        clean_tr = trans_txt.replace(" ", "").replace("。", "").replace("、", "")
        if not clean_tr or "（無音" in clean_tr:
            return "不正解", 0.0
        ns = normalize_eval(stim_txt)
        nt = normalize_eval(trans_txt)
        if not ns:
            return "不正解", 0.0
        judg = "正解" if (ns == nt) else "不正解"
        tm = get_mora_list(ns)
        rm = get_mora_list(nt)
        matcher = difflib.SequenceMatcher(None, tm, rm)
        m_len = sum(tr[2] for tr in matcher.get_matching_blocks())
        acc = min(100.0, round((m_len / len(tm)) * 100.0, 1)) if tm else 0.0
        return judg, acc

    def gui_choice(title, subtitle, items, default_idx=0):
        root = tk.Tk()
        root.title(title)
        root.configure(bg="lightblue")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        sel = tk.IntVar(value=default_idx)
        res = [None]

        container = tk.Frame(root, bg="lightblue")
        container.pack(expand=True)
        tk.Label(container, text=title, font=("Meiryo", 32, "bold"), bg="lightblue").pack(pady=(0, 15))
        tk.Label(container, text=subtitle, font=("Meiryo", 16), bg="lightblue", fg="darkgreen").pack(pady=(0, 30))

        card = tk.Frame(container, bg="white", padx=40, pady=25)
        card.pack(pady=10)
        for i, lbl in enumerate(items):
            tk.Radiobutton(card, text=lbl, variable=sel, value=i, font=("Meiryo", 18, "bold"), bg="white", anchor="w").pack(fill="x", pady=8)

        def ok(e=None):
            res[0] = sel.get() if items else None
            root.destroy()
            return "break"

        def cancel(e=None):
            res[0] = None
            root.destroy()
            return "break"

        def mv(d):
            if items:
                sel.set((sel.get() + d) % len(items))
            return "break"

        btn_f = tk.Frame(container, bg="lightblue")
        btn_f.pack(pady=35)
        tk.Button(btn_f, text="決定して次へ (Enter)", command=ok, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_f, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Up>", lambda e: mv(-1))
        root.bind_all("<Down>", lambda e: mv(1))
        root.bind_all("<Return>", ok)
        root.bind_all("<KP_Enter>", ok)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return res[0]

    th_idx = gui_choice(
        "【音声検知閾値の選択】",
        "発話開始検知に使用する閾値を選択してください。",
        [opt[1] for opt in voice_threshold_options],
        default_idx=1
    )
    if th_idx is None:
        return
    voice_threshold = voice_threshold_options[th_idx][0]

    m_idx = gui_choice(
        "【Whisper 音声認識モデルの選択】",
        "文字起こしに使用するモデルを選択してください。",
        ["Small（標準）", "Turbo（高速・初期選択）", "Large（高精度）"],
        default_idx=1
    )
    if m_idx is None:
        return
    model_name = ["small", "turbo", "large"][m_idx]

    mode_idx = gui_choice(
        "【実験モードの選択】",
        "ヒント機能の有無を選択してください。",
        ["ヒントあり（誤答時に刺激音声を再再生）", "ヒントなし（1回のみ）"],
        default_idx=0
    )
    if mode_idx is None:
        return
    enable_hints = (mode_idx == 0)

    max_duration = 15

    # 刺激ソース検索
    os.makedirs(stimuli_audio_folder, exist_ok=True)
    wav_files = [f for f in os.listdir(stimuli_audio_folder) if f.lower().endswith(".wav")]
    sources = [{"type": "wav", "label": f"音声ファイル (.wav) を使用（{len(wav_files)}件）", "path": stimuli_audio_folder}]
    for f in sorted(os.listdir(stimuli_audio_folder)):
        if f.lower().endswith(".txt"):
            sources.append({"type": "txt", "label": f"テキストファイル: {f} （機械音声）", "path": os.path.join(stimuli_audio_folder, f)})

    src_idx = gui_choice(
        "【刺激データ（WAV / TXT）の選択】",
        "stimuli/Repetition 内の刺激ソースを選択してください。",
        [s["label"] for s in sources],
        default_idx=0
    )
    if src_idx is None:
        return
    selected_source = sources[src_idx]

    stimuli_pairs = []
    if selected_source["type"] == "wav":
        w_sorted = sorted(
            wav_files,
            key=lambda fn: int(re.match(r"^(\d+)_", fn).group(1)) if re.match(r"^(\d+)_", fn) else 9999
        )
        for fn in w_sorted:
            parts = os.path.splitext(fn)[0].split("_", 1)
            if len(parts) == 2:
                stimuli_pairs.append((parts[1].strip(), os.path.join(stimuli_audio_folder, fn)))
        if not stimuli_pairs:
            stimuli_pairs = [("でんしゃ", None), ("おとこの人が歩いている", None)]
    else:
        with open(selected_source["path"], "r", encoding="utf-8-sig") as f:
            for idx, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"^(\d+)_(.+)$", line)
                stimuli_pairs.append((m.group(2).strip() if m else line, None))

    whisper_model = load_whisper_cached(model_name)

    timestamp_run = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hint_tag = "hintON" if enable_hints else "hintOFF"
    subject_dir_name = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, subject_dir_name, datetime.datetime.now().strftime("%Y%m%d"))
    session_dir_name = f"Repetition_{hint_tag}_{timestamp_run}_{subject_dir_name}"
    session_output_dir = os.path.join(date_dir, session_dir_name)
    os.makedirs(session_output_dir, exist_ok=True)
    csv_filename = os.path.join(session_output_dir, f"{session_dir_name}.csv")

    csv_headers = [
        "試行番号", "刺激文", "音声検知閾値", "1回目認識結果", "1回目正誤", "1回目モーラ正答率(%)",
        "1回目音声入力時間(秒)", "再提示有無", "2回目認識結果", "2回目正誤", "2回目モーラ正答率(%)",
        "2回目音声入力時間(秒)", "最終判定", "試行ステータス", "統合録音ファイル",
        "高周波成分比率(%)", "スペクトログラム画像",
        "録音時間_s", "録音時間_min", "発話速度_moras_per_min",
        "発話速度_moras_per_sec", "最大制限時間_s"
    ]

    def transcribe_wav(wav_p):
        data_a, _ = sf.read(wav_p, dtype="float32")
        if len(data_a) == 0 or float(np.sqrt(np.mean(data_a ** 2))) < 0.002:
            return ""
        res = transcribe_audio_with_whisper(whisper_model, wav_p, language="ja", task="transcribe", temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False, no_speech_threshold=0.4)
        ft = " ".join(s["text"].strip() for s in res.get("segments", []) if s.get("text", "").strip()).strip()
        for ph in ["ご視聴ありがとうございました", "ありがとうございました", "ご視聴", "Thank you for watching", "Thanks for watching"]:
            ft = ft.replace(ph, "")
        return ft.strip()

    with open(csv_filename, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()

        for idx, (stim_text, stim_audio) in enumerate(stimuli_pairs, start=1):
            output_wav = os.path.join(session_output_dir, f"trial_{idx:03d}_{timestamp_run}.wav")

            root = tk.Tk()
            root.title("復唱課題")
            root.attributes("-fullscreen", True)
            root.attributes("-topmost", True)
            root.configure(bg="white")

            tk.Label(root, text="【復唱課題】", font=("Meiryo", 36, "bold"), bg="white", fg="darkblue").pack(pady=(150, 40))
            status_label = tk.Label(root, text="音声を聴いています...", font=("Meiryo", 24, "bold"), fg="white", bg="gray", pady=25)
            status_label.pack(fill=tk.X, side=tk.BOTTOM)
            root.update()

            def play_stim():
                if stim_audio and os.path.exists(stim_audio):
                    d_a, f_fs = sf.read(stim_audio, dtype="float32")
                    sd.play(d_a, f_fs)
                    sd.wait()
                else:
                    speak_text_tts(stim_text)

            play_stim()
            time.sleep(0.3)

            status_label.config(text=f"【録音中】聞いた音声を復唱してください。終わったら Enter キーを押してください（{max_duration}秒制限 / Escで終了）。", bg="red")
            root.update()

            buf1 = []
            rec1_act = threading.Event()
            stop1 = threading.Event()
            shown_t = [time.perf_counter()]
            sp1_t = [None]
            metrics_box = {}

            def mon1():
                def cb(indata, frames, ti, st):
                    if rec1_act.is_set():
                        buf1.append(indata.copy())
                        if sp1_t[0] is None and np.max(np.abs(indata)) > voice_threshold:
                            sp1_t[0] = time.perf_counter()
                with sd.InputStream(samplerate=FS, channels=1, callback=cb, blocksize=512, dtype="float32"):
                    while not stop1.is_set():
                        time.sleep(0.005)

            threading.Thread(target=mon1, daemon=True).start()
            rec1_act.set()

            def cancel_all(e=None):
                stop1.set()
                root.quit()

            def finish_1(to1=False):
                if stop1.is_set():
                    return
                stop1.set()
                status_label.config(text="【解析中】音声を評価しています...", bg="gray")
                root.update()
                t1_dur = "" if to1 else (round(sp1_t[0] - shown_t[0], 3) if sp1_t[0] else 0.0)
                if not buf1:
                    root.quit()
                    return
                rec_a1 = np.concatenate(buf1, axis=0)
                tmp1 = output_wav.replace(".wav", "_temp1.wav")
                sf.write(tmp1, rec_a1, FS)
                t1_txt = transcribe_wav(tmp1)
                if os.path.exists(tmp1):
                    os.remove(tmp1)
                if to1 or not t1_txt:
                    t1_j = "タイムアウト" if to1 else "不正解"
                    _, t1_acc = evaluate_single_text(stim_text, "")
                    t1_txt = t1_txt or "（無音または認識結果なし）"
                else:
                    t1_j, t1_acc = evaluate_single_text(stim_text, t1_txt)

                if t1_j == "正解" or not enable_hints:
                    sf.write(output_wav, rec_a1, FS)
                    rec_sec = round(len(rec_a1) / FS, 3)
                    mc = count_moras(stim_text)
                    metrics_box["m"] = {
                        "音声検知閾値": voice_threshold,
                        "1回目認識結果": t1_txt,
                        "1回目正誤": "タイムアウト" if to1 else t1_j,
                        "1回目モーラ正答率(%)": t1_acc,
                        "1回目音声入力時間(秒)": t1_dur,
                        "再提示有無": "なし",
                        "2回目認識結果": "", "2回目正誤": "", "2回目モーラ正答率(%)": "", "2回目音声入力時間(秒)": "",
                        "最終判定": "正解" if t1_j == "正解" else ("タイムアウト" if to1 else "不正解"),
                        "試行ステータス": "一発正解" if t1_j == "正解" else ("一発タイムアウト" if to1 else "一発不正解"),
                        "統合録音ファイル": os.path.basename(output_wav),
                        "高周波成分比率(%)": 0.0,
                        "スペクトログラム画像": "",
                        "録音時間_s": rec_sec,
                        "録音時間_min": round(rec_sec / 60.0, 4),
                        "発話速度_moras_per_min": round((mc / rec_sec) * 60.0, 2) if rec_sec > 0 else 0.0,
                        "発話速度_moras_per_sec": round(mc / rec_sec, 2) if rec_sec > 0 else 0.0,
                        "最大制限時間_s": max_duration
                    }
                    root.quit()
                else:
                    status_label.config(text="【誤り】刺激音声を再再生中...", bg="orange")
                    root.update()
                    play_stim()
                    buf2 = []
                    rec2_act = threading.Event()
                    stop2 = threading.Event()
                    sp2_t = [None]

                    def mon2():
                        def cb2(indata, frames, ti, st):
                            if rec2_act.is_set():
                                buf2.append(indata.copy())
                                if sp2_t[0] is None and np.max(np.abs(indata)) > voice_threshold:
                                    t2_sp[0] = time.perf_counter()
                        with sd.InputStream(samplerate=FS, channels=1, callback=cb2, blocksize=512, dtype="float32"):
                            while not stop2.is_set():
                                time.sleep(0.005)

                    threading.Thread(target=mon2, daemon=True).start()
                    t2_st = time.perf_counter()
                    rec2_act.set()
                    status_label.config(text=f"【再録音中】もう一度復唱してください（{max_duration}秒制限）。", bg="red")
                    root.update()

                    def finish_2(to2=False):
                        if stop2.is_set():
                            return
                        stop2.set()
                        t2_dur = "" if to2 else round(time.perf_counter() - (sp2_t[0] or t2_st), 3)
                        rec_a2 = np.concatenate(buf2, axis=0) if buf2 else np.zeros((0, 1), dtype="float32")
                        tmp2 = output_wav.replace(".wav", "_temp2.wav")
                        sf.write(tmp2, rec_a2, FS)
                        t2_txt = transcribe_wav(tmp2)
                        if os.path.exists(tmp2):
                            os.remove(tmp2)
                        if to2 or not t2_txt:
                            t2_j = "タイムアウト" if to2 else "不正解"
                            _, t2_acc = evaluate_single_text(stim_text, "")
                            t2_txt = t2_txt or "（無音または認識結果なし）"
                        else:
                            t2_j, t2_acc = evaluate_single_text(stim_text, t2_txt)

                        t_clk = np.linspace(0, 0.03, int(FS * 0.03), endpoint=False)
                        clk = (0.3 * np.sin(2 * np.pi * 1000 * t_clk) * np.exp(-15 * t_clk / 0.03)).astype(np.float32)[:, np.newaxis]
                        sf.write(output_wav, np.concatenate([rec_a1, clk, rec_a2], axis=0), FS)

                        rec_sec = round(len(rec_a1) / FS, 3)
                        mc = count_moras(stim_text)
                        metrics_box["m"] = {
                            "音声検知閾値": voice_threshold,
                            "1回目認識結果": t1_txt,
                            "1回目正誤": "タイムアウト" if to1 else t1_j,
                            "1回目モーラ正答率(%)": t1_acc,
                            "1回目音声入力時間(秒)": t1_dur,
                            "再提示有無": "あり",
                            "2回目認識結果": t2_txt,
                            "2回目正誤": t2_j,
                            "2回目モーラ正答率(%)": t2_acc,
                            "2回目音声入力時間(秒)": t2_dur,
                            "最終判定": "正解" if t2_j == "正解" else ("タイムアウト" if t2_j == "タイムアウト" else "不正解"),
                            "試行ステータス": f"ヒント後{t2_j}",
                            "統合録音ファイル": os.path.basename(output_wav),
                            "高周波成分比率(%)": 0.0,
                            "スペクトログラム画像": "",
                            "録音時間_s": rec_sec,
                            "録音時間_min": round(rec_sec / 60.0, 4),
                            "発話速度_moras_per_min": round((mc / rec_sec) * 60.0, 2) if rec_sec > 0 else 0.0,
                            "発話速度_moras_per_sec": round(mc / rec_sec, 2) if rec_sec > 0 else 0.0,
                            "最大制限時間_s": max_duration
                        }
                        root.quit()

                    root.after(int(max_duration * 1000), lambda: finish_2(True))
                    root.bind("<Return>", lambda e: finish_2(False))

            root.after(int(max_duration * 1000), lambda: finish_1(True))
            root.bind("<Return>", lambda e: finish_1(False))
            root.bind("<Escape>", cancel_all)
            force_window_focus(root)
            root.mainloop()
            root.destroy()

            if "m" not in metrics_box:
                break
            row_data = {"試行番号": idx, "刺激文": stim_text}
            row_data.update(metrics_box["m"])
            writer.writerow(row_data)
            f.flush()


# ==============================================================================
# 6. WordFluency（語想起課題：動物）
# ==============================================================================

def run_word_fluency_task(subject_id, subject_name):
    task_duration = 60

    # 内蔵基本辞書（animal_dict.json または animal_dict.py があれば優先・拡張）
    fallback_animal_dict = {
        "いぬ": ["犬", "イヌ", "いぬ"],
        "ねこ": ["猫", "ネコ", "ねこ"],
        "うさぎ": ["兎", "ウサギ", "うさぎ"],
        "ぞう": ["象", "ゾウ", "ぞう"],
        "きりん": ["麒麟", "キリン", "きりん"],
        "らいおん": ["ライオン", "らいおん"],
        "とら": ["虎", "トラ", "とら"],
        "くま": ["熊", "クマ", "くま"],
        "さる": ["猿", "サル", "さる"],
        "うま": ["馬", "ウマ", "うま"],
        "うし": ["牛", "ウシ", "うし"],
        "ぶた": ["豚", "ブタ", "ぶた"],
        "ひつじ": ["羊", "ヒツジ", "ひつじ"],
        "ねずみ": ["鼠", "ネズミ", "ねずみ"],
        "かめ": ["亀", "カメ", "かめ"],
        "へび": ["蛇", "ヘビ", "へび"],
        "かえる": ["蛙", "カエル", "かえる"],
        "さかな": ["魚", "サカナ", "さかな"],
        "とり": ["鳥", "トリ", "とり"],
        "くじら": ["鯨", "クジラ", "くじら"],
        "いるか": ["海豚", "イルカ", "いるか"],
        "ぺんぎん": ["ペンギン", "ぺんぎん"],
        "ぱんだ": ["パンダ", "ぱんだ"],
        "こあら": ["コアラ", "こあら"],
        "かんがるー": ["カンガルー", "かんがるー"],
    }

    animal_dict_json_path = os.path.join(APP_DIR, "animal_dict.json")
    json_animal_dict = load_animal_dict_json(animal_dict_json_path)
    if json_animal_dict is not None:
        animal_dict = {k: list(v) for k, v in fallback_animal_dict.items()}
        for k, vals in json_animal_dict.items():
            animal_dict[k] = vals
    elif PYTHON_ANIMAL_DICT is not None:
        animal_dict = PYTHON_ANIMAL_DICT
    else:
        animal_dict = fallback_animal_dict

    def select_model():
        root = tk.Tk()
        root.title("WordFluency - Whisper モデル選択")
        root.configure(bg="lightblue")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)

        selected_model = tk.StringVar(value=DEFAULT_WHISPER_MODEL_NAME)
        result = [None]
        model_values = ["small", "turbo", "large"]

        container = tk.Frame(root, bg="lightblue")
        container.pack(expand=True)
        tk.Label(container, text="【Whisper 音声認識モデルの選択】", font=("Meiryo", 32, "bold"), bg="lightblue").pack(pady=(0, 15))
        model_frame = tk.Frame(container, bg="white", padx=40, pady=30)
        model_frame.pack(pady=10)
        for m_name, lbl, desc in [
            ("small", "Small", "速度と精度のバランスを重視"),
            ("turbo", "Turbo", "高速処理向け"),
            ("large", "Large", "高精度、処理時間・必要メモリは大きい"),
        ]:
            f = tk.Frame(model_frame, bg="white")
            f.pack(fill="x", pady=10)
            tk.Radiobutton(f, text=lbl, variable=selected_model, value=m_name, font=("Meiryo", 18, "bold"), bg="white", width=12, anchor="w").pack(side="left", padx=(0, 20))
            tk.Label(f, text=desc, font=("Meiryo", 14), bg="white", fg="gray").pack(side="left")

        def ok(e=None):
            result[0] = selected_model.get()
            root.destroy()
            return "break"

        def cancel(e=None):
            result[0] = None
            root.destroy()
            return "break"

        def mv(d):
            idx = model_values.index(selected_model.get())
            selected_model.set(model_values[(idx + d) % len(model_values)])
            return "break"

        btn_f = tk.Frame(container, bg="lightblue")
        btn_f.pack(pady=40)
        tk.Button(btn_f, text="このモデルで開始 (Enter)", command=ok, font=("Meiryo", 16, "bold"), width=24, height=2, bg="white").pack(side="left", padx=15)
        tk.Button(btn_f, text="キャンセル / 終了 (Esc)", command=cancel, font=("Meiryo", 16), width=20, height=2, bg="white").pack(side="left", padx=15)

        root.bind_all("<Up>", lambda e: mv(-1))
        root.bind_all("<Down>", lambda e: mv(1))
        root.bind_all("<Return>", ok)
        root.bind_all("<KP_Enter>", ok)
        root.bind_all("<Escape>", cancel)
        force_window_focus(root)
        root.mainloop()
        return result[0]

    model_name = select_model()
    if model_name is None:
        return

    whisper_model = load_whisper_cached(model_name)

    subject_folder = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, subject_folder, datetime.datetime.now().strftime("%Y%m%d"))
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_prefix = f"WordFluency_Animal_{timestamp}_{subject_folder}"
    output_dir = os.path.join(date_dir, file_prefix)
    os.makedirs(output_dir, exist_ok=True)
    audio_file = os.path.join(output_dir, f"{file_prefix}_recorded_speech.wav")
    txt_file = os.path.join(output_dir, f"{file_prefix}_analysis_result.txt")

    # 開始インストラクション
    inst_root = tk.Tk()
    inst_root.title("語想起課題 - 開始インストラクション")
    inst_root.attributes("-topmost", True)
    inst_root.attributes("-fullscreen", True)
    inst_root.configure(bg="lightblue")
    tk.Label(
        inst_root,
        text="【語想起課題】\n\n「動物」の名前を\n1 分間でできるだけ多く言ってください\n\n準備ができたら Enter キーを押してください\n（Escキーで終了）",
        font=("Meiryo", 36, "bold"), bg="lightblue", justify="center"
    ).pack(expand=True)
    started = [False]
    inst_root.bind("<Return>", lambda e: (started.__setitem__(0, True), inst_root.destroy()))
    inst_root.bind("<space>", lambda e: (started.__setitem__(0, True), inst_root.destroy()))
    inst_root.bind("<Escape>", lambda e: inst_root.destroy())
    force_window_focus(inst_root)
    inst_root.mainloop()
    if not started[0]:
        return

    # 1分間録音画面
    root = tk.Tk()
    root.title("語想起課題 - 動物")
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    root.configure(bg="white")

    tk.Label(root, text="「動物」の名前を\n1 分間でできるだけ多く言ってください", font=("Meiryo", 48, "bold"), fg="black", bg="white").pack(expand=True, pady=(100, 50))
    timer_label = tk.Label(root, text=f"残り時間: {task_duration} 秒", font=("Meiryo", 72, "bold"), fg="red", bg="lightyellow", pady=30)
    timer_label.pack(fill=tk.X, side=tk.BOTTOM)
    status_label = tk.Label(root, text="【準備中】Enter キーで開始 / Esc キーで中止", font=("Meiryo", 28, "bold"), fg="blue", bg="lightgreen", pady=20)
    status_label.pack(fill=tk.X, side=tk.BOTTOM)

    rec_audio = [None]
    t_val = [task_duration]
    rec_started = [False]
    canceled = [False]

    def update_timer():
        if not rec_started[0]:
            return
        if t_val[0] > 0:
            t_val[0] -= 1
            timer_label.config(text=f"残り時間: {t_val[0]} 秒")
            if t_val[0] <= 10:
                timer_label.config(fg="white", bg="orange")
            root.after(1000, update_timer)
        else:
            timer_label.config(text="終了！", fg="green", bg="lightgreen")
            status_label.config(text="【終了】しばらくお待ちください", fg="gray", bg="lightgray")
            root.after(1000, root.quit)

    def start_rec(e=None):
        if rec_started[0]:
            return
        rec_started[0] = True
        status_label.config(text="【録音中】動物の名前を言ってください（Escキーで中止）", fg="white", bg="red")
        rec_audio[0] = sd.rec(int(task_duration * FS), samplerate=FS, channels=1, dtype="float32")
        root.after(1000, update_timer)

    def cancel_rec(e=None):
        canceled[0] = True
        try:
            sd.stop()
        except Exception:
            pass
        root.quit()

    root.bind("<Return>", start_rec)
    root.bind("<space>", start_rec)
    root.bind("<Escape>", cancel_rec)
    force_window_focus(root)
    root.mainloop()
    root.destroy()

    if canceled[0] or rec_audio[0] is None:
        return
    sd.wait()
    sf.write(audio_file, rec_audio[0], FS)

    res = transcribe_audio_with_whisper(
        whisper_model, audio_file, language="ja", task="transcribe",
        temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False,
        no_speech_threshold=0.6, compression_ratio_threshold=2.0
    )
    full_text = " ".join(s["text"].strip() for s in res.get("segments", []) if s.get("text", "").strip()).strip()
    for ph in ["ご視聴ありがとうございました", "ありがとうございました", "ご視聴", "Thank you for watching", "Thanks for watching"]:
        full_text = full_text.replace(ph, "")
    full_text = re.sub(r"([一-龥ぁ-んァ-ン]+)(?: ){4,}", "", full_text).strip()

    # 動物名マッチング
    norm_text = re.sub(r"[\s \r\n\t]", "", full_text)
    surface_to_kana = {}
    for k_rep, surfaces in animal_dict.items():
        for s in surfaces:
            ns = re.sub(r"[\s \r\n\t]", "", s)
            if ns:
                surface_to_kana[ns] = k_rep
        nk = re.sub(r"[\s \r\n\t]", "", k_rep)
        if nk:
            surface_to_kana[nk] = k_rep

    matched_spans = []
    for surf in sorted(surface_to_kana.keys(), key=len, reverse=True):
        st = 0
        while True:
            idx = norm_text.find(surf, st)
            if idx == -1:
                break
            en = idx + len(surf)
            if not any(idx < e_en and en > e_st for e_st, e_en, _ in matched_spans):
                matched_spans.append((idx, en, surface_to_kana[surf]))
            st = en
    matched_spans.sort(key=lambda item: item[0])
    raw_words = [w for _, _, w in matched_spans]

    cleaned_words = []
    prev = None
    for w in raw_words:
        if w != prev:
            cleaned_words.append(w)
        prev = w

    unique_words = []
    seen = set()
    for w in cleaned_words:
        if w not in seen:
            unique_words.append(w)
            seen.add(w)

    with open(txt_file, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("        語想起課題（動物カテゴリー）分析結果\n")
        f.write("==================================================\n\n")
        f.write(f"■ 全文\n{full_text or '（無音または認識結果なし）'}\n\n")
        f.write(f"■ 動物名数（重複込み）: {len(raw_words)}\n")
        f.write(f"■ 動物名数（隣接重複除去後）: {len(cleaned_words)}\n")
        f.write(f"■ 動物名数（重複除く）: {len(unique_words)}\n")
        f.write(f"■ 動物名一覧（発話順）: {'、'.join(cleaned_words) if cleaned_words else '（なし）'}\n")
        f.write(f"■ 動物名一覧（重複除く）: {'、'.join(unique_words) if unique_words else '（なし）'}\n")


# ==============================================================================
# 7. Diadochokinesis（ディアドココキネシス）
# ==============================================================================

def run_diadochokinesis_task(subject_id, subject_name):
    default_duration = 5
    task_options = [
        {"name": "Pa", "label": "ぱ・ぱ・ぱ（口唇音）"},
        {"name": "Ta", "label": "た・た・た（歯茎音）"},
        {"name": "Ka", "label": "か・か・か（軟口蓋音）"},
        {"name": "Pataka", "label": "ぱ・た・か・ぱ・た・か（連続運動）"},
    ]

    def show_start_instruction(task_info, current_num, total_num):
        root = tk.Tk()
        root.title(f"ディアドココキネシス ({current_num}/{total_num})")
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        root.configure(bg="lightblue")

        instruction_text = (
            f"【ディアドココキネシス 課題 {current_num} / {total_num}】\n\n"
            f"「 {task_info['label']} 」を\n"
            f"できるだけ速く、均等に繰り返してください。\n"
            f"（測定時間: {default_duration}秒間）\n\n"
            "準備ができたら Enter キーを押してください\n"
            "（Escキーで実験終了）"
        )
        tk.Label(root, text=instruction_text, font=("Meiryo", 36, "bold"), bg="lightblue", justify="center").pack(expand=True)
        started = [False]

        def start_t(e=None):
            started[0] = True
            root.destroy()
            return "break"

        def cancel_t(e=None):
            started[0] = False
            root.destroy()
            return "break"

        root.bind_all("<Return>", start_t)
        root.bind_all("<KP_Enter>", start_t)
        root.bind_all("<space>", start_t)
        root.bind_all("<Escape>", cancel_t)
        force_window_focus(root)
        root.after(100, lambda: force_window_focus(root))
        root.mainloop()
        time.sleep(0.1)
        return started[0]

    def plot_waveform_and_spectrogram(full_data, fs, task_info, out_img, peaks_full=None, envelope_full=None, threshold=None, trim_range=None):
        try:
            time_axis = np.arange(len(full_data)) / fs
            fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
            ax_wave.plot(time_axis, full_data, color="#3b6e8c", linewidth=0.7, alpha=0.85, label="Waveform")
            if envelope_full is not None:
                ax_wave.plot(time_axis, envelope_full, color="#e07a22", linewidth=1.3, label="Envelope")
            if peaks_full is not None and len(peaks_full) > 0:
                ax_wave.scatter(
                    time_axis[peaks_full],
                    envelope_full[peaks_full] if envelope_full is not None else full_data[peaks_full],
                    color="#d62828", s=28, zorder=5, label=f"Detected Peaks ({len(peaks_full)})"
                )
            if threshold is not None:
                ax_wave.axhline(threshold, color="#888888", linestyle="--", linewidth=0.9, label="Threshold")
            if trim_range is not None:
                ax_wave.axvline(trim_range[0], color="#2a9d8f", linestyle=":", linewidth=1.2)
                ax_wave.axvline(trim_range[1], color="#2a9d8f", linestyle=":", linewidth=1.2)
            ax_wave.set_ylabel("Amplitude")
            ax_wave.set_title(f"DDK Waveform & Spectrogram - {task_info.get('name', '')}")
            ax_wave.grid(True, linestyle="--", alpha=0.35)
            ax_wave.legend(loc="upper right", fontsize=8)

            ax_spec.specgram(full_data, Fs=fs, NFFT=512, noverlap=384, cmap="magma", vmin=-90, vmax=-10)
            if peaks_full is not None and len(peaks_full) > 0:
                for p_idx in peaks_full:
                    ax_spec.axvline(time_axis[p_idx], color="#4cc9f0", linestyle="--", linewidth=0.7, alpha=0.75)
            ax_spec.set_ylim(0, 8000)
            ax_spec.set_xlabel("Time (s)")
            ax_spec.set_ylabel("Frequency (Hz)")
            plt.tight_layout()
            plt.savefig(out_img, dpi=200, bbox_inches="tight")
            plt.close(fig)
            return os.path.basename(out_img)
        except Exception as e:
            print(f"[警告] 波形・スペクトログラム描画エラー: {e}")
            return ""

    def analyze_diadochokinesis_acoustic(audio_path, task_info, duration=default_duration, plot_output_path=None):
        audio_path = os.path.normpath(audio_path)
        if not os.path.exists(audio_path):
            return {
                "課題名": task_info["label"],
                "測定時間(秒)": duration,
                "総音節回数": 0,
                "秒間音節回数(回/秒)": 0.0,
                "ぱたかセット換算": "-",
                "波形_スペクトログラム画像": ""
            }

        data, fs = sf.read(audio_path, dtype="float32")
        if data.ndim > 1:
            data = data[:, 0]

        # 長い音節内の細かい波打ちを抑えつつ、小さな構音や速い構音も捉える50ms平滑化
        win = max(1, int(fs * 0.05))
        full_env = np.convolve(np.abs(data), np.ones(win) / win, mode="same")

        abs_full = np.abs(data)
        max_full = np.max(abs_full)
        if max_full < 0.003:
            img_name = ""
            if plot_output_path:
                img_name = plot_waveform_and_spectrogram(
                    data, fs, task_info, plot_output_path,
                    np.array([], dtype=int), full_env
                )
            return {
                "課題名": task_info["label"],
                "測定時間(秒)": duration,
                "総音節回数": 0,
                "秒間音節回数(回/秒)": 0.0,
                "ぱたかセット換算": "-",
                "波形_スペクトログラム画像": img_name
            }

        act = np.where(abs_full > max_full * 0.03)[0]
        pad = int(fs * 0.05)
        st = max(0, act[0] - pad) if len(act) else 0
        en = min(len(data), act[-1] + pad) if len(act) else len(data)
        trimmed = data[st:en]
        actual_dur = len(trimmed) / fs
        calc_dur = max(actual_dur, 1.0)

        env = np.convolve(np.abs(trimmed), np.ones(win) / win, mode="same")
        noise_floor = np.percentile(env, 15)

        # 有音区間（ノイズフロア超）の包絡線平均値を基準にする
        active_env = env[env > noise_floor * 1.5]
        mean_amp = float(np.mean(active_env)) if len(active_env) > 0 else float(np.mean(env))

        # 平均包絡線（mean_amp）を基準に閾値と山の際立ち度を設定
        th = max(mean_amp * 0.25, noise_floor * 1.8, 0.003)
        prominence = max(th * 1.1, mean_amp * 0.3)

        # 最小ピーク間隔：0.09秒（理論上限 約11.1回/秒、長い音節の多重カウントを抑制）
        min_distance = max(1, int(fs * 0.09))

        # 極端に短いスパイクノイズを除外するための最小ピーク幅（20ms）
        min_width = max(1, int(fs * 0.02))

        peaks, _ = find_peaks(
            env,
            height=th,
            distance=min_distance,
            prominence=prominence,
            width=min_width
        )
        syll_cnt = len(peaks)
        sps = round(syll_cnt / calc_dur, 2)
        set_info = (
            f"{round(syll_cnt / 3.0, 2)} セット ({round((syll_cnt / 3.0) / calc_dur, 2)} セット/秒)"
            if task_info["name"] == "Pataka" else "-"
        )
        img_name = ""
        if plot_output_path:
            img_name = plot_waveform_and_spectrogram(
                data, fs, task_info, plot_output_path,
                peaks + st, full_env, th, (st / fs, en / fs)
            )

        print(f"\n--- 音響解析結果 ({task_info['label']}) ---")
        print(f"-> 総音節回数: {syll_cnt} 回 | 秒間回数: {sps} 回/秒 (発話実時間: {actual_dur:.2f}秒)")
        if task_info["name"] == "Pataka":
            print(f"-> 「ぱたか」セット換算: {set_info}")
        if img_name:
            print(f"-> 波形・スペクトログラム保存: {img_name}")

        return {
            "課題名": task_info["label"],
            "測定時間(秒)": duration,
            "総音節回数": syll_cnt,
            "秒間音節回数(回/秒)": sps,
            "ぱたかセット換算": set_info,
            "波形_スペクトログラム画像": img_name
        }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    subject_folder = f"{subject_id}_{subject_name}" if subject_name else subject_id
    date_dir = os.path.join(RESULTS_DIR, subject_folder, datetime.datetime.now().strftime("%Y%m%d"))
    os.makedirs(date_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_tag = f"Diadochokinesis_All_{timestamp}_{subject_folder}"
    output_dir = os.path.join(date_dir, file_tag)
    os.makedirs(output_dir, exist_ok=True)
    txt_file = os.path.join(output_dir, f"{file_tag}_results.txt")

    print(f"\n結果保存先: {output_dir}")

    all_results = []
    total_tasks = len(task_options)

    for idx, task_info in enumerate(task_options, start=1):
        print(f"\n>>> 課題 {idx}/{total_tasks}: {task_info['label']} を開始します")
        if not show_start_instruction(task_info, idx, total_tasks):
            break

        audio_file_path = os.path.join(output_dir, f"task_{idx}_{task_info['name']}_recorded.wav")
        plot_image_path = os.path.join(output_dir, f"task_{idx}_{task_info['name']}_spectrogram.png")

        root = tk.Tk()
        root.title(f"ディアドココキネシス ({idx}/{total_tasks})")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        root.configure(bg="white")

        tk.Label(
            root,
            text=f"【 課題 {idx}/{total_tasks}: {task_info['label']} 】\nできるだけ速く繰り返してください",
            font=("Meiryo", 42, "bold"), bg="white"
        ).pack(expand=True, pady=(50, 20))
        timer_label = tk.Label(
            root, text=f"残り時間: {default_duration} 秒",
            font=("Meiryo", 72, "bold"), fg="red", bg="lightyellow", pady=30
        )
        timer_label.pack(fill=tk.X, side=tk.BOTTOM)
        status_label = tk.Label(
            root, text="【準備中】Enter キーで開始 / Esc キーで実験終了",
            font=("Meiryo", 28, "bold"), fg="blue", bg="lightgreen", pady=20
        )
        status_label.pack(fill=tk.X, side=tk.BOTTOM)

        rec_audio = [None]
        t_val = [default_duration]
        rec_started = [False]
        aborted = [False]

        def update_timer():
            if not rec_started[0]:
                return
            if t_val[0] > 0:
                t_val[0] -= 1
                timer_label.config(text=f"残り時間: {t_val[0]} 秒")
                root.after(1000, update_timer)
            else:
                timer_label.config(text="終了！", fg="green", bg="lightgreen")
                status_label.config(text="【終了】解析中...", fg="gray", bg="lightgray")
                root.after(500, root.quit)

        def start_rec(e=None):
            if rec_started[0]:
                return
            rec_started[0] = True
            status_label.config(text="【録音中】発話してください！", fg="white", bg="red")
            try:
                rec_audio[0] = sd.rec(int(default_duration * FS), samplerate=FS, channels=1, dtype="float32")
            except Exception as e:
                print(f"[録音開始エラー] {e}")
                root.quit()
                return
            root.after(1000, update_timer)
            return "break"

        def cancel_rec(e=None):
            aborted[0] = True
            try:
                sd.stop()
            except Exception:
                pass
            root.quit()
            return "break"

        root.bind_all("<Return>", start_rec)
        root.bind_all("<KP_Enter>", start_rec)
        root.bind_all("<space>", start_rec)
        root.bind_all("<Escape>", cancel_rec)
        force_window_focus(root)
        root.after(100, lambda: force_window_focus(root))
        root.mainloop()
        try:
            root.destroy()
        except Exception:
            pass

        if aborted[0]:
            break
        if rec_audio[0] is None:
            continue
        try:
            sd.wait()
        except Exception:
            pass
        sf.write(audio_file_path, rec_audio[0], FS)

        analysis = analyze_diadochokinesis_acoustic(
            audio_path=audio_file_path,
            task_info=task_info,
            duration=default_duration,
            plot_output_path=plot_image_path
        )
        all_results.append(analysis)
        time.sleep(0.5)

    if all_results:
        with open(txt_file, "w", encoding="utf-8") as f:
            f.write("==================================================\n")
            f.write("       ディアドココキネシス 総合評価結果（音響ピーク解析）\n")
            f.write("==================================================\n\n")
            for idx, res in enumerate(all_results, start=1):
                f.write(f"--- 課題 {idx}: {res['課題名']} ---\n")
                f.write(f"■ 測定時間: {res['測定時間(秒)']} 秒\n")
                f.write(f"■ 総音節回数: {res['総音節回数']} 回\n")
                f.write(f"■ 秒間音節回数: {res['秒間音節回数(回/秒)']} 回/秒\n")
                if res["ぱたかセット換算"] != "-":
                    f.write(f"■ 「ぱたか」3音節セット換算: {res['ぱたかセット換算']}\n")
                if res["波形_スペクトログラム画像"]:
                    f.write(f"■ 波形・スペクトログラム画像: {res['波形_スペクトログラム画像']}\n")
                f.write("\n")
        print(f"[保存完了] 総合結果: {txt_file}")


# ==============================================================================
# エントリーポイント（CLI引数 / GUIメニュー両対応）
# ==============================================================================

TASK_DISPATCH = {
    "Naming": run_naming_task,
    "ActionDescription": run_action_description_task,
    "Description": run_description_task,
    "ReadAloud": run_read_aloud_task,
    "Repetition": run_repetition_task,
    "WordFluency": run_word_fluency_task,
    "Diadochokinesis": run_diadochokinesis_task,
}


def main():
    args = sys.argv[1:]
    selected_task = None
    subject_id = None
    subject_name = ""

    if args:
        first_key = args[0].strip().strip('"').strip("'").lower()
        if first_key in TASK_ALIASES:
            selected_task = TASK_ALIASES[first_key]
            if len(args) >= 2:
                subject_id = safe_filename_part(args[1].strip().strip('"').strip("'"))
            if len(args) >= 3:
                subject_name = safe_filename_part(args[2].strip().strip('"').strip("'"))
        else:
            subject_id = safe_filename_part(args[0].strip().strip('"').strip("'"))
            if len(args) >= 2:
                subject_name = safe_filename_part(args[1].strip().strip('"').strip("'"))

    if not subject_id:
        p_info = gui_input_participant_info()
        if not p_info:
            sys.exit(0)
        subject_id, subject_name = p_info

    # コマンドラインで直接課題指定された場合は1回実行して終了
    if selected_task:
        TASK_DISPATCH[selected_task](subject_id, subject_name)
        return

    # GUIメニューから選択する場合は、連続して別課題も選べるループにする
    while True:
        chosen = gui_select_task(subject_id, subject_name)
        if not chosen:
            break
        TASK_DISPATCH[chosen](subject_id, subject_name)


if __name__ == "__main__":
    main()