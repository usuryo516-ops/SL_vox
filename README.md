## 1. フォルダ構造とパス解決の仕組み

**SL_vox** は実行ファイル（`SL_vox.exe`）またはスクリプト（`SL_vox.py`）の配置場所を基準に、刺激データ（`stimuli/`）、モデルキャッシュ（`whisper_model/`）、出力結果（`results/`）、および各種設定ファイルを自動探索します。EXE環境では `SL_vox/SL_vox/SL_vox.exe` のように入れ子配置されるケースがあります。

* 実行場所直下に `stimuli/` フォルダが存在する場合はその場所を基準ルートとし、存在しない場合は親フォルダを基準ルートとして参照します。

* オプション設定ファイル（`cue.json`、`synonyms.json`、`animal_dict.json`）は、`SL_vox.exe`（または `SL_vox.py`）と同じフォルダから読み込まれます。

```
SL_vox/                        # 最上位ルートフォルダ (または基準ルート)
├── SL_vox/                    # EXE実行フォルダ
│   ├── SL_vox.exe             # 7課題統合メイン実行ファイル
│   ├── ffmpeg.exe             # Whisper音声デコード用 (EXE配置フォルダに推奨)
│   ├── cue.json               # [任意] Naming用 ヒントカスタマイズ
│   ├── synonyms.json          # [任意] Naming用 同義語・異名設定
│   └── animal_dict.json       # [任意] WordFluency用 動物名辞書拡張
├── stimuli/                   # 刺激データ格納フォルダ (直下または親フォルダに配置)
│   ├── Naming/                # 呼称課題用画像 (サブフォルダ選択可)
│   ├── ActionDescription/     # 動作説明課題用画像 (サブフォルダ選択可)
│   ├── Description/           # 情景画説明課題用画像 (サブフォルダ選択可)
│   ├── ReadAloud/             # 音読課題用テキスト(.txt)・画像(.jpg/.jpeg/.png)
│   └── Repetition/            # 復唱課題用音声(.wav)・テキスト(.txt)
├── whisper_model/             # [自動生成] Whisper モデルキャッシュフォルダ
└── results/                   # [自動生成] 測定・解析結果出力フォルダ
```