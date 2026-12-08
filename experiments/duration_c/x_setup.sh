#!/usr/bin/env bash
# X0:安裝 XTTS v2(Coqui;自迴歸語音 token 模型,沒有時長預測器)。只需跑一次,約 15~30 分鐘(下載約 2 GB)。
#   bash x_setup.sh
#   1. conda 環境 xtts(複製 tts,torch 版本鎖定不變)+ coqui-tts
#   2. 官方 XTTS v2 檔案 → ~/hakka_tts/xtts/base/
#   3. 檢查:載入模型,用客語語者的聲音唸一句英文與一句客語拼音(還沒微調) → ~/hakka_tts/exp_c/x/sanity_*.wav
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=${HAKKA_ROOT:-$HOME/hakka_tts}; X=${XTTS_ROOT:-$H/xtts}
source ~/miniconda3/etc/profile.d/conda.sh
act() { set +u; conda activate "$1"; set -u; }
free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "家目錄剩餘空間 ${free_gb} GB(環境約 10 GB、模型約 2 GB、每次微調存檔約 2~5 GB)"
[ "$free_gb" -ge 25 ] || { echo "★ 剩餘空間不到 25 GB"; exit 1; }

echo "===== 1. conda 環境 xtts"
conda env list | awk '{print $1}' | grep -qx xtts || conda create -y -q -n xtts --clone tts > /dev/null
act xtts
python - > /tmp/xtts_constraints.txt <<'PY'
import importlib.metadata as md
for p in ("torch", "torchaudio", "numpy"):
    try:
        print(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        pass
PY
echo "  鎖定版本:$(tr '\n' ' ' < /tmp/xtts_constraints.txt)"
# transformers 5.x 把 past_key_values 改成 cache,coqui-tts 0.28 的 XTTS 生成會壞掉 → 固定 4.x
pip install -q -c /tmp/xtts_constraints.txt "coqui-tts>=0.27,<0.29" "huggingface_hub>=0.36" "transformers>=4.57,<5"
# coqui-tts 在 torch >= 2.9 會檢查 torchcodec 是否安裝。PyPI 的版本是 CUDA 13 編譯,與 cu128 的 torch 載入不了,
# 改裝 PyTorch 官方 cu128 套件庫的版本;裝不上就用 PyPI 版(只為通過檢查)。實際讀音檔一律用 soundfile(xtts_io.patch_cleaners)。
CU=$(python -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")
pip uninstall -y -q torchcodec 2>/dev/null || true
pip install -q -c /tmp/xtts_constraints.txt torchcodec --index-url "https://download.pytorch.org/whl/$CU" \
  || pip install -q -c /tmp/xtts_constraints.txt torchcodec
python -c "import torchcodec.decoders; print('  torchcodec 可載入')" 2>/dev/null || echo "  (torchcodec 無法載入;不影響,讀音檔用 soundfile)"
python -c "import torch, TTS, transformers; print('  torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'coqui-tts', TTS.__version__, 'transformers', transformers.__version__)"

echo "===== 2. 官方 XTTS v2 檔案"
mkdir -p "$X/base"
python - "$X/base" <<'PY'
import sys
from huggingface_hub import hf_hub_download
for f in ("model.pth", "config.json", "vocab.json", "dvae.pth", "mel_stats.pth"):
    p = hf_hub_download("coqui/XTTS-v2", f, local_dir=sys.argv[1])
    print("  ", p)
PY

echo "===== 3. 檢查:載入模型並合成(未微調)"
mkdir -p "$H/exp_c/x"
cd "$HERE"
python - "$H" <<'PY'
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, ".")
from hakka_c import xtts_io as X
H = Path(sys.argv[1])
m = X.load_model(None)
p = json.load(open(H / "raon/data/sixian/prompts.json", encoding="utf-8"))["0"]
lat, emb = m.get_conditioning_latents(audio_path=[p["wav"]])
for lab, text in (("en", "the quick brown fox jumps over the lazy dog."), ("hakka", p["text"])):
    torch.manual_seed(1234)
    o = m.inference(text, X.LANG, lat, emb)
    out = H / "exp_c/x" / f"sanity_{lab}.wav"
    sf.write(out, np.asarray(o["wav"], dtype=np.float32), X.SR_OUT)
    print(f"   → {out}({len(o['wav']) / X.SR_OUT:.2f} 秒)")
print("  ✓")
PY
echo "完成。下一步:nohup bash x_run.sh > ~/hakka_tts/runs/x.log 2>&1 &"
