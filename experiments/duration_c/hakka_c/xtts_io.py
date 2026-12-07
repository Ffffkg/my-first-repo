"""第四種架構:XTTS v2(Coqui)——GPT 式語言模型自迴歸生成語音 token,沒有時長預測器(何時停止由模型決定)。
評審 A3F5 建議比較的就是這一類(CosyVoice、Qwen3-TTS 為同類,但為中國開發;XTTS 由歐洲的 Coqui 開發)。

文字:沿用 Raon-OpenTTS 的客語拼音(TextGrid words 層,音節以空白分隔;~/hakka_tts/raon/data/<腔>/*.jsonl)。
XTTS 的多語清理會把數字讀成英文單字(聲調數字 24 → twenty four),所以把清理換成「只轉小寫、合併空白」。
需要 xtts 環境(x_setup.sh 建立)。
"""
import os
from pathlib import Path

from . import config as C

XTTS = Path(os.environ.get("XTTS_ROOT", C.HAKKA / "xtts")).expanduser()
BASE = XTTS / "base"                 # 官方 XTTS v2 檔案(model.pth、vocab.json、config.json、dvae.pth、mel_stats.pth)
LANG = "en"                          # 只用來選語言標記;清理已換掉,拼音照原樣送進 BPE
SR_OUT = 24000


def patch_cleaners():
    """訓練與推論都要先呼叫:
    1. XTTS tokenizer 的 multilingual_cleaners 會展開數字;換成只轉小寫、合併空白。
    2. torchaudio 新版讀音檔要 torchcodec(常與 torch 的 CUDA 版本對不上);改用 soundfile 讀,結果相同(float32、[聲道, 樣本])。"""
    import soundfile as sf
    import torch
    import torchaudio
    import TTS.tts.layers.xtts.tokenizer as T
    T.multilingual_cleaners = lambda text, lang: " ".join(str(text).lower().split())

    def _load(path, *args, **kwargs):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(x.T.copy()), sr
    torchaudio.load = _load


def exp_dir(exp):
    return XTTS / "runs" / exp


def find_ckpt(exp):
    """微調輸出的 best_model.pth(驗證損失最低,與論文的 checkpoint 規則一致);沒有就取最後一個 checkpoint。"""
    d = exp_dir(exp)
    best = sorted(d.rglob("best_model.pth"), key=lambda p: p.stat().st_mtime)
    if best:
        return best[-1]
    cks = sorted(d.rglob("checkpoint_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        raise FileNotFoundError(f"{d} 沒有 best_model.pth / checkpoint_*.pth")
    return cks[-1]


def load_model(ckpt=None, device="cuda", log=print):
    """先載入官方 XTTS v2,再覆蓋微調後的權重(GPT 等);回報沒有被覆蓋的參數群組。"""
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    patch_cleaners()
    cfg = XttsConfig()
    cfg.load_json(str(BASE / "config.json"))
    model = Xtts(cfg)
    model.load_checkpoint(cfg, checkpoint_path=str(BASE / "model.pth"), vocab_path=str(BASE / "vocab.json"), use_deepspeed=False)
    if ckpt is not None:
        sd = model.get_compatible_checkpoint_state_dict(Path(ckpt))
        res = model.load_state_dict(sd, strict=False)
        # 推論用的 gpt_inference 與 gpt.gpt.wte 是訓練用 GPT 參數的別名(同一份張量),訓練存檔本來就不含它們
        alias = lambda k: k.startswith("gpt.gpt_inference.") or k == "gpt.gpt.wte.weight"  # noqa: E731
        real = [k for k in res.missing_keys if k.startswith("gpt.") and not alias(k)]
        if real:
            raise RuntimeError(f"微調 checkpoint 缺少 GPT 權重:{real[:5]}")
        n_gpt = sum(1 for k in sd if k.startswith("gpt.") and not alias(k))
        if n_gpt == 0:
            raise RuntimeError(f"{ckpt} 裡沒有任何 GPT 權重")
        groups = sorted({k.split(".")[0] for k in res.missing_keys if not alias(k)})
        log(f"載入微調權重 {ckpt}(GPT 參數 {n_gpt} 組;沿用官方權重的部分:{groups or '無'};多出的鍵 {len(res.unexpected_keys)} 個)")
    model.to(device)
    model.eval()          # Xtts.eval() 不回傳模型本身(回傳 None),所以分開寫
    return model
