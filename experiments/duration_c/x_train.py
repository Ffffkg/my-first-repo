"""X1:用客語 1 小時資料微調 XTTS v2 的 GPT(自迴歸語音 token 模型)。需要 xtts 環境與 GPU。

沿用官方微調範例(coqui-ai-TTS recipes/ljspeech/xtts_v2/train_gpt_xtts.py)的設定,只改資料與批次大小:
  學習率 5e-6、AdamW(betas 0.9/0.96、weight decay 0.01)、批次 3 × 梯度累積 2;依驗證損失存 best_model.pth。
資料:與 Matcha-TTS / VITS / Raon-OpenTTS 相同的 1 小時訓練清單與驗證清單(~/hakka_tts/raon/data/<腔>/{train,val}.jsonl)。

    python x_train.py --dialect sixian --seed 1234 --epochs 30
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hakka_c import xtts_io as X  # noqa: E402

RAON_DATA = Path(os.environ.get("RAON_ROOT", Path("~/hakka_tts/raon").expanduser())) / "data"


def write_meta(dialect, out, max_utts=0):
    """LJSpeech 格式:wavs/<檔名>.wav(連結到原始 22.05 kHz 錄音)、metadata_{train,val}.csv「檔名|文字|文字」。"""
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    n = {}
    for split in ("train", "val"):
        rows = [json.loads(l) for l in open(RAON_DATA / dialect / f"{split}.jsonl", encoding="utf-8") if l.strip()]
        if max_utts:
            rows = rows[:max_utts]
        with open(out / f"metadata_{split}.csv", "w", encoding="utf-8") as f:
            for r in rows:
                link = out / "wavs" / f"{r['stem']}.wav"
                if not link.exists():
                    link.symlink_to(r["wav"])
                f.write(f"{r['stem']}|{r['text']}|{r['text']}\n")
        n[split] = len(rows)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialect", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-utts", type=int, default=0, help="煙霧測試用:只取前 N 句")
    ap.add_argument("--exp", required=True)
    args = ap.parse_args()
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.configs.xtts_config import XttsAudioConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig
    X.patch_cleaners()

    out = X.exp_dir(args.exp)
    data = out / "data"
    n = write_meta(args.dialect, data, args.max_utts)
    print(f"訓練 {n['train']} 句、驗證 {n['val']} 句 → {out}", flush=True)
    ds = BaseDatasetConfig(formatter="ljspeech", dataset_name=f"hakka_{args.dialect}", path=str(data),
                           meta_file_train="metadata_train.csv", meta_file_val="metadata_val.csv", language=X.LANG)
    model_args = GPTArgs(
        max_conditioning_length=132300, min_conditioning_length=44100, debug_loading_failures=False,
        max_wav_length=255995, max_text_length=200,
        mel_norm_file=str(X.BASE / "mel_stats.pth"), dvae_checkpoint=str(X.BASE / "dvae.pth"),
        xtts_checkpoint=str(X.BASE / "model.pth"), tokenizer_file=str(X.BASE / "vocab.json"),
        gpt_num_audio_tokens=1026, gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True)
    config = GPTTrainerConfig(
        output_path=str(out), model_args=model_args, run_name=args.exp, project_name="hakka_xtts",
        dashboard_logger="tensorboard", audio=XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000),
        datasets=[ds], batch_size=args.batch, batch_group_size=48, eval_batch_size=args.batch, num_loader_workers=4,
        eval_split_max_size=256, print_step=25, plot_step=100, log_model_step=1000, save_step=100000,
        save_n_checkpoints=1, save_checkpoints=True, print_eval=False, epochs=args.epochs, training_seed=args.seed,
        optimizer="AdamW", optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2}, lr=args.lr,
        lr_scheduler="MultiStepLR", lr_scheduler_params={"milestones": [10 ** 9], "gamma": 0.5, "last_epoch": -1},
        test_sentences=[])
    model = GPTTrainer(config)
    train_samples, eval_samples = load_tts_samples(config, eval_split=True, eval_split_max_size=config.eval_split_max_size,
                                                   eval_split_size=config.eval_split_size)
    trainer = Trainer(TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=False, grad_accum_steps=args.accum),
                      config, output_path=str(out), model=model, train_samples=train_samples, eval_samples=eval_samples)
    trainer.fit()
    print(f"訓練完成:{X.find_ckpt(args.exp)}", flush=True)


if __name__ == "__main__":
    main()
