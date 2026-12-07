"""ICASSP 回覆的數字核對(不需要 GPU)。

一、同一批音節的對帳:模型內部時長與波形時長(MFA 量測)用完全相同的音節、相同的真人參考值、相同的權重
    (每個音節一票;波形是 5 個生成種子的平均),所以恆等式
        ΔBias(模型) − ΔBias(波形) = 平均(模型 − 波形 | 入聲) − 平均(模型 − 波形 | 舒聲)
    必須在小數點以下成立。另列:論文原量法(summary.json,全部可解析的音節)與「波形也量得到」的音節數,
    以及因 MFA 對齊失敗或結構對不上而排除的音節數。
二、評審 022C:「是不是時長預測器普遍高估短音段?」在模型內部時長與波形時長上各做一次:
    兩類母音真人時長的分布與重疊範圍;只在重疊範圍內比較;控制母音、語者、聲母、停頓前的迴歸(不放參考時長)。

    python rb_reconcile.py --eval-root ~/hakka_tts/exp_c/eval --out ~/hakka_tts/exp_c/rb/rb_reconcile.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hakka_c.csvio import read_cols  # noqa: E402
from hakka_c.stats import fmt  # noqa: E402
import rb_analysis as RB  # noqa: E402

CONDS = [(d, h) for d in ("sixian", "hailu") for h in RB.SCALES]


def boot(stems, fn, n=2000, seed=0):
    keys, inv = np.unique(stems, return_inverse=True)
    rows = [np.where(inv == i)[0] for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    p = fn(np.arange(len(stems)))
    d = [fn(np.concatenate([rows[j] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(n)]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return p, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="其他評估資料夾名稱(例如三種子 rb_sixian_48h_s123)")
    args = ap.parse_args()
    E = Path(args.eval_root).expanduser()
    names = [f"rb_{d}_{h}" for d, h in CONDS] + list(args.extra)

    L = ["# ICASSP 回覆:數字核對\n",
         "## 一、同一批音節的對帳(ms)\n",
         "波形時長 = 合成語音以同一個 MFA 重新對齊後量得的母音核時長(MFA-estimated waveform durations),5 個生成種子平均;"
         "模型內部 = 論文量法(ceil + half);兩者用完全相同的音節與真人參考值。\n",
         "| 條件 | 論文量法 入聲/舒聲音節數 | 對帳用 入聲/舒聲音節數(排除) | 論文量法 ΔBias | 同批音節 模型 ΔBias | 波形 ΔBias | "
         "量法差距:入聲 | 量法差距:舒聲 | 差距之差 [95% CI] | 恆等式誤差 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        ev = E / name
        if not (ev / "syllables_wave.csv").exists():
            L.append(f"| {name} | (沒有結果) |" + " |" * 8)
            continue
        w, a = read_cols(ev / "syllables_wave.csv"), read_cols(ev / "syllables_attn_d1.csv")
        same = (np.asarray(w["stem"]) == np.asarray(a["stem"])).all() and (w["syl_idx"] == a["syl_idx"]).all()
        if not same:
            L.append(f"| {name} | ★ 波形與模型的音節順序對不上 |" + " |" * 8)
            continue
        sm = json.load(open(ev / "summary.json", encoding="utf-8"))
        et = w["entering"] > 0.5
        ref, pw, pa = w["ref_ms"].astype(float), w["pred_ms"].astype(float), a["pred_ms"].astype(float)
        stems = np.asarray(w["stem"]).astype(str)

        def dbias(p, idx):
            m = et[idx]
            e = p[idx] - ref[idx]
            return e[m].mean() - e[~m].mean()
        dm, dw = dbias(pa, np.arange(len(ref))), dbias(pw, np.arange(len(ref)))
        g_et, g_non = (pa - pw)[et].mean(), (pa - pw)[~et].mean()
        diff = boot(stems, lambda i: (pa - pw)[i][et[i]].mean() - (pa - pw)[i][~et[i]].mean())
        ident = (dm - dw) - (g_et - g_non)
        n_et, n_non = int(et.sum()), int((~et).sum())
        L.append(f"| {name} | {sm['n_et']}/{sm['n_non']} | {n_et}/{n_non}({sm['n_et'] - n_et}/{sm['n_non'] - n_non}) | "
                 f"{sm['delta_bias'][0]:+.2f} | {dm:+.2f} | {dw:+.2f} | {g_et:+.2f} | {g_non:+.2f} | {fmt(diff, 2)} | {ident:.1e} |")
    L.append("\n量法差距 = 平均(模型內部 − 波形);恆等式誤差應為 0(只差浮點誤差)。論文量法與同批音節的 ΔBias 不同,來自排除的音節。\n")

    L += ["## 二、短音段的控制(評審 022C):模型內部與波形各做一次(ms)\n",
          "| 條件 | 量法 | 真人時長 入聲 中位數 [P10, P90] | 舒聲 中位數 [P10, P90] | 舒聲落在入聲 P10–P90 內的比例 | "
          "重疊範圍內 ΔBias | 迴歸(母音+語者+聲母+停頓前,無參考時長) |",
          "|---|---|---|---|---|---|---|"]
    for d, h in CONDS:
        ev = E / f"rb_{d}_{h}"
        for kind, lab in (("attn", "模型內部"), ("wave", "波形")):
            c = RB.load([ev], kind)
            if c is None:
                continue
            et = c["entering"].astype(float) > 0.5
            ref = c["ref_ms"].astype(float)
            q_et = np.percentile(ref[et], [10, 50, 90])
            q_non = np.percentile(ref[~et], [10, 50, 90])
            inside = (ref >= q_et[0]) & (ref <= q_et[2])
            share = inside[~et].mean()
            err = (c["pred_ms"] - c["ref_ms"]).astype(float)
            stems = np.asarray(c["stem"]).astype(str)
            ov = boot(stems, lambda i: err[i][et[i] & inside[i]].mean() - err[i][~et[i] & inside[i]].mean())
            (e1, _) = RB.reg_effect(c, False)
            L.append(f"| {d} {h} | {lab} | {q_et[1]:.0f} [{q_et[0]:.0f}, {q_et[2]:.0f}] | {q_non[1]:.0f} [{q_non[0]:.0f}, {q_non[2]:.0f}] | "
                     f"{100 * share:.0f}% | {fmt(ov)} | {fmt(e1)} |")
    L.append("\n重疊範圍 = 入聲真人時長的第 10~90 百分位;只比較真人時長落在這個範圍內的入聲與舒聲母音。"
             "這裡不把參考時長放進迴歸,避免以含量測誤差的參考值分組所造成的偏差。\n")
    text = "\n".join(L)
    Path(args.out).expanduser().write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
