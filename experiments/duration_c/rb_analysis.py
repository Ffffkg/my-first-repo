"""ICASSP 2027 審查回覆用的分析(不需要 GPU)。輸入是 d1_pipeline.sh 的評估資料夾(syllables_wave.csv、syllables_attn_d1.csv)。

回應審查意見的四張表:
  R1 波形量測 vs 模型內部時長(論文 10 個基準條件,同一批 100 句、同一個 checkpoint)
     — 「合成端的時長是模型內部分配,不是從波形量的」(三位評審都提到)
  R2 控制母音、語者、音韻環境與參考時長後,入聲是否仍額外偏長(波形量測)
     — 「兩類母音本身不同」「可能只是時長預測器普遍高估短音段」(評審 1、3)
  R3 訓練種子層級的不確定性,與句子重抽分開報告(評審 1)
  R4 其他架構(VITS、Raon-OpenTTS,後者沒有時長預測器,只能從波形量)(評審 2)

    python rb_analysis.py --eval-root ~/hakka_tts/exp_c/eval --out ~/hakka_tts/exp_c/rb/rb_report.md \\
        --seeds sixian:1h=DIR1,DIR2,DIR3 ... --arch sixian:Matcha=DIR1,... --arch sixian:VITS=... --arch sixian:Raon=...
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hakka_c.analysis import summarize  # noqa: E402
from hakka_c.csvio import read_cols  # noqa: E402
from hakka_c.stats import fmt, pearson  # noqa: E402

# 論文 Table 6(模型內部時長、ceil、前 100 句;用來核對重現)
PAPER = {("sixian", "1h"): (24.6, 14.7), ("sixian", "5h"): (35.0, 20.6), ("sixian", "10h"): (5.6, 0.3),
         ("sixian", "30h"): (31.6, 15.9), ("sixian", "48h"): (23.3, 0.4),
         ("hailu", "1h"): (22.3, 8.2), ("hailu", "5h"): (16.9, 0.3), ("hailu", "10h"): (18.0, 0.2),
         ("hailu", "30h"): (17.0, 7.1), ("hailu", "48h"): (18.8, -0.6)}
SCALES = ("1h", "5h", "10h", "30h", "48h")
VOWELS = "aeiou"
B = 1000


def onset_of(word):
    w = re.sub(r"[^a-z]", "", str(word).lower())
    k = 0
    while k < len(w) and w[k] not in VOWELS:
        k += 1
    return w[:k] or "∅"


def load(dirs, kind="wave"):
    """多個資料夾(訓練種子)疊在一起;回傳 dict of arrays,加上 seed 欄。"""
    out = defaultdict(list)
    for k, d in enumerate(dirs):
        f = Path(d) / ("syllables_wave.csv" if kind == "wave" else "syllables_attn_d1.csv")
        if not f.exists():
            return None
        c = read_cols(f)
        n = len(c["stem"])
        for key in ("stem", "spk", "entering", "ref_ms", "pred_ms", "nuc_phone", "word", "prepausal"):
            out[key] += list(c[key])
        out["seed"] += [k] * n
    return {k: np.asarray(v) for k, v in out.items()}


def ci3(point, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return point, lo, hi


def design(c, adj_ref):
    """入聲效果的迴歸設計矩陣:截距、入聲、母音、語者、聲母、停頓前、訓練種子(、參考時長)。只留兩類都有的母音。"""
    et = c["entering"].astype(float) > 0.5
    vow = np.asarray(c["nuc_phone"]).astype(str)
    both = {v for v in set(vow) if (vow[et] == v).sum() >= 3 and (vow[~et] == v).sum() >= 3}
    keep = np.isin(vow, list(both))
    cols = [np.ones(keep.sum()), et[keep].astype(float)]
    for name, arr in (("v", vow), ("s", np.asarray(c["spk"]).astype(str)),
                      ("o", np.array([onset_of(w) for w in c["word"]])), ("g", np.asarray(c["seed"]).astype(str))):
        a = arr[keep]
        for lev in sorted(set(a))[1:]:
            cols.append((a == lev).astype(float))
    cols.append(c["prepausal"][keep].astype(float))
    if adj_ref:
        r = c["ref_ms"][keep].astype(float)
        cols.append(r - r.mean())
    X = np.column_stack(cols)
    y = (c["pred_ms"] - c["ref_ms"]).astype(float)[keep]
    return X, y, np.asarray(c["stem"]).astype(str)[keep], keep.mean()


def boot_groups(stems, rng):
    keys, inv = np.unique(stems, return_inverse=True)
    rows = [np.where(inv == i)[0] for i in range(len(keys))]
    return [np.concatenate([rows[j] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(B)]


def reg_effect(c, adj_ref, seed=0):
    X, y, stems, cover = design(c, adj_ref)
    beta = np.linalg.lstsq(X, y, rcond=None)[0][1]
    rng = np.random.default_rng(seed)
    draws = []
    for idx in boot_groups(stems, rng):
        b = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
        draws.append(b[1])
    return ci3(beta, draws), cover


def cem(c, width=10.0, seed=0):
    """粗化精確配對:同母音、同語者、同訓練種子、參考時長同一個 10 ms 區間;入聲 − 舒聲的偏差(以入聲數加權)。"""
    et = c["entering"].astype(float) > 0.5
    err = (c["pred_ms"] - c["ref_ms"]).astype(float)
    key = np.array([f"{v}|{s}|{g}|{int(r // width)}" for v, s, g, r in
                    zip(c["nuc_phone"], c["spk"], c["seed"], c["ref_ms"].astype(float))])
    stems = np.asarray(c["stem"]).astype(str)

    _, sid = np.unique(key, return_inverse=True)
    K = sid.max() + 1

    def est(idx):
        st, e, m = sid[idx], err[idx], et[idx].astype(float)
        n1, n0 = np.bincount(st, m, K), np.bincount(st, 1 - m, K)
        s1, s0 = np.bincount(st, e * m, K), np.bincount(st, e * (1 - m), K)
        ok = (n1 > 0) & (n0 > 0)
        den = n1[ok].sum()
        num = (n1[ok] * (s1[ok] / n1[ok] - s0[ok] / n0[ok])).sum()
        return (num / den if den else np.nan), den
    p, n_match = est(np.arange(len(err)))
    rng = np.random.default_rng(seed)
    draws = [est(idx)[0] for idx in boot_groups(stems, rng)]
    return ci3(p, draws), n_match / max(et.sum(), 1)


def rel_diff(c, seed=0):
    et = c["entering"].astype(float) > 0.5
    err = (c["pred_ms"] - c["ref_ms"]).astype(float)
    ref = c["ref_ms"].astype(float)
    stems = np.asarray(c["stem"]).astype(str)

    def est(idx):
        m = et[idx]
        return 100 * (err[idx][m].sum() / ref[idx][m].sum() - err[idx][~m].sum() / ref[idx][~m].sum())
    rng = np.random.default_rng(seed)
    return ci3(est(np.arange(len(err))), [est(i) for i in boot_groups(stems, rng)])


def basic(c):
    s, _ = summarize(c, n_boot=2000)
    return s


def seed_table(label, dirs):
    """每個種子:句子重抽 CI;跨種子:平均 ± SD 與 t 分布 95% CI(n = 種子數)。"""
    rows, eb, db = [], [], []
    for k, d in enumerate(dirs):
        c = load([d])
        if c is None:
            continue
        s = basic(c)
        eb.append(s["et_vbias"][0])
        db.append(s["delta_bias"][0])
        rows.append(f"| {label} | 種子 {k + 1} | {fmt(s['et_vbias'])} | {fmt(s['delta_bias'])} |")
    if len(eb) >= 2:
        from math import sqrt
        tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(eb), 2.0)
        for name, v in (("ET-VBias", eb), ("ΔBias", db)):
            v = np.array(v)
            h = tq * v.std(ddof=1) / sqrt(len(v))
            rows.append(f"| {label} | 跨種子 {name} | 平均 {v.mean():+.1f}、SD {v.std(ddof=1):.1f} | 95% CI(t,n={len(v)})[{v.mean() - h:+.1f}, {v.mean() + h:+.1f}] |")
        c = load(dirs)
        s = basic(c)
        rows.append(f"| {label} | 合併(只重抽句子) | {fmt(s['et_vbias'])} | {fmt(s['delta_bias'])} |")
    return rows


def parse_specs(specs):
    out = defaultdict(dict)
    for sp in specs or []:
        left, dirs = sp.split("=", 1)
        d, name = left.split(":", 1)
        ds = [x for x in dirs.split(",") if x]
        if ds:
            out[d][name] = ds
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", action="append", metavar="DIALECT:LABEL=DIR1,DIR2,...")
    ap.add_argument("--arch", action="append", metavar="DIALECT:NAME=DIR1,DIR2,...")
    args = ap.parse_args()
    E = Path(args.eval_root).expanduser()
    L = ["# ICASSP 回覆:補充分析\n"]

    # ---------- R1
    L += ["## R1 波形量測 vs 模型內部時長(論文 10 個條件,同一批 100 句)\n",
          "模型內部 = 論文的量法(ceil + half 規則);波形 = 合成語音用同一個 MFA 重新對齊後量母音核(5 個生成種子平均)。\n",
          "| 條件 | 論文 Table 6 ET-VBias | 重現(模型內部) | 波形 ET-VBias | 波形 NonET-VBias | 波形 ΔBias | 模型 vs 波形 r | 平均 |波形 − 模型| |",
          "|---|---|---|---|---|---|---|---|"]
    rows_wave = {}
    for d in ("sixian", "hailu"):
        for h in SCALES:
            ev = E / f"rb_{d}_{h}"
            w, a = load([ev]), load([ev], "attn")
            if w is None:
                L.append(f"| {d} {h} | {PAPER[(d, h)][0]:+.1f} | (沒有結果) | | | | | |")
                continue
            rows_wave[(d, h)] = w
            sw, sa = basic(w), basic(a)
            rep = json.load(open(ev / "summary.json", encoding="utf-8")) if (ev / "summary.json").exists() else {}
            rp = rep.get("et_vbias", [np.nan])[0]
            et = w["entering"].astype(float) > 0.5
            r = pearson(w["pred_ms"][et], a["pred_ms"][et])
            gap = np.abs(w["pred_ms"][et] - a["pred_ms"][et]).mean()
            L.append(f"| {d} {h} | {PAPER[(d, h)][0]:+.1f} | {rp:+.1f}(同批音節 {sa['et_vbias'][0]:+.1f}) | {fmt(sw['et_vbias'])} | "
                     f"{fmt(sw['nonet_vbias'])} | {fmt(sw['delta_bias'])} | {r:.2f} | {gap:.1f} ms |")
    L.append("\n讀法:重現欄應接近論文;波形 ΔBias 的 CI 不含 0 → 入聲額外偏長在合成語音本身也成立。\n")

    # ---------- R2
    L += ["## R2 控制母音、語者、音韻環境與參考時長後的入聲效果(波形量測,ms)\n",
          "| 條件 | 原始 ΔBias | 迴歸:母音+語者+聲母+停頓前 | 再加參考時長 | 配對(同母音、語者、參考時長 10 ms 區間) | 相對偏差差(百分點) |",
          "|---|---|---|---|---|---|"]

    def r2_row(label, c):
        s = basic(c)
        (e1, cov), (e2, _) = reg_effect(c, False), reg_effect(c, True)
        m, mcov = cem(c)
        rd = rel_diff(c)
        return (f"| {label} | {fmt(s['delta_bias'])} | {fmt(e1)} | {fmt(e2)} | {fmt(m)}(配到 {100 * mcov:.0f}% 入聲) | "
                f"{fmt(rd)} |")
    for (d, h), w in rows_wave.items():
        L.append(r2_row(f"{d} {h}", w))
    L.append("\n讀法:加入參考時長後仍為正 → 不只是「短音段普遍被高估」;相對偏差差 > 0 → 不只是共同的比例性拉長。\n")

    # ---------- R3
    seeds = parse_specs(args.seeds)
    L += ["## R3 訓練種子層級的不確定性(波形量測,ms)\n",
          "| 條件 | | ET-VBias | ΔBias |", "|---|---|---|---|"]
    for d, m in seeds.items():
        for label, dirs in m.items():
            L += seed_table(f"{d} {label}", dirs)
    L.append("\n每個種子各自的 CI 只反映句子重抽;跨種子的 t 區間(n = 3)反映訓練種子之間的變異。\n")

    # ---------- R4
    arch = parse_specs(args.arch)
    L += ["## R4 其他架構(1 小時,波形量測,三個訓練種子合併,ms)\n",
          "| 腔調 | 架構 | ET-VBias | NonET-VBias | ΔBias | 加參考時長的迴歸 | 配對 |", "|---|---|---|---|---|---|---|"]
    for d, m in arch.items():
        for name, dirs in m.items():
            c = load(dirs)
            if c is None:
                L.append(f"| {d} | {name} | (沒有結果) | | | | |")
                continue
            s = basic(c)
            (e2, _), (mm, mcov) = reg_effect(c, True), cem(c)
            L.append(f"| {d} | {name} | {fmt(s['et_vbias'])} | {fmt(s['nonet_vbias'])} | {fmt(s['delta_bias'])} | {fmt(e2)} | "
                     f"{fmt(mm)}({100 * mcov:.0f}%) |")
    text = "\n".join(L)
    Path(args.out).expanduser().write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
