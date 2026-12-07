"""ICASSP 回覆:合成語音的人工母音標註(評審 4EDC、A3F5、022C)。不需要 GPU(合成由 rb_annot.sh 呼叫 d1_pipeline.sh)。

資料(~/hakka_tts/annotation_task/):
  dual_reference_table_FINAL_20260902.csv   Table 5 的 token(H01~H60):真人 MFA 時長、專家時長、模型內部時長 pred_dur
  heldout_expert_validation.csv             同一批 token 的檔名、語者、音節、類別
  A_teacher/、B_kenfang/、對照表.csv         80 個真人片段,兩位標註者各標一次(tier「vowel」,中間那一格是母音)

子命令:
  agree   兩位標註者在 80 個真人片段上的一致性(MAE、r、ICC)與 MFA 的差距——現有資料,馬上可報
  lists   建立 H token 所在句子的 filelist(每腔一份),給 c_eval / d1_pipeline 用
  ident   比對各訓練條件的模型內部時長與 Table 5 的 pred_dur,找出 Table 5 當初用的條件
  kit     從指定條件的合成語音切出 H token 的片段(切法同真人片段:MFA 母音前後各 0.2 秒),
          加入 10 個已標過的真人片段做「同一位標註者重標」,匿名、隨機排序,兩位標註者各一份空白 TextGrid
  score   收回標註後:同一批 token 上的模型內部、MFA 波形、人工波形三種量法的偏差,與標註者一致性
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hakka_c import config as C  # noqa: E402
from hakka_c.textgrid import find_tier, read_textgrid  # noqa: E402

A = Path("~/hakka_tts/annotation_task").expanduser()
DUAL = "dual_reference_table_FINAL_20260902.csv"
PAD = 0.2                       # 真人片段的切法:MFA 母音起點前、終點後各 0.2 秒
SR_OUT = 48000                  # 與真人片段相同的取樣率
SEED = 1234                     # 合成用的生成種子


def rcsv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wcsv(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def is_et(t):
    return str(t).lower().startswith("enter")


def htokens(root):
    """H token:Table 5 的時長 + 檔名、語者。"""
    meta = {r["target_id"]: r for r in rcsv(root / "heldout_expert_validation.csv")}
    out = []
    for r in rcsv(root / DUAL):
        m = meta[r["tid"]]
        out.append({"tid": r["tid"], "dialect": r["dialect"], "stem": m["stem"], "spk": m["speaker"], "syllable": r["syllable"],
                    "entering": is_et(r["type"]), "mfa_dur": float(r["mfa_dur"]), "expert_dur": float(r["expert_dur"]),
                    "pred_dur": float(r["pred_dur"]) if r.get("pred_dur") else np.nan})
    return out


def vowel_dur(tg):
    """標註者的母音:tier「vowel」的中間一格(三格時);否則取唯一有文字的一格。回傳 (起, 訖) 秒,沒標回傳 None。"""
    iv = find_tier(read_textgrid(tg), "vowel")
    if len(iv) == 3:
        return iv[1][0], iv[1][1]
    lab = [x for x in iv if x[2].strip()]
    return (lab[0][0], lab[0][1]) if len(lab) == 1 else None


def icc21(x, y):
    """ICC(2,1),兩位評分者、絕對一致。"""
    X = np.column_stack([x, y]).astype(float)
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agree_stats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return {"n": len(a), "mae": float(np.abs(a - b).mean()), "mean_diff": float((a - b).mean()),
            "r": float(np.corrcoef(a, b)[0, 1]), "icc": float(icc21(a, b))}


def fmt_agree(s):
    return f"n = {s['n']}、MAE {s['mae']:.1f} ms、平均差 {s['mean_diff']:+.1f} ms、r = {s['r']:.3f}、ICC(2,1) = {s['icc']:.3f}"


# ---------------------------------------------------------------- agree
def cmd_agree(args):
    root = Path(args.root).expanduser()
    key = {r["編號"]: r for r in rcsv(root / "對照表.csv")}
    mfa = {r["id"]: float(r["mfa_dur"]) for r in rcsv(root / "etvde_validation_table.csv")}
    rows = []
    for k, r in sorted(key.items()):
        ta, tb = vowel_dur(root / "A_teacher" / f"{k}.TextGrid"), vowel_dur(root / "B_kenfang" / f"{k}.TextGrid")
        if ta is None or tb is None:
            continue
        rows.append({"id": k, "group": r["組別"], "et": "_entering" in r["組別"], "a": 1000 * (ta[1] - ta[0]),
                     "b": 1000 * (tb[1] - tb[0]), "m": mfa.get(k, np.nan)})
    L = [f"# 真人片段的標註者一致性(A = 專家、B = 第二位標註者;{len(rows)} 個片段)\n"]
    for lab, sel in (("全部", lambda r: True), ("入聲", lambda r: r["et"]), ("舒聲", lambda r: not r["et"])):
        rs = [r for r in rows if sel(r)]
        L.append(f"- {lab}:A vs B {fmt_agree(agree_stats([r['a'] for r in rs], [r['b'] for r in rs]))}")
        rs = [r for r in rs if np.isfinite(r["m"])]
        L.append(f"  - A vs MFA:{fmt_agree(agree_stats([r['a'] for r in rs], [r['m'] for r in rs]))}")
    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).expanduser().write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- lists
def cmd_lists(args):
    root, out = Path(args.root).expanduser(), Path(args.out_dir).expanduser()
    toks = htokens(root)
    out.mkdir(parents=True, exist_ok=True)
    for d in C.DIALECTS:
        stems = {t["stem"] for t in toks if t["dialect"] == d}
        lines = {}
        for fl in sorted((C.MATCHA / "data" / "hakka" / "joint" / d).glob("*.txt")):
            for line in open(fl, encoding="utf-8"):
                st = Path(line.split("|")[0]).stem
                if st in stems and st not in lines and line.count("|") >= 2:
                    lines[st] = line if line.endswith("\n") else line + "\n"
        miss = sorted(stems - set(lines))
        (out / f"htok_{d}.txt").write_text("".join(lines[s] for s in sorted(lines)), encoding="utf-8")
        print(f"{d}:{len(lines)} 句{(';找不到 ' + str(miss)) if miss else ''} → {out / f'htok_{d}.txt'}")
    json.dump(toks, open(out / "htokens.json", "w"), ensure_ascii=False, indent=1)


def match(tok, rows):
    """在逐音節表找 token:同一句、同一音節文字;多個時取真人時長最接近 Table 5 MFA 時長者。"""
    cand = [r for r in rows if r["stem"] == tok["stem"] and str(r["word"]).lower() == tok["syllable"].lower()]
    if not cand:
        return None
    return min(cand, key=lambda r: abs(float(r["ref_ms"]) - tok["mfa_dur"]))


# ---------------------------------------------------------------- ident
def cmd_ident(args):
    toks = json.load(open(Path(args.htokens).expanduser()))
    L = ["| 條件 | 對到的 token | 與 Table 5 pred_dur 的平均絕對差 (ms) | 真人時長與 Table 5 MFA 時長的平均絕對差 (ms) |", "|---|---|---|---|"]
    best = {}
    for spec in args.cond:
        name, d = spec.split("=")
        f = Path(args.eval_root).expanduser() / name / "syllables.csv"
        if not f.exists():
            L.append(f"| {name} | (沒有結果) | | |")
            continue
        rows = rcsv(f)
        dt = [t for t in toks if t["dialect"] == d]
        got = [(t, match(t, rows)) for t in dt]
        got = [(t, r) for t, r in got if r is not None]
        e_pred = np.mean([abs(float(r["pred_ms"]) - t["pred_dur"]) for t, r in got]) if got else np.nan
        e_ref = np.mean([abs(float(r["ref_ms"]) - t["mfa_dur"]) for t, r in got]) if got else np.nan
        L.append(f"| {name} | {len(got)}/{len(dt)} | {e_pred:.2f} | {e_ref:.2f} |")
        if d not in best or e_pred < best[d][1]:
            best[d] = (name, e_pred)
    L.append("\n最接近(Table 5 當初用的條件):" + "、".join(f"{d} → {n}({e:.2f} ms)" for d, (n, e) in best.items()))
    print("\n".join(L))
    if args.best_out:
        Path(args.best_out).expanduser().write_text(" ".join(f"{n}={d}" for d, (n, _) in best.items()), encoding="utf-8")


# ---------------------------------------------------------------- kit
def cmd_kit(args):
    import soundfile as sf
    from scipy.signal import resample_poly
    from hakka_c.structure import build_utt
    root = Path(args.root).expanduser()
    toks = json.load(open(Path(args.htokens).expanduser()))
    E = Path(args.eval_root).expanduser()
    conds = dict(spec.split("=")[::-1] for spec in args.cond)          # 腔調 → 評估資料夾名稱
    out = Path(args.out).expanduser()
    if out.exists():
        sys.exit(f"★ {out} 已存在;為避免覆蓋已標好的檔案,請換名稱或先移走")
    clips, why = [], []
    for t in toks:
        name = conds.get(t["dialect"])
        if not name:
            continue
        ev = E / name
        rows = [r for r in rcsv(ev / "d1_rows.csv") if int(float(r["gen_seed"])) == SEED]
        r = match(t, rows)
        if r is None:
            why.append(f"{t['tid']} 找不到音節")
            continue
        b = json.load(open(ev / "bounds" / f"{t['stem']}.json", encoding="utf-8"))
        tgp = next((ev / "mfa_tg").rglob(f"{t['stem']}_g{SEED}.TextGrid"), None)
        utt = build_utt(t["stem"], b["names"], read_textgrid(tgp))
        iv = dict(zip(utt.phone_sym, utt.phone_iv))
        syl = next(s for s in utt.syllables if s.idx == int(float(r["syl_idx"])))
        w0, w1 = iv[syl.nuc]
        a, sr = sf.read(str(ev / "wav" / f"{t['stem']}_g{SEED}.wav"), dtype="float32")
        s0, s1 = max(0, int((w0 - PAD) * sr)), min(len(a), int((w1 + PAD) * sr))
        y = resample_poly(a[s0:s1], 320, 147) if sr == 22050 else a[s0:s1]
        clips.append({"kind": "synth", "tid": t["tid"], "dialect": t["dialect"], "entering": int(t["entering"]), "cond": name,
                      "clip": y, "mfa_on": w0 - s0 / sr, "mfa_off": w1 - s0 / sr, "mfa_syn_ms": 1000 * (w1 - w0),
                      "model_ms": float(r["attn_half_ms"]), "src": f"{t['stem']}_g{SEED}"})
    # 同一位標註者重標:隨機挑已標過的真人片段(入聲、舒聲各半)
    key80 = rcsv(root / "對照表.csv")
    rng = random.Random(20261207)
    et80 = [r for r in key80 if "_entering" in r["組別"]]
    non80 = [r for r in key80 if "_entering" not in r["組別"]]
    for r in rng.sample(et80, args.repeats // 2) + rng.sample(non80, args.repeats - args.repeats // 2):
        y, sr = sf.read(str(root / "A_teacher" / f"{r['編號']}.wav"), dtype="float32")
        clips.append({"kind": "natural_repeat", "tid": r["編號"], "dialect": r["組別"].split("_")[0],
                      "entering": int("_entering" in r["組別"]), "cond": "natural", "clip": y, "mfa_on": np.nan,
                      "mfa_off": np.nan, "mfa_syn_ms": np.nan, "model_ms": np.nan, "src": r["原始token"]})
    rng.shuffle(clips)
    for folder in ("A_teacher", "B_kenfang"):
        (out / folder).mkdir(parents=True)
    keyrows = []
    for k, c in enumerate(clips, 1):
        tok = f"S{k:03d}"
        dur = len(c["clip"]) / SR_OUT
        for folder in ("A_teacher", "B_kenfang"):
            sf.write(out / folder / f"{tok}.wav", c["clip"], SR_OUT, subtype="PCM_16")
            (out / folder / f"{tok}.TextGrid").write_text(
                'File type = "ooTextFile"\nObject class = "TextGrid"\n\nxmin = 0\n'
                f"xmax = {dur}\ntiers? <exists>\nsize = 1\nitem []:\n    item [1]:\n"
                f'        class = "IntervalTier"\n        name = "vowel"\n        xmin = 0\n        xmax = {dur}\n'
                f'        intervals: size = 1\n        intervals [1]:\n            xmin = 0\n            xmax = {dur}\n'
                '            text = ""\n', encoding="utf-8")
        keyrows.append({"tok": tok, **{k2: v for k2, v in c.items() if k2 != "clip"}, "clip_s": round(dur, 4)})
    wcsv(out / "key_DO_NOT_SHARE.csv", keyrows)
    (out / "README_標註說明.txt").write_text(
        "標註方式與先前的真人片段相同:\n"
        "1. 用 Praat 打開 SXXX.wav 與 SXXX.TextGrid(tier 名稱 vowel)。\n"
        "2. 在母音起點與終點各插入一條邊界(共三格),中間那一格就是母音;不用輸入文字。\n"
        "   起點:穩定的週期性與共振峰出現;終點:週期性結束(入聲為塞音閉塞前)。\n"
        "3. 每個片段獨立判斷;片段順序已打亂,請勿參考其他檔案或任何對齊結果。\n"
        "4. A_teacher 給專家、B_kenfang 給第二位標註者,兩人各自標、不要互看。\n", encoding="utf-8")
    n_syn = sum(c["kind"] == "synth" for c in clips)
    print(f"標註包:{out}(合成 {n_syn} 個、重標的真人 {len(clips) - n_syn} 個,共 {len(clips)} 個;每位標註者一份)")
    if why:
        print("略過:", why)


# ---------------------------------------------------------------- score
def boot_ci(v, n=4000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), *np.percentile(d, [2.5, 97.5])


def boot_delta(e, n_, n=4000, seed=0):
    e, n_ = np.asarray(e, float), np.asarray(n_, float)
    rng = np.random.default_rng(seed)
    d = [e[rng.integers(0, len(e), len(e))].mean() - n_[rng.integers(0, len(n_), len(n_))].mean() for _ in range(n)]
    return e.mean() - n_.mean(), *np.percentile(d, [2.5, 97.5])


def f3(c):
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def cmd_score(args):
    root, kit = Path(args.root).expanduser(), Path(args.kit).expanduser()
    toks = {t["tid"]: t for t in htokens(root)}
    key = rcsv(kit / "key_DO_NOT_SHARE.csv")
    orig = {r["編號"]: r for r in rcsv(root / "對照表.csv")}
    rows, rep, miss = [], [], []
    for k in key:
        lab = {}
        for who in ("A_teacher", "B_kenfang"):
            v = vowel_dur(kit / who / f"{k['tok']}.TextGrid")
            lab[who] = 1000 * (v[1] - v[0]) if v else np.nan
        if k["kind"] == "natural_repeat":
            o = vowel_dur(root / "A_teacher" / f"{k['tid']}.TextGrid")
            rep.append((1000 * (o[1] - o[0]) if o else np.nan, lab["A_teacher"]))
            continue
        if not np.isfinite(lab["A_teacher"]):
            miss.append(k["tok"])
            continue
        t = toks[k["tid"]]
        rows.append({"tid": k["tid"], "dialect": t["dialect"], "et": bool(int(k["entering"])), "nat_expert": t["expert_dur"],
                     "model": float(k["model_ms"]), "mfa_syn": float(k["mfa_syn_ms"]), "man_A": lab["A_teacher"], "man_B": lab["B_kenfang"]})
    if not rows:
        print(f"還沒有標註:{len(miss)} 個合成片段的 TextGrid 都還是空白的(要先在 Praat 插入母音起訖兩條邊界、存檔)。")
        return
    L = [f"# 合成語音的人工標註結果({len(rows)} 個合成 token{';未標 ' + str(len(miss)) if miss else ''})\n",
         "偏差 = 合成端時長 − 真人端專家時長(同一個 token)。\n",
         "| 合成端的量法 | 入聲偏差 [95% CI] | 舒聲偏差 [95% CI] | 入聲 − 舒聲 [95% CI] |", "|---|---|---|---|"]
    for lab, col in (("模型內部時長", "model"), ("MFA 波形量測", "mfa_syn"), ("人工標註(專家)", "man_A"), ("人工標註(第二位)", "man_B")):
        e = [r[col] - r["nat_expert"] for r in rows if r["et"] and np.isfinite(r[col])]
        n_ = [r[col] - r["nat_expert"] for r in rows if not r["et"] and np.isfinite(r[col])]
        if len(e) > 2 and len(n_) > 2:
            L.append(f"| {lab} | {f3(boot_ci(e))}(n = {len(e)}) | {f3(boot_ci(n_))}(n = {len(n_)}) | {f3(boot_delta(e, n_))} |")
    L.append("")
    both = [r for r in rows if np.isfinite(r["man_B"])]
    if len(both) > 2:
        L.append(f"- 合成片段,專家 vs 第二位:{fmt_agree(agree_stats([r['man_A'] for r in both], [r['man_B'] for r in both]))}")
    L.append(f"- 合成片段,專家 vs MFA:{fmt_agree(agree_stats([r['man_A'] for r in rows], [r['mfa_syn'] for r in rows]))}")
    rep = [(a, b) for a, b in rep if np.isfinite(a) and np.isfinite(b)]
    if len(rep) > 2:
        L.append(f"- 專家重標同一批真人片段(先前 vs 這次):{fmt_agree(agree_stats(*zip(*rep)))}")
    text = "\n".join(L)
    print(text)
    (kit / "score.md").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("agree")
    p.add_argument("--root", default=str(A))
    p.add_argument("--out")
    p = sub.add_parser("lists")
    p.add_argument("--root", default=str(A))
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("ident")
    p.add_argument("--htokens", required=True)
    p.add_argument("--eval-root", required=True)
    p.add_argument("--cond", nargs="+", required=True, metavar="評估資料夾=腔調")
    p.add_argument("--best-out", help="把各腔最接近的條件寫成「資料夾=腔調 …」給腳本讀")
    p = sub.add_parser("kit")
    p.add_argument("--root", default=str(A))
    p.add_argument("--htokens", required=True)
    p.add_argument("--eval-root", required=True)
    p.add_argument("--cond", nargs="+", required=True, metavar="評估資料夾=腔調")
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=10)
    p = sub.add_parser("score")
    p.add_argument("--root", default=str(A))
    p.add_argument("--kit", required=True)
    args = ap.parse_args()
    {"agree": cmd_agree, "lists": cmd_lists, "ident": cmd_ident, "kit": cmd_kit, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
