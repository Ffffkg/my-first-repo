#!/usr/bin/env bash
# ICASSP 2027 審查回覆:補實驗(維持論文原本的架構:同樣 10 個基準條件、同一批前 100 句測試句、同樣的 checkpoint 規則)。
#   1. 論文 10 個條件(四縣、海陸 × 1/5/10/30/48 h)的合成語音,用同一個 MFA 重新對齊,從波形量母音時長(D1 流程)
#      → 回應三位評審共同的意見:合成端不能只用模型內部的時長
#   2. 分析(rb_analysis.py):
#      R1 波形 vs 模型內部時長;R2 控制母音、語者、聲母、停頓前與參考時長後的入聲效果(回應「短音段普遍被高估」)
#      R3 訓練種子層級的不確定性(1 h、10 h 各三個種子,已有的模型);R4 其他架構(VITS、Raon-OpenTTS,已有的結果)
#
#   nohup bash rb_run.sh > ~/hakka_tts/runs/rb.log 2>&1 &
#   SEED_EXPS="實驗名稱:腔調:資料量 ..."   另外有論文的三種子模型時加上(例:hakka_joint_sixian_ladder_48h_s123:sixian:48h)
# 用 GPU:每個條件合成 100 句 × 5 個生成種子 + MFA 對齊約 10–15 分鐘,10 個條件約 2–3 小時;分析約 10 分鐘。
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=${HAKKA_ROOT:-$HOME/hakka_tts}; M=${MATCHA_ROOT:-$HOME/Matcha-TTS}; E=$H/exp_c/eval; O=$H/exp_c/rb
SCALES="1h 5h 10h 30h 48h"
mkdir -p "$O" "$H/runs"
source ~/miniconda3/etc/profile.d/conda.sh
act() { set +u; conda activate "$1"; set -u; }
source "$HERE/sys_dirs.sh"
act tts

echo "===== 0. 找到的 ladder 實驗(論文的基準模型)"
ls -d "$M"/logs/train/*ladder* 2>/dev/null | xargs -n1 basename | grep -v -E "^(c[0-9]+_|dpsrc|vits)" | tee "$O/found_exps.txt"
for d in sixian hailu; do       # 論文的評估句:測試集依檔名排序的前 100 句
  python - "$d" "$O/first100_$d.txt" "$HERE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from hakka_c import config as C
rows = [l for l in open(C.filelist("joint", sys.argv[1], "test"), encoding="utf-8") if l.strip()]
rows = sorted(rows, key=lambda l: Path(l.split("|")[0]).stem)[:100]
Path(sys.argv[2]).write_text("".join(rows), encoding="utf-8")
print(f"  {sys.argv[1]}:前 100 句 → {sys.argv[2]}")
PY
done

run_d1() {  # 實驗 腔調 輸出名稱
  local exp=$1 d=$2 name=$3
  [ -f "$E/$name/syllables_wave.csv" ] && { echo "  已完成:$name"; return 0; }
  [ -d "$M/logs/train/$exp" ] || { echo "★ 找不到實驗 $exp"; return 1; }
  echo "  合成 + MFA:$exp → $name($(date '+%m-%d %H:%M'))"
  bash "$HERE/d1_pipeline.sh" "$d" "$name" "$exp" --which best --filelist "$O/first100_$d.txt" --per-spk 1000 \
      > "$H/runs/$name.log" 2>&1 || echo "★ 失敗:$name(看 $H/runs/$name.log)"
  act tts
  grep -E "ET-VBias|ΔBias" "$H/runs/$name.log" | head -4 | sed 's/^/    /'
}

echo "===== 1. 論文 10 個條件:從合成波形量測($(date '+%m-%d %H:%M'))"
for d in sixian hailu; do for h in $SCALES; do
  run_d1 "hakka_joint_${d}_ladder_$h" "$d" "rb_${d}_$h"
done; done
SEED_ARGS=()
declare -A EXTRA
for spec in ${SEED_EXPS:-}; do
  IFS=: read -r exp d h <<< "$spec"
  name=rb_${d}_${h}_${exp##*_}
  run_d1 "$exp" "$d" "$name" && EXTRA[$d:$h]+="$E/$name,"
done

echo "===== 2. 分析($(date '+%m-%d %H:%M'))"
ceil_dir() { [ -f "$E/$1/syllables_wave.csv" ] && echo "$E/$1" || { [ -f "$E/${1}_cum/syllables_wave.csv" ] && echo "$E/${1}_cum"; }; }
ARGS=()
for d in sixian hailu; do
  s1=""; for sf in "" _s123 _s2026; do x=$(ceil_dir "base_${d}${sf}_step40000") && s1+="$x,"; done
  s10=""; for n in "c4_${d}_10h_base" "c13_${d}_10h_base_s123" "c13_${d}_10h_base_s2026"; do x=$(ceil_dir "$n") && s10+="$x,"; done
  [ -n "$s1" ] && ARGS+=(--seeds "$d:1h=${s1%,}") && ARGS+=(--arch "$d:Matcha-TTS=${s1%,}")
  [ -n "$s10" ] && ARGS+=(--seeds "$d:10h=${s10%,}")
  for key in "${!EXTRA[@]}"; do
    [ "${key%%:*}" = "$d" ] && ARGS+=(--seeds "$d:${key#*:}(論文最大資料量)=$E/rb_${d}_${key#*:},${EXTRA[$key]%,}")
  done
  x=$(sys_dirs vbase "$d") && [ -n "$x" ] && ARGS+=(--arch "$d:VITS=$x")
  x=$(sys_dirs raon_40k "$d") && [ -n "$x" ] && ARGS+=(--arch "$d:Raon-OpenTTS=$x")
done
python "$HERE/rb_analysis.py" --eval-root "$E" --out "$O/rb_report.md" "${ARGS[@]}"
echo "完成($(date '+%m-%d %H:%M'))→ $O/rb_report.md"
