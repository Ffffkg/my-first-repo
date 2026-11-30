#!/usr/bin/env bash
# R4b:修正 Raon-OpenTTS 的 MCD。
#   發現:Raon 的 mcd.csv 是在 raon 環境算的(r_synth.py),同一個音檔在 tts 環境(論文其他系統的環境)重算,
#   每句差約 1.6–2.0 dB;Matcha-TTS 在 tts 環境重算只差 0.01–0.02 dB。
#   1. 先在兩個環境各算同 3 個音檔,並列出套件版本,確認差異來自環境
#   2. 所有 Raon 資料夾都在 tts 環境從音檔重算:不濾波的 MCD(取代 mcd.csv,原檔改名 mcd_orig.csv)與 8 kHz 以下的 mcd16.csv
#   3. 重出總表:全頻帶 MCD(final_full_<腔>.md)與 8 kHz 以下 MCD(final_<腔>.md)
#   bash r_mcd_raon.sh       (只用 CPU,約 1 小時;JOBS=8 可加快)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=${HAKKA_ROOT:-$HOME/hakka_tts}; E=$H/exp_c/eval; O=$H/exp_c/r
JOBS=${JOBS:-4}
source ~/miniconda3/etc/profile.d/conda.sh
act() { set +u; conda activate "$1"; set -u; }
source "$HERE/sys_dirs.sh"
act tts
first=$(sys_dirs raon sixian | cut -d, -f1)
echo "===== 1. 同一批音檔在兩個環境的 MCD"
for env in raon tts; do
  act "$env"; echo "[$env 環境]"
  python "$HERE/r_mcd16.py" --dialect sixian --dirs "$first" --probe 3
done
act tts
echo "===== 2. Raon 的 MCD 全部在 tts 環境重算($(date '+%m-%d %H:%M'))"
for d in sixian hailu; do
  dirs=()
  for k in raon raon_oracle raon_40k raon_40k_oracle; do x=$(sys_dirs "$k" "$d"); [ -n "$x" ] && dirs+=(${x//,/ }); done
  python "$HERE/r_mcd16.py" --dialect "$d" --dirs "${dirs[@]}" --rewrite-raw --force --jobs "$JOBS" | grep -E "平均|★"
done
echo "===== 3. 總表($(date '+%m-%d %H:%M'))"
for d in sixian hailu; do
  args=()
  for k in base c6 vbase vxad raon raon_oracle raon_40k raon_40k_oracle; do
    x=$(sys_dirs "$k" "$d"); [ -n "$x" ] && args+=(--sys "$k=$x")
  done
  for band in full 8k; do
    csv=mcd.csv; out=$O/final_full_$d.md
    [ $band = 8k ] && { csv=mcd16.csv; out=$O/final_$d.md; }
    echo "##### $d(MCD:$([ $band = 8k ] && echo '8 kHz 以下' || echo '全頻帶'))"
    python "$HERE/x1_overlap.py" --dialect "$d" --base base "${args[@]}" --mcd-csv "$csv" --out "$out" \
        | sed -n "/## 全部/,/## 排除/p" | grep -v "## 排除"
  done
done
echo "完成($(date '+%m-%d %H:%M'))"
