#!/usr/bin/env bash
# ICASSP 回覆:合成語音人工標註的準備(約 20~30 分鐘,GPU 只用在合成 60 句)。
#   1. 兩位標註者在 80 個真人片段上的一致性(現有資料)
#   2. 找出 Table 5 的 H token 所在句子,在 10 個條件上算模型內部時長,比對 Table 5 的 pred_dur → 找出當初用的條件
#   3. 用那個條件合成這些句子(生成種子 1234),MFA 對齊,切成與真人片段相同格式的片段
#   4. 標註包:~/hakka_tts/annotation_task/synth_kit/(A_teacher、B_kenfang 各一份;key_DO_NOT_SHARE.csv 不要給標註者)
#   bash rb_annot.sh                     # 條件自動選(與 Table 5 最接近的)
#   COND="rbh_sixian_48h=sixian rbh_hailu_48h=hailu" bash rb_annot.sh     # 手動指定(名稱格式 rbh_<腔>_<資料量>)
#   標完後:python rb_annot.py score --kit ~/hakka_tts/annotation_task/synth_kit
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=${HAKKA_ROOT:-$HOME/hakka_tts}; E=$H/exp_c/eval; O=$H/exp_c/rb/annot; KIT=${KIT:-$H/annotation_task/synth_kit}
mkdir -p "$O" "$H/runs"
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate tts; set -u
cd "$HERE"

echo "===== 1. 真人片段的標註者一致性"
python rb_annot.py agree --out "$O/agree_natural.md"

echo "===== 2. Table 5 的 token 與當初的條件"
python rb_annot.py lists --out-dir "$O" || exit 1
ID=()
for d in sixian hailu; do for h in 1h 5h 10h 30h 48h; do
  n=rbh_ident_${d}_$h
  [ -f "$E/$n/syllables.csv" ] || python c_eval.py --exp "hakka_joint_${d}_ladder_$h" --dialect "$d" --which best \
      --filelist "$O/htok_$d.txt" --name "$n" --n-boot 10 > "$H/runs/$n.log" 2>&1 || echo "★ 失敗:$n"
  ID+=("$n=$d")
done; done
python rb_annot.py ident --htokens "$O/htokens.json" --eval-root "$E" --cond "${ID[@]}" --best-out "$O/best.txt"

echo "===== 3. 合成、MFA 對齊($(date '+%m-%d %H:%M'))"
if [ -z "${COND:-}" ]; then
  COND=$(sed 's/rbh_ident_/rbh_/g' "$O/best.txt")
fi
echo "  使用的條件:$COND"
for spec in $COND; do
  name=${spec%%=*}; d=${spec##*=}; h=${name##*_}
  [ -f "$E/$name/d1_rows.csv" ] || bash "$HERE/d1_pipeline.sh" "$d" "$name" "hakka_joint_${d}_ladder_$h" --which best \
      --filelist "$O/htok_$d.txt" --per-spk 1000 --gen-seeds 1234 > "$H/runs/$name.log" 2>&1 || echo "★ 失敗:$name"
  set +u; conda activate tts; set -u
done

echo "===== 4. 標註包"
python rb_annot.py kit --htokens "$O/htokens.json" --eval-root "$E" --cond $COND --out "$KIT"
echo "完成($(date '+%m-%d %H:%M'))"
