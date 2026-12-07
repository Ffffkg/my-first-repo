#!/usr/bin/env bash
# X:第四種架構 XTTS v2(自迴歸語音 token 模型,沒有時長預測器),回應評審 A3F5。
#   與 Matcha-TTS / VITS / Raon-OpenTTS 相同:1 小時訓練清單、同一批測試句(每位語者 50 句 × 5 個生成種子)、
#   同一套 MFA 波形量測(D1);最後把四種架構並列(rb_analysis.py R4、x1_overlap.py 命中率)。
#   先裝好:bash x_setup.sh
#   nohup bash x_run.sh > ~/hakka_tts/runs/x.log 2>&1 &
#   SEEDS="1234"(預設;時間夠再加 "123 2026")  EPOCHS=30
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=${HAKKA_ROOT:-$HOME/hakka_tts}; X=${XTTS_ROOT:-$H/xtts}; E=$H/exp_c/eval; O=$H/exp_c/x
SEEDS=${SEEDS:-1234}; EPOCHS=${EPOCHS:-30}; DIALECTS=${DIALECTS:-"sixian hailu"}
LEX() { [ "$1" = hailu ] && echo hailu_lexicon.txt || echo hakka_lexicon.txt; }
mkdir -p "$O" "$H/runs"
source ~/miniconda3/etc/profile.d/conda.sh
act() { set +u; conda activate "$1"; set -u; }
sfx() { [ "$1" = 1234 ] && echo "" || echo "_s$1"; }
source "$HERE/sys_dirs.sh"
conda env list | awk '{print $1}' | grep -qx xtts || { echo "★ 先執行:bash $HERE/x_setup.sh"; exit 1; }
cd "$HERE"

synth_eval() {  # 實驗 腔調 輸出名稱 [r_synth 其他參數]
  local exp=$1 d=$2 name=$3; shift 3
  act xtts
  python r_synth.py --arch xtts --exp "$exp" --dialect "$d" --name "$name" --no-mcd "$@" || return 1
  python d1_prepare_mfa.py --eval-dir "$E/$name" --dialect "$d" | head -1
  act mfa
  mfa align "$E/$name/mfa_corpus" "$H/dict/$(LEX "$d")" "$H/aligned/$d/acoustic" "$E/$name/mfa_tg" --clean --single_speaker \
      > "$E/$name/mfa_align.log" 2>&1
  act tts
  python d1_compare.py --eval-dir "$E/$name" --dialect "$d" | sed -n '/## 3/,$p'
}

# ---------------- 1. 煙霧測試:30 句訓練 1 個 epoch + 合成 1 句
if [ ! -f "$O/smoke_ok" ]; then
  echo "===== 煙霧測試($(date '+%m-%d %H:%M'))"
  rm -rf "$X/runs/xtts_smoke" "$E/xtts_smoke"
  act xtts
  python x_train.py --dialect sixian --exp xtts_smoke --epochs 1 --max-utts 30 > "$O/smoke_train.log" 2>&1
  tail -3 "$O/smoke_train.log"
  grep -q "訓練完成" "$O/smoke_train.log" || { echo "★ 煙霧測試訓練失敗,看 $O/smoke_train.log"; exit 1; }
  python r_synth.py --arch xtts --exp xtts_smoke --dialect sixian --name xtts_smoke --per-spk 1 --gen-seeds 1234 --no-mcd \
      > "$O/smoke_synth.log" 2>&1
  [ "$(ls "$E/xtts_smoke/wav" 2>/dev/null | wc -l)" -ge 1 ] || { echo "★ 煙霧測試合成失敗,看 $O/smoke_synth.log"; tail -5 "$O/smoke_synth.log"; exit 1; }
  echo "  合成 ✓($(grep -E '合成長度' "$O/smoke_synth.log"))"
  rm -rf "$X/runs/xtts_smoke" "$E/xtts_smoke"
  touch "$O/smoke_ok"
fi

# ---------------- 2. 微調
for d in $DIALECTS; do for s in $SEEDS; do
  exp=xtts_fair1h_${d}_s$s
  if compgen -G "$X/runs/$exp/**/best_model.pth" > /dev/null || ls "$X/runs/$exp"/*/best_model.pth > /dev/null 2>&1; then continue; fi
  echo "===== 微調 $exp($EPOCHS epochs;$(date '+%m-%d %H:%M'))"
  act xtts
  python x_train.py --dialect "$d" --seed "$s" --epochs "$EPOCHS" --exp "$exp" > "$H/runs/$exp.log" 2>&1
  grep -E "訓練 .* 句|訓練完成|Error|error" "$H/runs/$exp.log" | tail -3
done; done

# ---------------- 3. 合成 + MFA 波形量測
for d in $DIALECTS; do for s in $SEEDS; do
  exp=xtts_fair1h_${d}_s$s; name=xtts_${d}$(sfx "$s")
  [ -f "$E/$name/syllables_wave.csv" ] && continue
  echo "===== 評估 $name($(date '+%m-%d %H:%M'))"
  synth_eval "$exp" "$d" "$name" > "$H/runs/$name.log" 2>&1 || echo "★ 評估失敗:$name(看 $H/runs/$name.log)"
  grep -E "合成長度|ET-VBias|ΔBias|失敗原因" "$H/runs/$name.log" | head -5
  grep -E "對上" "$E/$name/d1_summary.md" 2>/dev/null | head -1
done; done

# ---------------- 4. 四種架構並列
act tts
ARGS=()
for d in $DIALECTS; do
  s1=""; for sf in "" _s123 _s2026; do
    for n in "base_${d}${sf}_step40000" "base_${d}${sf}_step40000_cum"; do [ -f "$E/$n/syllables_wave.csv" ] && { s1+="$E/$n,"; break; }; done
  done
  [ -n "$s1" ] && ARGS+=(--arch "$d:Matcha-TTS=${s1%,}")
  for k in vbase raon_40k xtts; do
    x=$(sys_dirs "$k" "$d"); lab=$k; [ $k = vbase ] && lab=VITS; [ $k = raon_40k ] && lab=Raon-OpenTTS; [ $k = xtts ] && lab=XTTS
    [ -n "$x" ] && ARGS+=(--arch "$d:$lab=$x")
  done
done
python rb_analysis.py --eval-root "$E" --out "$O/x_report.md" "${ARGS[@]}" | sed -n '/## R4/,$p'
for d in $DIALECTS; do
  args=()
  for k in base c6 vbase raon_40k xtts; do x=$(sys_dirs "$k" "$d"); [ -n "$x" ] && args+=(--sys "$k=$x"); done
  echo "===== $d:入聲命中率(與 Matcha Base 比較)"
  python x1_overlap.py --dialect "$d" --base base "${args[@]}" --out "$O/x_hit_$d.md" | sed -n "/## 全部/,/## 排除/p" | grep -v "## 排除"
done
echo "完成($(date '+%m-%d %H:%M'))→ $O/x_report.md"
