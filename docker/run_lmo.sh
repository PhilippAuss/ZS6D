#!/bin/bash
# LM-O evaluation of ZS6D. Usage: bash docker/run_lmo.sh <work dir> [step ...]
# Steps (default: data render prepare sam gt score). Every step can be repeated: finished parts are kept.
#   sam   shipped masks           gt    ground-truth masks, visible part (BOP folder mask_visib)
#   full  extra run, no criterion: ground-truth masks, whole silhouette (BOP folder mask)
# Optional settings: CPUS (2), MEMORY (6g), NAME (container name, zs6d-lmo).
set -euo pipefail
WORK=$(realpath -m "$1"); shift
STEPS=${*:-data render prepare sam gt score}
CODE=$(cd "$(dirname "$0")/.." && pwd)
IMG=zs6d-lmo
OBJECTS="1 5 6 8 9 10 11 12"
LIMITS=(--rm --init --name "${NAME:-zs6d-lmo}" --cpus="${CPUS:-2}" --memory="${MEMORY:-6g}" --memory-swap="${MEMORY:-6g}" --user "$(id -u):$(id -g)" -v "$WORK/bop:/bop" -v "$WORK/out:/out")
mkdir -p "$WORK/bop/lmo" "$WORK/out/results" "$WORK/out/templates/lmo"
gpu() { timeout 3000 docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all "${LIMITS[@]}" "$@"; }
cpu() { timeout 3000 docker run -e NVIDIA_VISIBLE_DEVICES=void --network none "${LIMITS[@]}" "$@"; }

for step in $STEPS; do
  echo "== $step $(date +%T)"
  case $step in
  data)
    for f in lmo_base lmo_models lmo_test_bop19; do
      [ -e "$WORK/bop/.$f" ] && continue
      curl -fsSL --retry 3 -o "$WORK/$f.zip" "https://huggingface.co/datasets/bop-benchmark/lmo/resolve/main/$f.zip"
      if [ $f = lmo_base ]; then unzip -qo "$WORK/$f.zip" -d "$WORK/bop"; else unzip -qo "$WORK/$f.zip" -d "$WORK/bop/lmo"; fi
      touch "$WORK/bop/.$f"
    done ;;
  render)
    for o in $OBJECTS; do
      [ -e "$WORK/out/templates/lmo/obj_$o/000300.png" ] && continue
      gpu -v "$CODE/gts:/gts:ro" $IMG:render blenderproc run --blender-install-path /opt/blender --temp-dir /tmp \
        /render/render_templates.py --bop /bop/lmo --template_gt /gts/template_gts/linemod_template_gt.json \
        --out /out/templates/lmo --obj "$o" > "$WORK/out/render_$o.log" 2>&1
      grep "\[render\]" "$WORK/out/render_$o.log"
    done
    cpu $IMG:demo python /code/docker/lmo_inputs.py check ;;
  prepare)
    cpu $IMG:demo python /code/docker/lmo_inputs.py poses
    gpu --network none $IMG:demo xvfb-run -a python /code/prepare_templates_and_gt.py \
      --config_file /code/docker/cfg_lmo_templates.json
    cpu $IMG:demo python /code/docker/lmo_inputs.py split ;;
  sam|gt|full)
    for o in $OBJECTS; do
      [ -e "$WORK/out/results/.${step}_$o" ] && continue
      gpu --network none $IMG:demo python /code/evaluate_zs6d_bop.py \
        --config_file "./inputs/${step}_${o}_cfg.json" > "$WORK/out/eval_${step}_$o.log" 2>&1
      touch "$WORK/out/results/.${step}_$o"; echo "$step obj $o done $(date +%T)"
    done ;;
  score)
    for m in sam gt full; do
      [ -e "$WORK/out/results/.${m}_12" ] || continue
      cpu $IMG:demo python /code/docker/lmo_inputs.py merge $m
      cpu $IMG:demo python /code/docker/own_check.py ./results/zs6d${m}_lmo-test.csv
      # System libffi first: the one of conda keeps Mesa's EGL (depth rendering for VSD, software) from loading.
      cpu -e LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7 -e EGL_PLATFORM=surfaceless -e BOP_PATH=/bop -w /code/bop_toolkit $IMG:demo python scripts/eval_bop19_pose.py \
        --result_filenames=zs6d${m}_lmo-test.csv --results_path=/out/results --eval_path=/out/bop_eval \
        > "$WORK/out/bop_$m.log" 2>&1
      python3 - "$m" "$WORK/out/bop_eval/zs6d${m}_lmo-test/scores_bop19.json" <<'PY'
import json, sys
paper, tol = {"sam": (0.298, 0.030), "gt": (0.527, 0.040), "full": (0.527, None)}[sys.argv[1]]
s = json.load(open(sys.argv[2]))
ar = s["bop19_average_recall"]
print("[demo] %s masks: AR %.4f (VSD %.4f, MSSD %.4f, MSPD %.4f); paper %.3f" % (sys.argv[1], ar, s["bop19_average_recall_vsd"],
      s["bop19_average_recall_mssd"], s["bop19_average_recall_mspd"], paper))
if sys.argv[1] == "full":
    print("[demo] extra run, not part of the criterion")
else:
    print("[demo] RESULT: %s (tolerance %.3f)" % ("PASS" if abs(ar - paper) <= tol else "FAIL", tol))
PY
    done ;;
  esac
done
