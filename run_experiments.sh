#!/bin/bash
# Problem 3 실험들. 앞 실험 설정에 하나씩 더해가면서 돌린다.
# 사용법: 저장소 루트에서 bash run_experiments.sh
set -e
PY=${PY:-python}
run() {  # 이름, 커밋 메시지, 학습 config, model_refined_config.py에서 바꿀 값들
  name=$1; msg=$2; cfg=$3; shift 3
  for kv in "$@"; do
    key=${kv%%=*}; val=${kv#*=}
    sed -i.bak -E "s/^(    $key: [a-z]+ = )[^ ]+/\1$val/" model_refined_config.py && rm model_refined_config.py.bak
  done
  git add model_refined_config.py configs; git commit -q --allow-empty -m "Problem 3 experiment $name: $msg"
  $PY -u train.py --module model_refined --config $cfg --out runs/$name --device auto > logs/$name.log 2>&1
  $PY evaluate.py --module model_refined --checkpoint runs/$name/best.pt --split val > /dev/null
  echo "$name $(grep 'Best validation' logs/$name.log)"
}
run e1_preln "Pre-LN blocks with a final LayerNorm" configs/small.json 'norm="pre"'
run e2_nodrop "+ dropout 0" configs/small.json dropout=0.0
run e3_lr1e-3 "+ peak learning rate 1e-3" configs/refined_lr1e-3.json
run e4_rope "+ rotary position embedding" configs/refined_lr1e-3.json 'pos_encoding="rope"'
run e5_swiglu "+ SwiGLU FeedForward" configs/refined_lr1e-3.json 'mlp="swiglu"'
run e6_lr2e-3 "+ peak learning rate 2e-3" configs/refined_lr2e-3.json
