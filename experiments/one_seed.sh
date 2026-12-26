#!/bin/bash
# Train one policy, then run the noise test and the adversary attack.
#
# usage: one_seed.sh TASK METHOD SEED [K]
#
# Safe to run again: finished steps are skipped.
# Optional settings, given in front of the command:
#   ALGO=ppo               use PPO instead of TRPO, and write to runs/ppo_kK
#   PPO_ARGS="--clip 0.1"  extra PPO options
#   N_ITR, ATTACK_ITR      shorten training or the attack for a quick test
cd "$(dirname "$0")" && . ./env.sh || exit 1

task=$1
method=$2
seed=$3
k=${4:-3}
algo=${ALGO:-trpo}
name=${task}_${method}_s${seed}

# output folders
if [ "$algo" != trpo ]; then
  train_dir=runs/${algo}_k$k
elif [ "$k" != 3 ]; then
  train_dir=runs/final_k$k
else
  train_dir=runs/main
fi
if [ "$train_dir" = runs/main ]; then
  noise_dir=runs/noise_curve
  attack_dir=runs/attack_conv
else
  noise_dir=$train_dir/noise
  attack_dir=$train_dir/conv
fi
mkdir -p "$train_dir" "$noise_dir" "$attack_dir"

# force limit for training and for the attack, as a fraction of the maximum
force=0.25

fail() {
  echo "FAILED $1 $name, see experiments/$2"
  exit 1
}

if [ ! -e "$train_dir/$name.json" ]; then
  log=$train_dir/$name.log
  python -u run.py --task "$task" --method "$method" --seed "$seed" --k "$k" --adv_fraction "$force" \
    --algo "$algo" $PPO_ARGS --n_itr "${N_ITR:-0}" --out "$train_dir" > "$log" 2>&1 || fail training "$log"
fi

if [ ! -e "$noise_dir/$name.json" ]; then
  log=$noise_dir/$name.log
  python -u noise_curve.py --out "$noise_dir" "$train_dir/$name.npz" > "$log" 2>&1 || fail "noise test" "$log"
fi

log=$attack_dir/${name}_f$force.log
python -u attack_conv.py "$attack_dir" "$force" "$train_dir/$name.npz" 0 "${ATTACK_ITR:-500}" > "$log" 2>&1 \
  || fail attack "$log"

echo "finished $name (k=$k, $algo)"
