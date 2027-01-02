#!/bin/bash
# Train one policy with the final settings, then run the noise test, the main attack and the second attack.
#
# usage: final_seed.sh TASK METHOD SEED [GROUP]
#
# GROUP   test_force  trained with the force of the test (default, Table 1)
#         own_force   rarl, rap, rap_original and rose_s trained with 1.25 N, their best force in tuning (Table 2)
#         longer      as test_force, with 1000 iterations
#
# Results go to runs/GROUP. Safe to run again: finished steps are skipped.
# N_ITR, ATTACK_ITR and NOISE_EPS, given in front of the command, shorten a quick test.
cd "$(dirname "$0")" && . ./env.sh || exit 1

task=$1
method=$2
seed=$3
group=${4:-test_force}
name=${task}_${method}_s${seed}
out=runs/$group

# force of the test, as a fraction of the maximum
case $task in
  InvertedPendulum) test_force=0.25 ;;    # 2.5 N
  Hopper)           test_force=0.5 ;;     # 2.5 N
  Walker2d)         test_force=0.7 ;;     # 3.5 N
  HalfCheetah)      test_force=2.0 ;;     # 10 N
  *) echo "unknown task: $task"; exit 1 ;;
esac

# settings of each method: size of the 3 hidden layers, step size of the agent, k
# InvertedPendulum has its own settings, the other tasks share one setting per method
if [ "$task" = InvertedPendulum ]; then
  case $method in
    baseline)     hidden=256 agent_kl=0.01 k=3 ;;
    rarl)         hidden=100 agent_kl=0.03 k=3 ;;
    rap)          hidden=256 agent_kl=0.01 k=5 ;;
    rap_original) hidden=100 agent_kl=0.01 k=3 ;;
    rose_s)       hidden=100 agent_kl=0.03 k=3 ;;
    rose)         hidden=100 agent_kl=0.02 k=3 ;;
    *) echo "unknown method: $method"; exit 1 ;;
  esac
else
  case $method in
    baseline)     hidden=256 agent_kl=0.02 k=3 ;;
    rarl)         hidden=256 agent_kl=0.01 k=3 ;;
    rap)          hidden=256 agent_kl=0.03 k=5 ;;
    rap_original) hidden=256 agent_kl=0.01 k=3 ;;
    rose_s)       hidden=100 agent_kl=0.02 k=3 ;;
    rose)         hidden=256 agent_kl=0.01 k=3 ;;
    *) echo "unknown method: $method"; exit 1 ;;
  esac
fi

train_force=$test_force
iterations=0    # the default of the task
case $group in
  test_force) ;;
  own_force)  train_force=0.25 ;;
  longer)     iterations=1000 ;;
  *) echo "unknown group: $group"; exit 1 ;;
esac

mkdir -p "$out/noise" "$out/attack" "$out/second_attack"

fail() {
  echo "FAILED $1 $name, see experiments/$2"
  exit 1
}

if [ ! -e "$out/$name.json" ]; then
  log=$out/$name.log
  python -u run.py --task "$task" --method "$method" --seed "$seed" --k "$k" --adv_fraction "$train_force" \
    --hidden $hidden $hidden $hidden --agent_kl "$agent_kl" --n_itr "${N_ITR:-$iterations}" --grid_eps 1 \
    --out "$out" > "$log" 2>&1 || fail training "$log"
fi

log=$out/noise/$name.log
python -u noise_curve.py --out "$out/noise" --eps "${NOISE_EPS:-50}" "$out/$name.npz" > "$log" 2>&1 \
  || fail "noise test" "$log"

log=$out/attack/$name.log
python -u attack_conv.py "$out/attack" "$test_force" "$out/$name.npz" 0 "${ATTACK_ITR:-500}" > "$log" 2>&1 \
  || fail attack "$log"

if [ "$group" != longer ]; then
  log=$out/second_attack/$name.log
  python -u second_attack.py "$out/second_attack" "$test_force" "$out/$name.npz" "${ATTACK_ITR:-500}" > "$log" 2>&1 \
    || fail "second attack" "$log"
fi

echo "finished $name ($group)"
