#!/bin/bash
# Run the final experiments of one group, with all seeds.
#
# usage: run_final.sh WORKERS [GROUP]      (WORKERS: how many experiments run at once)
#
# test_force  4 tasks, 6 methods, 20 seeds (480 runs), then the shared attack on all of them.
#             Seeds 10-29, and 40-59 for InvertedPendulum
# own_force   Hopper, Walker2d and HalfCheetah, 4 methods, seeds 10-29 (240 runs)
# longer      Walker2d and HalfCheetah, 6 methods, seeds 30-39 (120 runs)
cd "$(dirname "$0")" || exit 1
workers=${1:?give the number of parallel workers}
group=${2:-test_force}

methods="baseline rarl rap_original rap rose_s rose"
seeds=$(seq 10 29)
case $group in
  test_force) tasks="InvertedPendulum Hopper Walker2d HalfCheetah" ;;
  own_force)  tasks="Hopper Walker2d HalfCheetah" methods="rarl rap_original rap rose_s" ;;
  longer)     tasks="Walker2d HalfCheetah" seeds=$(seq 30 39) ;;
  *) echo "unknown group: $group"; exit 1 ;;
esac

list_experiments() {
  for seed in $seeds; do
    for task in $tasks; do
      task_seed=$seed
      if [ "$task" = InvertedPendulum ]; then task_seed=$((seed + 30)); fi
      for method in $methods; do
        echo "$task $method $task_seed"
      done
    done
  done
}

# each worker gets its own number in WORKER, which env.sh uses for the compile folder
list_experiments | sed "s/$/ $group/" | xargs --process-slot-var=WORKER -P "$workers" -L 1 ./final_seed.sh

# the shared attack needs the attackers of every agent, so it comes last
if [ "$group" = test_force ]; then
  mkdir -p runs/test_force/shared_attack
  one_shared() {
    . ./env.sh || exit 1
    log=runs/test_force/shared_attack/$1_$2_s$3.log
    python -u shared_attack.py runs/test_force "$1" "$2" "$3" > "$log" 2>&1 \
      || echo "FAILED shared attack $1_$2_s$3, see experiments/$log"
  }
  export -f one_shared
  list_experiments | xargs --process-slot-var=WORKER -P "$workers" -L 1 bash -c 'one_shared "$@"' _
fi
