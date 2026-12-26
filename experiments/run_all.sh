#!/bin/bash
# Run the main experiments: 3 tasks, 5 methods and 10 seeds,
# with both k = 3 and k = 5 for ROSE and ROSE-S (210 runs).
#
# usage: run_all.sh WORKERS        (how many experiments run at once)
cd "$(dirname "$0")" || exit 1
workers=${1:?give the number of parallel workers}

list_experiments() {
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    for task in InvertedPendulum Hopper Walker2d; do
      for method in baseline rarl rap rose_s rose; do
        echo "$task $method $seed 3"
      done
      for method in rose_s rose; do
        echo "$task $method $seed 5"
      done
    done
  done
}

# each worker gets its own number in WORKER, which env.sh uses for the compile folder
list_experiments | xargs --process-slot-var=WORKER -P "$workers" -L 1 ./one_seed.sh
