# A beginner's guide to this codebase

This guide explains how the repo is organised, what happens during training, and how to run your first experiment.
You need basic Python and a rough idea of reinforcement learning. Install everything first, using [README.md](../README.md).

## 1. The idea in one minute

We train a robot (the **agent**) to walk, hop or balance. To make it robust, we also train **adversaries**: policies that
push the robot with a small force and try to make it fail. The agent earns the reward, and an adversary earns the
opposite. The methods differ in how many adversaries they use, which ones are updated, and which ones the agent trains against:

| Method | Adversaries | Which ones are updated | The agent trains against |
|---|---|---|---|
| `baseline` | 0 | – | nobody |
| `rarl` | 1 | that one | that one |
| `rap` | 10 | k random ones | the same k |
| `rap_original` | 10 | those that played | a random one for each episode |
| `rose_s` | 10 | the k worst for the agent | the k worst |
| `rose` | 10 | all of them, kept different from each other (SVPG) | the k worst |

`run_all.sh` runs all of these except `rap_original`.

## 2. How the repo is organised

```
ROSE/
├── README.md                installation and all commands
├── experiments/             START HERE
│   ├── GUIDE.md             this guide
│   ├── run.py               trains one policy
│   ├── common.py            the building blocks used by run.py
│   ├── ppo.py               PPO, an alternative to TRPO
│   ├── noise_curve.py       test: random noise on the agent's actions
│   ├── attack_conv.py       test: a new adversary against a trained agent
│   ├── one_seed.sh          train + all tests, for one policy
│   ├── run_all.sh           one_seed.sh for 3 tasks, 5 methods and 10 seeds
│   ├── final_table.py       result tables
│   ├── learning_curves.py, robust_map.py    figures
│   ├── check*.py            quick tests that the code is correct
│   ├── env.sh, env/, requirements.txt       environment setup
│   └── runs/                your results (created when you run something)
├── results/                 our results: tables and raw scores of every seed
└── rllab/                   the reinforcement learning library we build on
    ├── algos/               TRPO: multi_trpo.py, multi_npo.py, multi_batch_polopt.py
    ├── envs/adversarial/    the robots, with an extra force input for the adversary
    ├── policies/            the neural network policies
    ├── baselines/           the value estimate used during training
    └── optimizers/          the optimizer behind TRPO
```

The other folders, `scripts/` and `vendor/`, came with rllab. The experiments do not use them.

## 3. How the pieces fit together

```
one_seed.sh
   │
   ├─ 1. run.py ──────────► trained policy (.npz), progress (.csv), settings and scores (.json)
   │        uses common.py ──► rllab (robots, networks, TRPO)
   │        uses ppo.py        only with --algo ppo
   │
   ├─ 2. noise_curve.py ──► score at 11 noise levels
   │
   └─ 3. attack_conv.py ──► score against a new, trained attacker
                                    │
     final_table.py ◄───────────────┘   collect all scores into tables
```

**One training iteration in `run.py`,** for `rose_s` and `rose`:

1. Let the agent play against each of the 10 adversaries.
2. Update the adversaries: the worst k for `rose_s`, all 10 for `rose`.
3. Play against all 10 again.
4. Pick the k adversaries that gave the lowest return, and update the agent on those episodes.

This repeats 100 times for InvertedPendulum and 500 times for the other tasks.

**What to look for in `common.py`:**

| Name | What it does |
|---|---|
| `make_env` | creates the robot simulation and sets the adversary's force limit |
| `rollout` | plays one episode; noise and adversary forces enter here |
| `sample` | plays episodes until there are enough steps |
| `Learner.update` | improves one policy with TRPO |
| `Learner.svpg_update` | improves all of ROSE's adversaries together |

## 4. Your first experiment

InvertedPendulum balances a pole on a cart. It is the fastest task to train, so it is the best place to start.

```bash
conda activate rose_p35
cd ROSE/experiments
source env.sh
mkdir -p runs/practice
python -u run.py --task InvertedPendulum --method baseline --seed 0 --out runs/practice
```

This takes about 6 minutes, and prints its progress every 25 iterations:

```
itr 25 steps 108299 train 913.4 clean 1000.0 worst - t 66s
```

Watch `clean`: it is the agent's average return in a short test without adversaries, and the maximum for this task is 1000.
`train` is the return during training, and `worst` is the return against the strongest adversary (`-` for the baseline).

Now train ROSE on the same task. This takes about 25 minutes, because the agent plays against 10 adversaries:

```bash
python -u run.py --task InvertedPendulum --method rose --seed 0 --out runs/practice
```

Each run ends with a line starting with `DONE`, which shows the final scores: `none` is without disturbance, and `noise0.5` is with
strong noise. Compare these lines for the two methods, but remember that **one seed is not enough to say which method is better**.
Results differ a lot between seeds, which is why the real tables use 10.

## 5. Reading the results

File names follow `TASK_METHOD_sSEED`, for example `Hopper_rose_s0`. Be careful with ROSE-S: `Hopper_rose_s_s0` is method
`rose_s`, seed 0.

| File | Contents |
|---|---|
| `.csv` | one row per iteration; plot `train_return` to see learning |
| `.json` | all settings (`config`) and quick test scores |
| `.npz` | the network weights: `theta` is the agent, `phi` the adversaries |
| `.log` | everything that was printed, including errors (written by `one_seed.sh`) |

For reported numbers, use `noise_curve.py` and `attack_conv.py`. They are more thorough than the quick scores in `.json`.

## 6. Where to make changes

| I want to... | Look at |
|---|---|
| change a setting, such as k or the adversary's force | the options at the top of `run.py`; no code change needed |
| switch between TRPO and PPO | `--algo` |
| add a new method | the training loop in `run.py` |
| change how ROSE keeps its adversaries different | `svpg_update` and `svpg_direction` in `common.py` |
| change where or how hard the adversary pushes | `rllab/envs/adversarial/mujoco/<robot>.py` |
| add a new disturbance test | copy `noise_curve.py` and change the call to `rollout` |

After changing code, run the checks:

```bash
python check.py Hopper
python check_physics.py
python check_ppo.py
```

Then do a short run with `--n_itr 2` before starting a long one.

## 7. Common mistakes

- **Forgetting `source env.sh`.** Do it in every new terminal, after `conda activate rose_p35`.
- **Reusing an output folder.** `run.py` overwrites a result with the same name, while `one_seed.sh` skips finished ones. Use a new `--out` folder when you change a setting.
- **Starting too many runs.** Each run uses one CPU core. More runs than cores only makes all of them slower.
- **Comparing methods on one or two seeds.** Use 10, and check the p-values from `final_table.py`.
- **Treating an attack score as the worst possible score.** We report the strongest attack we found, but a stronger one may exist.

## 8. Words used in the code

| Word | Meaning |
|---|---|
| return | total reward in one episode; higher is better |
| iteration (`itr`) | one round of playing and updating |
| seed | the number that fixes the randomness of a run |
| protagonist (`pro`) | the agent |
| adversary (`adv`) | the policy that pushes the robot |
| `m`, `k` | how many adversaries exist, and how many the agent trains against |
| `adv_fraction` | the adversary's force limit, as a fraction of the maximum |
| TRPO, PPO | two algorithms for improving a policy in small, safe steps |
| SVPG | a way to improve several policies while keeping them different |
