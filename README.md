# Variational Adversarial Training Towards Policies with Improved Robustness

### <p align="center">[AISTATS 2025]</p>

This repo trains RL agents together with adversaries that push the robot, following the [paper](https://par.nsf.gov/servlets/purl/10647408).

| `--method` | What it does |
|---|---|
| `baseline` | Trains the agent with no adversary. |
| `rarl` | Trains against one adversary ([RARL](https://arxiv.org/abs/1703.02702)). |
| `rap` | RAP, version similar to ROSE-S: keeps 10 adversaries, but updates and trains against k chosen at random each iteration, not the worst k. |
| `rap_original` | RAP, version in the [RAP paper](https://arxiv.org/abs/2008.01825): keeps 10 adversaries, picks a random one for every episode, and updates the agent and the adversaries from the same episodes. |
| `rose_s` | ROSE-S: keeps 10 adversaries, updates the worst k, and trains the agent on the worst k. |
| `rose` | ROSE: updates all 10 adversaries together with [SVPG](https://arxiv.org/abs/1704.02399), and trains the agent on the worst k. |

**Steps for a new user:** install (section 2), run the quick test (section 4), run one experiment (section 5),
produce the tables (section 6), then check that nothing is missing (section 7).

After installing, read the [beginner's guide](experiments/GUIDE.md), which explains the code and walks through a first experiment.

"Worst" means the adversaries that give the agent the lowest return.

Our results, with the raw scores of every seed, are in [results/](results/README.md).

## 1. Requirements

- Linux, 64-bit (tested on Ubuntu 24.04).
- No GPU is needed. The robot simulator, MuJoCo 1.31, runs only on the CPU, and playing the episodes takes a large part of the training time.
- [Conda](https://docs.conda.io/) (Anaconda or Miniconda). If you have just installed it, run `conda init bash` and open a new terminal.
- System packages:

```bash
sudo apt-get install build-essential git unzip wget libgl1 libglu1-mesa \
    libxcursor1 libxinerama1 libxi6 libxrandr2 libxxf86vm1
```

## 2. Installation

**Step 1. Get the code.**

```bash
git clone https://github.com/hlhsu/ROSE-check.git ROSE
cd ROSE/experiments
```

Run all later commands from this `experiments` folder.

**Step 2. Install MuJoCo 1.31.** Other MuJoCo versions do not work with this code. The licence key is free.

```bash
mkdir -p ~/.mujoco
wget -P ~/.mujoco https://www.roboti.us/download/mjpro131_linux.zip
unzip ~/.mujoco/mjpro131_linux.zip -d ~/.mujoco
wget -O ~/.mujoco/mjkey.txt https://www.roboti.us/file/mjkey.txt
```

You should now have `~/.mujoco/mjpro131/` and `~/.mujoco/mjkey.txt`.

**Step 3. Create the conda environment** `rose_p35` (Python 3.5.2). You only do this once. The file lists exact
packages, so conda does not need to solve for versions.

```bash
conda create -n rose_p35 --file env/conda-linux-64.txt
conda activate rose_p35
```

**Step 4. Install the Python packages.**

```bash
python -m pip install -r requirements.txt
```

pip warns that Python 3.5 is no longer supported. You can ignore this.

**Step 5. Check the installation.**

```bash
source env.sh
python check.py Hopper
python check_physics.py
```

`check.py` should print three lines starting with `CHECK`, and `check_physics.py` should end with `PHYS ok`.
The first run compiles code and can take several minutes. Later runs start faster.

## 3. Every time you open a new terminal

```bash
conda activate rose_p35
cd ROSE/experiments        # the folder where you cloned the code
source env.sh
```

`env.sh` sets the MuJoCo path and CPU settings, and checks that the right Python is active.

## 4. Quick test

This runs the whole pipeline with only 2 training iterations, to confirm that everything works:

```bash
N_ITR=2 ATTACK_ITR=2 ./one_seed.sh InvertedPendulum rose 0
```

It should end with `finished InvertedPendulum_rose_s0 (k=3, trpo)`. The scores mean nothing after 2 iterations.
**Delete the test results before a real run**, or the real run will skip these steps:

```bash
rm runs/main/InvertedPendulum_rose_s0.* runs/noise_curve/InvertedPendulum_rose_s0.* runs/attack_conv/InvertedPendulum_rose_s0_*
```

## 5. Run one experiment

```bash
./one_seed.sh TASK METHOD SEED [K]
./one_seed.sh Hopper rose 0        # ROSE on Hopper, seed 0, k = 3
./one_seed.sh Hopper rose 0 5      # the same with k = 5
```

`TASK` is `InvertedPendulum`, `Hopper`, `Walker2d` or `HalfCheetah`, and `METHOD` is one of the methods in the table at the top.

This trains one policy, then runs the noise test and the adversary attack. If it is interrupted, run the same
command again: finished steps are skipped, but an unfinished step starts over.

## 6. Run all experiments

```bash
mkdir -p runs
nohup ./run_all.sh 24 > runs/run_all.log 2>&1 &
```

The number is how many experiments run at once; do not use more than your number of CPU cores. The script covers
3 tasks, 5 methods (with `rap` as the version of RAP) and 10 seeds, with both k = 3 and k = 5 for ROSE and ROSE-S (210 runs). Expect a day or more.

Check progress, and look for failures:

```bash
grep -c finished runs/run_all.log
grep FAILED runs/run_all.log
```

Then print the tables:

```bash
python final_table.py                  # ROSE and ROSE-S with k = 3
python final_table.py runs/final_k5    # ROSE and ROSE-S with k = 5
```

The tables give the mean and standard deviation over seeds, and p-values from permutation tests. If a cell has fewer than
10 seeds, it shows how many. For learning curves of the k = 3 runs:

```bash
python learning_curves.py Hopper       # writes runs/figures/Hopper_learning.png
```

**The other version of RAP** is not part of `run_all.sh`. To run one seed:

```bash
./one_seed.sh Hopper rap_original 0
```

`final_table.py` shows it as `RAP (original)` once there are results.

## 7. Verify your results

**One seed.** Train the baseline and ROSE on the fastest task, then print the table:

```bash
./one_seed.sh InvertedPendulum baseline 0
./one_seed.sh InvertedPendulum rose 0
python final_table.py
```

Each command should end with a line starting with `finished`. In the table, `(n=1)` marks cells with one seed, and `-` marks
missing runs. On InvertedPendulum the score cannot exceed 1000, and most agents reach about 1000 with no disturbance. Scores
under noise or attack can be far lower and differ a lot between seeds, so one seed cannot tell you which method is better.

**All seeds.** Once section 6 has finished:

1. `grep -c finished runs/run_all.log` should print 210, and `grep FAILED runs/run_all.log` should print nothing.
2. No table cell should show `n=`, which would mean that seeds are missing.

## 8. How policies are tested

The trained agent is frozen and always takes its mean action.

- **No disturbance:** 50 episodes.
- **Noise:** Gaussian noise is added to the agent's action, at 11 levels from 0 to 1.0, with 50 episodes each. Actions
  range from -1 to 1. The tables show level 0.5.
- **Adversary:** a new attacker is trained against each frozen agent for up to 500 iterations. Constant pushes are also
  tried, and the lowest mean return is reported. This is the strongest attack found, not a guaranteed worst case.

The adversary has the same force limit as in training, in each direction: 2.5 N for InvertedPendulum, and 1.25 N for Hopper,
Walker2d and HalfCheetah. To test a trained agent with another limit, give it as a fraction of the maximum (`1.0` is 5 N on Hopper):

```bash
python attack_conv.py runs/attack_conv 1.0 runs/main/Hopper_rose_s0.npz 0
```

## 9. Training options

To train only, call `run.py` directly:

```bash
mkdir -p runs/test
python -u run.py --task InvertedPendulum --method rose_s --seed 0 --out runs/test
```

| Option | Default | Meaning |
|---|---|---|
| `--batch` | 4000 | steps per iteration (split over the k adversaries) |
| `--m`, `--k` | 10, 3 | number of adversaries, and how many the agent trains against (`rap_original` does not use k) |
| `--adv_fraction` | 0.25 | adversary force limit, as a fraction of the maximum (10 N InvertedPendulum, 5 N for the others) |
| `--svpg_alpha`, `--svpg_lr` | 10, 0.003 | SVPG temperature and step size (ROSE only) |

**TRPO or PPO.** Every method can use either algorithm. TRPO is the default and is the one used for the main results.

```bash
python -u run.py --algo ppo --task Hopper --method rose_s --seed 0 --out runs/test # training only
ALGO=ppo ./one_seed.sh Hopper rose_s 0                                             # training and tests
python check_ppo.py                                                                # checks the PPO code
python final_table.py --all runs/ppo_k3                                            # table of the PPO runs
```

`--algo` sets the update for the agent and for the RARL, RAP and ROSE-S adversaries. ROSE's adversaries always use SVPG.
The test attacker always uses TRPO, so both algorithms face the same kind of attack.
TRPO comes from rllab (`rllab/algos/multi_trpo.py`). PPO is the clipped version, written for this repo in `ppo.py`.

| PPO option | Default | Meaning |
|---|---|---|
| `--clip` | 0.2 | clipping range |
| `--ppo_lr` | 0.0003 | Adam step size |
| `--ppo_epochs` | 10 | passes over each batch |
| `--ppo_minibatch` | 256 | minibatch size |

With `one_seed.sh`, pass these through `PPO_ARGS`, for example `ALGO=ppo PPO_ARGS="--clip 0.1" ./one_seed.sh Hopper rose_s 0`.

## 10. Output files

| Location | Contents |
|---|---|
| `runs/main/` | k = 3 training: `.csv` (progress per iteration), `.npz` (trained policy), `.json` (settings and quick scores), `.log` |
| `runs/noise_curve/` | noise test scores for the k = 3 runs |
| `runs/attack_conv/` | adversary attack scores for the k = 3 runs |
| `runs/final_k5/` | the same for k = 5, with tests in `noise/` and `conv/` |
| `runs/ppo_k3/` | the same for PPO with k = 3 |
| `runs/figures/` | the figures made by the scripts |

Use `noise_curve.py` and `attack_conv.py` for reported scores, not the quick scores in the training `.json` files.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `libmujoco131.so` or `libglfw.so.3` not found | Run `source env.sh`, and check that `~/.mujoco/mjpro131/bin` exists. |
| Error about the MuJoCo licence or key | Check that `~/.mujoco/mjkey.txt` exists. |
| "The Python 3.5 environment is not active" | Run `conda activate rose_p35`, then `source env.sh`. |
| `Could not find conda environment: rose_p35` | Create it first (section 2, step 3). |
| "Your shell has not been properly configured to use 'conda activate'" | Run `conda init bash`, then open a new terminal. |
| First run seems stuck, or "Waiting for existing lock" | Theano is compiling. Let one run finish before starting many. |
| `FileNotFoundError` or `AssertionError` from Theano, with `.theano` in the path | Several runs compiled code at the same time. Run the same command again. `run_all.sh` avoids this by giving each worker its own folder. If you start runs by hand in several terminals, set a different name in each one, for example `WORKER=a ./one_seed.sh Hopper rose 0`. |
| `No module named 'tensorflow'`, or a Theano warning about `-march` | Ignore it. TensorFlow is not needed. |
| pip is slow and retries an unreachable server | Ignore your own pip settings: `PIP_CONFIG_FILE=/dev/null python -m pip install -r requirements.txt` |
| Compile errors after moving to another CPU | Delete the `.theano` folder and run again. |

## Acknowledgements

This code builds on [rllab](https://github.com/openai/rllab) (MIT licence, see [LICENSE-rllab](LICENSE-rllab)),
[RARL](https://github.com/lerrel/rllab-adv/tree/master) and [SVPG](https://github.com/montrealrobotics/active-domainrand).
