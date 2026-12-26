"""Test trained agents with Gaussian noise added to their actions.

The agent takes its mean action and there is no adversary. For a given seed and noise level,
every method starts from the same random numbers.

usage: noise_curve.py --out runs/noise_curve runs/main/Hopper_*.npz
       noise_curve.py --out runs/noise_curve --table        (print a summary of saved results)
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

NOISE_LEVELS = ['%.1f' % (i / 10.0) for i in range(11)]     # 0.0, 0.1, ..., 1.0
METHODS = ['baseline', 'rarl', 'rap', 'rap_original', 'rose_s', 'rose']
NOISE_SEED = 20000      # keeps the test noise separate from training (seeds 0-9)

parser = argparse.ArgumentParser()
parser.add_argument('files', nargs='*', help='trained agents (.npz)')
parser.add_argument('--out', required=True, help='folder for the results')
parser.add_argument('--eps', type=int, default=50, help='episodes per noise level')
parser.add_argument('--hidden', type=int, nargs='+', default=[100, 100, 100])
parser.add_argument('--table', action='store_true', help='only print the saved results')
args = parser.parse_args()


def print_table():
    # collect the scores
    scores = collections.defaultdict(list)
    for file_name in sorted(os.listdir(args.out)):
        if not file_name.endswith('.json'):
            continue
        # Hopper_rose_s_s0.json -> Hopper, rose_s
        task, method = file_name[:-5].rsplit('_s', 1)[0].split('_', 1)
        with open(os.path.join(args.out, file_name)) as f:
            noise = json.load(f)['noise']
        scores[task, method].append([np.mean(noise[level]) for level in NOISE_LEVELS])

    # print the table
    for task in sorted(set(task for task, _ in scores)):
        print('\n### %s: mean return +- std over seeds\n' % task)
        print('| Method | Seeds | %s |' % ' | '.join(NOISE_LEVELS))
        print('|' + '---|' * (len(NOISE_LEVELS) + 2))
        for method in METHODS:
            if (task, method) not in scores:
                continue
            values = np.array(scores[task, method])     # one row per seed
            means = values.mean(0)
            if len(values) > 1:
                stds = values.std(0, ddof=1)
            else:
                stds = [float('nan')] * len(NOISE_LEVELS)
            cells = ['%.0f +- %.0f' % pair for pair in zip(means, stds)]
            print('| %s | %d | %s |' % (method, len(values), ' | '.join(cells)))


if args.table:
    print_table()
    sys.exit()

from common import *      # slow to load, and not needed for the table

os.makedirs(args.out, exist_ok=True)
for agent_file in args.files:
    start_time = time.time()
    name = os.path.basename(agent_file)[:-4]
    result_file = os.path.join(args.out, name + '.json')
    if os.path.exists(result_file):
        continue

    task = name.split('_')[0]               # e.g., Hopper
    seed = int(name.rsplit('_s', 1)[1])     # e.g., 0
    env = make_env(task, 0.25, 0)

    # load the trained agent
    weights = np.load(agent_file)['theta'].astype(float)
    agent = NumpyPolicy(weights, env.observation_space.flat_dim, env.pro_action_space.flat_dim, args.hidden)

    returns = {}
    for i, level in enumerate(NOISE_LEVELS):
        test_seed = NOISE_SEED + 100 * seed + i     # random seed for this test
        np.random.seed(test_seed)
        env.wrapped_env.env.seed(test_seed)
        returns[level] = []
        for _ in range(args.eps):
            episode = rollout(env, agent, None, deterministic=True, noise_std=float(level))
            returns[level].append(float(episode['rew'].sum()))

    # write to a temporary file first, so an interrupted run never leaves a broken result
    with open(result_file + '.tmp', 'w') as f:
        json.dump(dict(source=os.path.abspath(agent_file), eps=args.eps, noise=returns), f)
    os.rename(result_file + '.tmp', result_file)

    summary = ' '.join('%s:%.0f' % (level, np.mean(returns[level])) for level in NOISE_LEVELS)
    print('NOISE', name, summary, '%.0fs' % (time.time() - start_time), flush=True)
