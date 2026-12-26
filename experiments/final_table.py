"""Print the raw returns and p-values for every task, using whichever of seeds 0-9 are finished.

Columns: no disturbance, action noise 0.5, and an adversary with the same force limit as in training.
The p-values come from two-sided permutation tests on the seed averages. A cell with fewer than
10 seeds shows how many it has, and should not be compared with the other methods.

usage: final_table.py                      ROSE and ROSE-S with k = 3
       final_table.py runs/final_k5        ROSE and ROSE-S with k = 5
       final_table.py --all runs/ppo_k3    every method from one folder
"""
import argparse
import json
import os
import random

import numpy as np

SEEDS = range(10)
METHODS = [('baseline', 'Baseline'), ('rarl', 'RARL'), ('rap', 'RAP'), ('rap_original', 'RAP (original)'),
           ('rose_s', 'ROSE-S'), ('rose', 'ROSE')]
LABELS = dict(METHODS)
OPTIONAL_METHODS = ['rap_original']     # shown only if there are results
OPTIONAL_TASKS = ['HalfCheetah']

# task, adversary force limit
TASKS = [
    ('InvertedPendulum', '2.5 N'),
    ('Hopper', '1.25 N'),
    ('Walker2d', '1.25 N'),
    ('HalfCheetah', '1.25 N'),
]

# each method is compared with the ones in its list
COMPARISONS = [
    ('rose', ['rose_s', 'baseline', 'rarl', 'rap', 'rap_original']),
    ('rose_s', ['baseline', 'rarl', 'rap', 'rap_original']),
]

parser = argparse.ArgumentParser()
parser.add_argument('rose_folder', nargs='?', help='folder with other ROSE and ROSE-S results')
parser.add_argument('--all', metavar='FOLDER', help='folder to use for every method')
args = parser.parse_args()


def result_folders(method):
    if args.all:
        return args.all + '/noise', args.all + '/conv'
    if args.rose_folder and method in ('rose_s', 'rose'):
        return args.rose_folder + '/noise', args.rose_folder + '/conv'
    return 'runs/noise_curve', 'runs/attack_conv'


def load_scores(task, method):
    """Three lists, one per test, with one score per finished seed."""
    noise_folder, attack_folder = result_folders(method)
    clean, noisy, attacked = [], [], []
    for seed in SEEDS:
        name = '%s_%s_s%d' % (task, method, seed)
        noise_file = '%s/%s.json' % (noise_folder, name)
        if os.path.exists(noise_file):
            with open(noise_file) as f:
                noise = json.load(f)['noise']
            clean.append(np.mean(noise['0.0']))
            noisy.append(np.mean(noise['0.5']))
        attack_file = '%s/%s_f0.25_r0.json' % (attack_folder, name)
        if os.path.exists(attack_file):
            with open(attack_file) as f:
                attacked.append(json.load(f)['worst'])
    return [clean, noisy, attacked]


def format_cell(scores):
    if not scores:
        return '-'
    std = np.std(scores, ddof=1) if len(scores) > 1 else 0
    cell = '%.0f ± %.0f' % (np.mean(scores), std)
    if len(scores) < len(SEEDS):
        cell += ' (n=%d)' % len(scores)
    return cell


def permutation_test(first, second, shuffles=20000):
    """How often a random split of the seeds gives a difference at least as large as the real one."""
    rng = random.Random(0)
    pooled = list(first) + list(second)
    n_first = len(first)
    n_second = len(second)
    real_difference = abs(np.mean(first) - np.mean(second))
    count = 0
    for _ in range(shuffles):
        rng.shuffle(pooled)
        difference = abs(sum(pooled[:n_first]) / n_first - sum(pooled[n_first:]) / n_second)
        if difference >= real_difference - 1e-9:
            count += 1
    return count / float(shuffles)


def p_value(first, second):
    if len(first) < len(SEEDS) or len(second) < len(SEEDS):
        return '-'
    return '%.3f' % permutation_test(first, second)


for task, force in TASKS:
    scores = {method: load_scores(task, method) for method, _ in METHODS}
    if task in OPTIONAL_TASKS and not any(any(tests) for tests in scores.values()):
        continue

    print('\n### %s\n' % task)
    print('| Method | No disturbance | Noise 0.5 | Adversary %s |' % force)
    print('|---|---|---|---|')
    for method, label in METHODS:
        if method in OPTIONAL_METHODS and not any(scores[method]):
            continue
        print('| %s | %s |' % (label, ' | '.join(format_cell(test) for test in scores[method])))

    for method, others in COMPARISONS:
        for other in others:
            p_values = [p_value(a, b) for a, b in zip(scores[method], scores[other])]
            if any(p != '-' for p in p_values):
                print('\np %s vs %s: %s' % (LABELS[method], LABELS[other], ' / '.join(p_values)))
