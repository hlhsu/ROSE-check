"""Print the result tables from the raw files, and write scores.csv (one row per trained agent).

usage: python make_tables.py
"""
import csv
import json
import os
import random

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SEEDS = range(10)
MAIN = [('Baseline', 'baseline', 3), ('RARL', 'rarl', 3), ('RAP', 'rap', 3)]
RAP_ORIGINAL = [('RAP (original)', 'rap_original', 3)]
ROSE_K3 = [('ROSE-S, k = 3', 'rose_s', 3), ('ROSE, k = 3', 'rose', 3)]
ROSE = [('ROSE-S, k = 3', 'rose_s', 3), ('ROSE-S, k = 5', 'rose_s', 5),
        ('ROSE, k = 3', 'rose', 3), ('ROSE, k = 5', 'rose', 5)]

# title, group of raw files, task, iterations, rows
TABLES = [
    ('InvertedPendulum, TRPO, 100 iterations', 'trpo', 'InvertedPendulum', 100, MAIN + ROSE),
    ('Hopper, TRPO, 500 iterations', 'trpo', 'Hopper', 500, MAIN + ROSE),
    ('Walker2d, TRPO, 500 iterations', 'trpo', 'Walker2d', 500, MAIN + ROSE),
    ('HalfCheetah, TRPO, 500 iterations', 'trpo', 'HalfCheetah', 500, MAIN + ROSE),
    ('Walker2d, TRPO, 1000 iterations', 'trpo_1000_iterations', 'Walker2d', 1000, MAIN + RAP_ORIGINAL + ROSE),
    ('HalfCheetah, TRPO, 1000 iterations', 'trpo_1000_iterations', 'HalfCheetah', 1000, MAIN + ROSE),
    ('Hopper, PPO, 500 iterations', 'ppo', 'Hopper', 500, MAIN + ROSE_K3),
    ('Walker2d, PPO, 500 iterations', 'ppo', 'Walker2d', 500, MAIN + ROSE_K3),
]
RAP_ORIGINAL_TASKS = [('InvertedPendulum', 100), ('Hopper', 500), ('Walker2d', 500)]
GRID_TASKS = ['Hopper', 'Walker2d']


def read_json(*parts):
    with open(os.path.join('raw', *parts)) as f:
        return json.load(f)


def load_scores(group, task, method, k):
    """One row per seed: no disturbance, noise 0.5, adversary."""
    folder = '%s_k%d' % (group, k)
    scores = []
    for seed in SEEDS:
        name = '%s_%s_s%d.json' % (task, method, seed)
        noise = read_json(folder, 'noise', name)['noise']
        attack = read_json(folder, 'attack', name)['worst']
        scores.append([np.mean(noise['0.0']), np.mean(noise['0.5']), attack])
    return np.array(scores)


def load_grid(task, method, k):
    """One number per seed: the average return over the 7 x 7 mass and friction grid."""
    names = ['%s_%s_s%d.json' % (task, method, seed) for seed in SEEDS]
    return np.array([np.mean(read_json('trpo_k%d' % k, 'training', name)['grid_friction_by_mass']) for name in names])


def make_shuffles(count=20000):
    """Random orders of the 20 agents in a comparison (10 seeds of each method)."""
    rng = random.Random(0)
    order = list(range(2 * len(SEEDS)))
    shuffles = []
    for _ in range(count):
        rng.shuffle(order)
        shuffles.append(list(order))
    return np.array(shuffles)


SHUFFLES = make_shuffles()


def permutation_test(first, second):
    """How often a random split of the seeds gives a difference at least as large as the real one."""
    n = len(first)
    shuffled = np.concatenate([first, second])[SHUFFLES]
    differences = abs(shuffled[:, :n].mean(axis=1) - shuffled[:, n:].mean(axis=1))
    real_difference = abs(np.mean(first) - np.mean(second))
    return np.mean(differences >= real_difference - 1e-9)


def print_table(header, labels, columns):
    """columns holds one list per column, with the scores of every method. Bold: highest mean."""
    print('| ' + ' | '.join(header) + ' |')
    print('|---' * len(header) + '|')
    for row, label in enumerate(labels):
        cells = []
        for column in columns:
            means = ['%.0f' % np.mean(scores) for scores in column]
            cell = '%s ± %.0f' % (means[row], np.std(column[row], ddof=1))
            highest = max(float(mean) for mean in means)
            cells.append('**%s**' % cell if float(means[row]) == highest else cell)
        print('| %s | %s |' % (label, ' | '.join(cells)))
    print()


def print_p_values(rows, scores):
    ours = [i for i, row in enumerate(rows) if row[1] in ('rose', 'rose_s')]
    others = [i for i, row in enumerate(rows) if row[1] not in ('rose', 'rose_s')]
    print('p-values (no disturbance / noise / adversary):\n')
    print('| | ' + ' | '.join('vs ' + rows[i][0] for i in others) + ' |')
    print('|---' * (len(others) + 1) + '|')
    for i in ours:
        cells = []
        for j in others:
            cells.append(' / '.join('%.3f' % permutation_test(scores[i][:, test], scores[j][:, test]) for test in range(3)))
        print('| %s | %s |' % (rows[i][0], ' | '.join(cells)))
    print()


def force(task):
    return 'Adversary ' + ('2.5 N' if task == 'InvertedPendulum' else '1.25 N')


csv_rows = []


def add_to_csv(group, task, iterations, method, k, scores):
    # k has no meaning for the methods that do not choose k adversaries
    shown_k = k if method in ('rap', 'rose_s', 'rose') else ''
    for seed, row in zip(SEEDS, scores):
        csv_rows.append([group.split('_')[0], task, method, shown_k, iterations, seed] + ['%.1f' % x for x in row])


for title, group, task, iterations, rows in TABLES:
    scores = [load_scores(group, task, method, k) for _, method, k in rows]
    print('### %s\n' % title)
    print_table(['Method', 'No disturbance', 'Noise 0.5', force(task)], [row[0] for row in rows],
                [[s[:, test] for s in scores] for test in range(3)])
    print_p_values(rows, scores)
    for (_, method, k), s in zip(rows, scores):
        add_to_csv(group, task, iterations, method, k, s)

print('### RAP (original), TRPO\n')
print('| Task | No disturbance | Noise 0.5 | Adversary |\n|---|---|---|---|')
for task, iterations in RAP_ORIGINAL_TASKS:
    scores = load_scores('trpo', task, 'rap_original', 3)
    print('| %s, %d iterations | %s |' % (task, iterations, ' | '.join(
        '%.0f ± %.0f' % (scores[:, test].mean(), scores[:, test].std(ddof=1)) for test in range(3))))
    add_to_csv('trpo', task, iterations, 'rap_original', 3, scores)

print('\n### Changed mass and friction, TRPO, 500 iterations\n')
rows = MAIN + RAP_ORIGINAL + ROSE
print_table(['Method'] + GRID_TASKS, [row[0] for row in rows],
            [[load_grid(task, method, k) for _, method, k in rows] for task in GRID_TASKS])

with open('scores.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['algorithm', 'task', 'method', 'k', 'iterations', 'seed', 'no_disturbance', 'noise_0.5', 'adversary'])
    writer.writerows(csv_rows)
