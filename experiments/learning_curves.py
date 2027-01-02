"""Plot the learning curves of all finished runs in runs/main.

Draws one small plot per method, with one thin line per seed and a bold line for the mean.
Top row: return during training. Bottom row: return in a test without adversary, every 25 iterations.
The figure is saved in runs/figures/.

usage: learning_curves.py TASK        (for example: learning_curves.py Hopper)
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))

METHODS = [('baseline', 'Baseline'), ('rarl', 'RARL'), ('rap', 'RAP (random k)'), ('rose_s', 'ROSE-S'), ('rose', 'ROSE')]
TEXT_COLOR = '#191919'
LABEL_COLOR = '#666666'
GRID_COLOR = '#e7e7e7'
LINE_COLOR = '#257de0'


def load_runs(task, method):
    """For every finished run: a training curve and a clean-test curve, each as (iterations, returns)."""
    runs = []
    for csv_file in sorted(glob.glob('runs/main/%s_%s_s[0-9].csv' % (task, method))):
        # the .json file is written at the end of training
        if not os.path.exists(csv_file[:-4] + '.json'):
            continue
        with open(csv_file) as f:
            rows = list(csv.DictReader(f))
        train_returns = np.array([float(row['train_return']) for row in rows])
        tested_rows = [row for row in rows if row['clean_return']]
        test_iterations = np.array([int(row['itr']) for row in tested_rows])
        test_returns = np.array([float(row['clean_return']) for row in tested_rows])
        runs.append(((np.arange(len(rows)), train_returns), (test_iterations, test_returns)))
    return runs


def draw_curves(axis, curves):
    for iterations, returns in curves:
        axis.plot(iterations, returns, color=LINE_COLOR, lw=0.8, alpha=0.35)
    if curves:
        mean_returns = np.mean([returns for _, returns in curves], 0)
        axis.plot(curves[0][0], mean_returns, color=LINE_COLOR, lw=2.2)

    for side in ('top', 'right', 'left'):
        axis.spines[side].set_visible(False)
    axis.spines['bottom'].set_color(GRID_COLOR)
    axis.grid(axis='y', color=GRID_COLOR, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=LABEL_COLOR)


if len(sys.argv) != 2:
    sys.exit('usage: learning_curves.py TASK')
task = sys.argv[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, axes = plt.subplots(2, len(METHODS), figsize=(13, 5.6), sharex=True, sharey=True, facecolor='white')

for column, (method, label) in enumerate(METHODS):
    runs = load_runs(task, method)
    train_curves = [train for train, _ in runs]
    test_curves = [test for _, test in runs]
    draw_curves(axes[0, column], train_curves)
    draw_curves(axes[1, column], test_curves)
    axes[0, column].set_title('%s (%d seeds)' % (label, len(runs)), color=TEXT_COLOR, fontsize=11, loc='left')
    axes[1, column].set_xlabel('Training iteration', color=LABEL_COLOR)

    if runs:
        test_iterations = test_curves[0][0]
        test_means = np.mean([returns for _, returns in test_curves], 0).round().astype(int)
        train_means = np.mean([returns for _, returns in train_curves], 0)
        print(method, 'n', len(runs), 'clean@', list(zip(test_iterations, test_means)),
              'train last10 %.0f' % train_means[-10:].mean())

axes[0, 0].set_ylabel("Return while training\n(with that method's adversaries)", color=LABEL_COLOR)
axes[1, 0].set_ylabel('Return in clean test\n(no adversary, every 25 iterations)', color=LABEL_COLOR)
axes[0, 0].set_ylim(bottom=0)
fig.suptitle('%s learning curves: bold line = mean, thin lines = individual seeds' % task,
             x=0.01, ha='left', color=TEXT_COLOR, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs('runs/figures', exist_ok=True)
fig.savefig('runs/figures/%s_learning.png' % task, dpi=150)
