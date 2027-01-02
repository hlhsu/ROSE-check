"""Plot the return under changed torso mass and friction, on the 7 x 7 grid saved by run.py.

The figure is saved as runs/figures/mass_friction.png, and the average over the grid is printed.
Baseline, RARL and RAP (random k) come from K3_FOLDER, which is runs/main (k = 3) by default.

usage: robust_map.py [K3_FOLDER K5_FOLDER]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 2:
    k3_folder, k5_folder = sys.argv[1:3]
else:
    k3_folder, k5_folder = 'runs/main', 'runs/final_k5'

TASKS = ['Hopper', 'Walker2d']
SEEDS = range(10)
# label in the figure, method name, folder with the results
COLUMNS = [
    ('Baseline', 'baseline', k3_folder),
    ('RARL', 'rarl', k3_folder),
    ('RAP (random k)', 'rap', k3_folder),
    ('ROSE-S k=3', 'rose_s', k3_folder),
    ('ROSE-S k=5', 'rose_s', k5_folder),
    ('ROSE k=3', 'rose', k3_folder),
    ('ROSE k=5', 'rose', k5_folder),
]
# mass and friction were scaled by 0.7, 0.8, ..., 1.3; label the first, middle and last
TICKS = [0, 3, 6]
TICK_LABELS = ['0.7', '1.0', '1.3']


def load_grids(task, method, folder):
    """One 7 x 7 grid per finished seed (rows: friction, columns: mass)."""
    grids = []
    for seed in SEEDS:
        file_name = '%s/%s_%s_s%d.json' % (folder, task, method, seed)
        if os.path.exists(file_name):
            with open(file_name) as f:
                grids.append(json.load(f)['grid_friction_by_mass'])
    return grids


fig, axes = plt.subplots(len(TASKS), len(COLUMNS), figsize=(17, 5.6), sharex=True, sharey=True)
for row, task in enumerate(TASKS):
    mean_grids = []
    seed_counts = []
    for label, method, folder in COLUMNS:
        grids = load_grids(task, method, folder)
        mean_grid = np.mean(grids, 0) if grids else np.full((7, 7), np.nan)
        mean_grids.append(mean_grid)
        seed_counts.append(len(grids))
        print('%-9s %-11s seeds %2d  grid average %.0f' % (task, label, len(grids), mean_grid.mean()))

    highest = np.nanmax(mean_grids)     # same color scale for the whole row
    for column, (label, _, _) in enumerate(COLUMNS):
        axis = axes[row, column]
        image = axis.imshow(mean_grids[column], origin='lower', cmap='Blues', vmin=0, vmax=highest)

        title = label
        if seed_counts[column] < len(SEEDS):
            title += ' (%d seeds)' % seed_counts[column]
        axis.set_title('%s\naverage %.0f' % (title, mean_grids[column].mean()), fontsize=10)

        axis.set_xticks(TICKS)
        axis.set_xticklabels(TICK_LABELS)
        axis.set_yticks(TICKS)
        axis.set_yticklabels(TICK_LABELS)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if row == len(TASKS) - 1:
            axis.set_xlabel('torso mass')

    axes[row, 0].set_ylabel('%s\nfriction' % task)
    colorbar = fig.colorbar(image, ax=list(axes[row]), fraction=0.012, pad=0.01)
    colorbar.set_label('mean return')

os.makedirs('runs/figures', exist_ok=True)
fig.savefig('runs/figures/mass_friction.png', dpi=130, bbox_inches='tight')
