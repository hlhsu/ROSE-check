"""Train one (task, method, seed), then run quick tests without adversary: no disturbance, noise, and mass and friction.

methods: baseline (no adversary), rarl, rap, rap_original (as in the RAP paper, arXiv 2008.01825),
rose_s, rose (adversaries updated with SVPG, arXiv 1704.02399)
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from common import *

parser = argparse.ArgumentParser()
parser.add_argument('--task', choices=sorted(ENVS), required=True)
parser.add_argument('--method', choices=['baseline', 'rarl', 'rap', 'rap_original', 'rose_s', 'rose'], required=True)
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--out', required=True)     # e.g., runs/test or runs/main
parser.add_argument('--n_itr', type=int, default=0, help='0: default (100 for InvertedPendulum, 500 for others)')
parser.add_argument('--batch', type=int, default=4000)
parser.add_argument('--hidden', type=int, nargs='+', default=[100, 100, 100])
parser.add_argument('--m', type=int, default=10)
parser.add_argument('--k', type=int, default=3)
parser.add_argument('--adv_fraction', type=float, default=0.25)
parser.add_argument('--agent_kl', type=float, default=KL, help='trpo: step size (KL limit) of the agent')
parser.add_argument('--adv_kl', type=float, default=KL, help='trpo: step size (KL limit) of the adversaries')
parser.add_argument('--svpg_alpha', type=float, default=10.0, help='rose: SVPG temperature')
parser.add_argument('--svpg_lr', type=float, default=3e-3, help='rose: Adam step size')
parser.add_argument('--algo', choices=['trpo', 'ppo'], default='trpo',
                    help='policy update for the agent and the RARL/RAP/ROSE-S adversaries')
parser.add_argument('--clip', type=float, default=0.2, help='ppo: clipping range')
parser.add_argument('--ppo_lr', type=float, default=3e-4, help='ppo: Adam step size')
parser.add_argument('--ppo_epochs', type=int, default=10, help='ppo: passes over each batch')
parser.add_argument('--ppo_minibatch', type=int, default=256)
parser.add_argument('--eval_eps', type=int, default=10)
parser.add_argument('--grid_eps', type=int, default=3)
args = parser.parse_args()
n_itr = args.n_itr or (100 if args.task == 'InvertedPendulum' else 500)
name = '%s_%s_s%d' % (args.task, args.method, args.seed)
final = os.path.join(args.out, name + '.json')
seed_all(args.seed)
start_time = time.time()
print('CONFIG', json.dumps(vars(args), sort_keys=True), 'n_itr', n_itr, flush=True)

env = make_env(args.task, args.adv_fraction, args.seed)

# make builds a learner: True or False decides if the learner is for the agent or for the adversaries
if args.algo == 'ppo':
    from ppo import PPOLearner
    make = lambda is_pro: PPOLearner(env, is_pro, args.hidden, args.clip, args.ppo_lr,
                                     args.ppo_epochs, args.ppo_minibatch)
else:
    make = lambda is_pro: Learner(env, is_pro, args.hidden, args.agent_kl if is_pro else args.adv_kl)
agent_learner, adv_learner = make(True), make(False)

# theta is the agent's network weights, with random initialization; tb is its value estimate
theta, tb = agent_learner.init_params(), None
m = {'baseline': 0, 'rarl': 1}.get(args.method, args.m)
# phi is a list of m sets of adversary weights, each with a different random start; pb has their value estimates
phi, pb = [adv_learner.init_params() for _ in range(m)], [None] * m
part = args.batch // args.k
updates = np.zeros(max(m, 1), int)
steps = 0
info = None
adam = {}


def count_steps(paths):
    return sum(len(p['rew']) for p in paths)


f = open(os.path.join(args.out, name + '.csv'), 'w')
log = csv.writer(f)
log.writerow(['itr', 'env_steps', 'train_return', 'clean_return', 'worst_adv_return', 'mean_adv_return',
              'adv_idx', 'elapsed_s'])
for it in range(n_itr):
    pro = agent_learner.np_policy(theta)    # turn the agent's current weights into a policy that can act
    idx, rets = [], []
    if args.method == 'baseline':
        train = sample(env, pro, None, args.batch)
        steps += count_steps(train)
    elif args.method == 'rap_original':
        # pick a random adversary for every episode
        train = []
        episodes_by_adv = {}
        while count_steps(train) < args.batch:
            i = np.random.randint(m)
            episode = rollout(env, pro, adv_learner.np_policy(phi[i]))
            train.append(episode)
            episodes_by_adv.setdefault(i, []).append(episode)
        steps += count_steps(train)
        idx = sorted(episodes_by_adv)
        rets = [mean_return(episodes_by_adv[i]) for i in idx]
        # every adversary that played learns from its own episodes; the agent learns from all of them below
        for i in idx:
            phi[i], pb[i] = adv_learner.update(phi[i], pb[i], episodes_by_adv[i])
            updates[i] += 1
    elif args.method in ('rarl', 'rap'):
        idx = [0] if args.method == 'rarl' else list(np.random.randint(m, size=args.k))
        n = args.batch if args.method == 'rarl' else part
        # improve the adversaries
        for i in idx:
            ps = sample(env, pro, adv_learner.np_policy(phi[i]), n)
            steps += count_steps(ps)
            phi[i], pb[i] = adv_learner.update(phi[i], pb[i], ps)
            updates[i] += 1
        # collect data for the agent
        train = []
        for i in idx:
            ps = sample(env, pro, adv_learner.np_policy(phi[i]), n)
            steps += count_steps(ps)
            rets.append(mean_return(ps))
            train += ps
    else:
        # estimate every adversary, update (worst-k for ROSE-S, all jointly for ROSE)
        batches = [sample(env, pro, adv_learner.np_policy(x), part) for x in phi]
        steps += sum(count_steps(b) for b in batches)
        if args.method == 'rose_s':
            for i in np.argsort([mean_return(b) for b in batches])[:args.k]:
                phi[i], pb[i] = adv_learner.update(phi[i], pb[i], batches[i])
                updates[i] += 1
        else:
            phi, pb, info = adv_learner.svpg_update(phi, pb, batches, adam, args.svpg_alpha, args.svpg_lr)
            updates += 1
        # re-estimate, train the agent on the worst k (CVaR)
        batches = [sample(env, pro, adv_learner.np_policy(x), part) for x in phi]
        steps += sum(count_steps(b) for b in batches)
        rets = [mean_return(b) for b in batches]
        idx = list(np.argsort(rets)[:args.k])
        train = [p for i in idx for p in batches[i]]
    theta, tb = agent_learner.update(theta, tb, train)
    clean = ''
    if it % 25 == 0 or it == n_itr - 1:
        q = agent_learner.np_policy(theta)
        clean = np.mean([rollout(env, q, None, deterministic=True)['rew'].sum() for _ in range(3)])
        worst = min(rets) if rets else '-'
        print('itr %d steps %d train %.1f clean %.1f worst %s t %.0fs' % (
            it, steps, mean_return(train), clean, worst, time.time() - start_time), info or '', flush=True)
    log.writerow([it, steps, mean_return(train), clean, min(rets) if rets else '', np.mean(rets) if rets else '',
                  ' '.join(map(str, idx)), round(time.time() - start_time, 1)])
    f.flush()
f.close()
train_s = time.time() - start_time
np.savez_compressed(os.path.join(args.out, name + '.npz'), theta=theta.astype('f4'), phi=np.array(phi, 'f4'))

# ---- evaluation: deterministic agent ----
q = agent_learner.np_policy(theta)


# play n episodes and return the list of scores
def play(n, noise_std=0.0):
    returns = []
    for _ in range(n):
        episode = rollout(env, q, None, deterministic=True, noise_std=noise_std)
        returns.append(float(episode['rew'].sum()))
    return returns


out = dict(config=vars(args), n_itr=n_itr, env_steps=int(steps), train_s=train_s, adv_updates=updates.tolist())
out['none'] = play(args.eval_eps)
for s in (0.1, 0.3, 0.5):
    out['noise%.1f' % s] = play(args.eval_eps, noise_std=s)

# the full noise test and the adversary attack are separate steps: noise_curve.py and attack_conv.py

if args.task in ('Hopper', 'HalfCheetah', 'Walker2d'):
    # Scale torso mass and sliding friction. Friction is scaled on ALL geoms:
    # MuJoCo uses the max of the two touching geoms, so scaling only one foot has no
    # effect when the floor's value is larger.
    model = env.wrapped_env.env.unwrapped.model
    fr0, ma0 = np.array(model.geom_friction), np.array(model.body_mass)
    bi = model.body_names.index(b'torso')
    vals = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    grid = np.zeros((7, 7))
    for i, fr in enumerate(vals):
        for j, ma in enumerate(vals):
            F, M = fr0.copy(), ma0.copy()
            F[:, 0] *= fr
            M[bi, 0] *= ma
            model.geom_friction, model.body_mass = F, M
            grid[i, j] = np.mean(play(args.grid_eps))
    out['grid_friction_by_mass'] = grid.tolist()
out['total_s'] = time.time() - start_time

# write to a temporary file first, so an interrupted run never leaves a broken result
with open(final + '.tmp', 'w') as f:
    json.dump(out, f)
os.rename(final + '.tmp', final)
means = {test: round(float(np.mean(out[test])), 1) for test in ('none', 'noise0.1', 'noise0.3', 'noise0.5')}
print('DONE', means, 'total %.0fs' % out['total_s'], flush=True)
