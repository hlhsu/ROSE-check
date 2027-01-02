"""Attack one agent with the attackers that were trained against all agents of the same task.

usage: shared_attack.py FOLDER TASK METHOD SEED

FOLDER holds the trained agents, with the results of attack_conv.py in FOLDER/attack (see final_seed.sh).
Every attacker plays 2 episodes. The 5 strongest play 20 new episodes, so that a lucky test does not count.
The reported score ("worst") is the lowest mean return of these 5.
"""
import glob
import json
import os
import sys
import time

from common import *

SHARED_SEED = 30000     # not the random numbers of the other attacks
METHODS = ['baseline', 'rarl', 'rap_original', 'rap', 'rose_s', 'rose']
STRENGTH = {'InvertedPendulum': 0.25, 'Hopper': 0.5, 'Walker2d': 0.7, 'HalfCheetah': 2.0}

folder, task, method = sys.argv[1:4]
seed = int(sys.argv[4])
strength = STRENGTH[task]
name = '%s_%s_s%d' % (task, method, seed)
result_file = '%s/shared_attack/%s.json' % (folder, name)
os.makedirs(folder + '/shared_attack', exist_ok=True)
if os.path.exists(result_file):
    sys.exit()

start_time = time.time()
seed_all(SHARED_SEED + seed)
env = make_env(task, strength, SHARED_SEED + seed)
agent = load_agent('%s/%s.npz' % (folder, name), env)


def test(attacker, episodes):
    return mean_return([rollout(env, agent, attacker, deterministic=True) for _ in range(episodes)])


attackers = {}
first_test = {}
for other_method in METHODS:
    # [0-9] keeps rose (rose_s10) apart from rose_s (rose_s_s10)
    pattern = '%s/attack/%s_%s_s[0-9]*_f%s_r0.npz' % (folder, task, other_method, strength)
    for attacker_file in sorted(glob.glob(pattern)):
        label = os.path.basename(attacker_file)[len(task) + 1:].split('_f')[0]      # e.g. rose_s10
        weights = np.load(attacker_file)['phi'].astype(float)
        attackers[label] = NumpyPolicy(weights, env.observation_space.flat_dim, env.adv_action_space.flat_dim,
                                       [100, 100, 100])
        first_test[label] = test(attackers[label], 2)

strongest = sorted(first_test, key=first_test.get)[:5]
second_test = {label: test(attackers[label], 20) for label in strongest}
worst = min(second_test.values())
with open(result_file + '.tmp', 'w') as f:
    json.dump(dict(strength=strength, worst=worst, second=second_test, first=first_test,
                   seconds=time.time() - start_time), f)
os.rename(result_file + '.tmp', result_file)
print('SHARED', name, '%d attackers' % len(attackers), 'worst %.0f' % worst, '%.0fs' % (time.time() - start_time),
      flush=True)
