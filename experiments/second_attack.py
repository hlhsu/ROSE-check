"""A second attack on one frozen agent, which starts from the best constant push and takes larger steps.

usage: second_attack.py OUT STRENGTH AGENT.npz [MAX_ITR]

First every constant push along one axis is tested. The attacker starts close to the strongest of them and is
trained with TRPO. Every 50 iterations it is tested, and the strongest version is kept and tested again on new
episodes. The reported score ("worst") is the lowest mean return of the constant pushes and the kept attacker.
"""
import json
import os
import sys
import time

from common import *

ATTACK_SEED = 20000     # not the random numbers of attack_conv.py
HIDDEN_SIZES = [100, 100, 100]
STEP_SIZE = 0.03        # KL limit, 0.01 in attack_conv.py
BATCH_SIZE = 4000

out_dir = sys.argv[1]
strength = float(sys.argv[2])
agent_file = sys.argv[3]
max_itr = int(sys.argv[4]) if len(sys.argv) > 4 else 500

name = os.path.basename(agent_file)[:-4]        # e.g. Hopper_rose_s10
task = name.split('_')[0]
seed = int(name.rsplit('_s', 1)[1])
result_path = os.path.join(out_dir, '%s_f%s' % (name, strength))
os.makedirs(out_dir, exist_ok=True)
if os.path.exists(result_path + '.json'):
    sys.exit()

start_time = time.time()
seed_all(ATTACK_SEED + seed)
env = make_env(task, strength, ATTACK_SEED + seed)
adv_learner = Learner(env, False, HIDDEN_SIZES, STEP_SIZE)
agent = load_agent(agent_file, env)


class ConstantPush(object):
    std = 0.0

    def __init__(self, force):
        self.force = force

    def mean(self, obs):
        return self.force


def test(adversary, episodes):
    return mean_return([rollout(env, agent, adversary, deterministic=True) for _ in range(episodes)])


# test full force in each direction, one at a time
n = adv_learner.act_dim
pushes = []
for axis in np.eye(n):
    pushes += [axis, -axis]
constant = [test(ConstantPush(push), 20) for push in pushes]
strongest_push = pushes[int(np.argmin(constant))]

# The weights end with: last layer (100 x n), its bias (n), log of the exploration noise (n).
# Small weights and the push as bias make the first attacker almost equal to the constant push.
weights = adv_learner.init_params()
weights[-n:] = np.log(0.5)
weights[-2 * n:-n] = strongest_push
weights[-2 * n - HIDDEN_SIZES[-1] * n:-2 * n] *= 0.01

baseline = None
curve = []              # the agent's mean return in each iteration
checks = [test(adv_learner.np_policy(weights), 10)]
best_score, best_weights = checks[0], weights
for itr in range(max_itr):
    paths = sample(env, agent, adv_learner.np_policy(weights), BATCH_SIZE)
    curve.append(mean_return(paths))
    weights, baseline = adv_learner.update(weights, baseline, paths)
    if itr % 50 == 49 or itr == max_itr - 1:
        checks.append(test(adv_learner.np_policy(weights), 10))
        if checks[-1] < best_score:
            best_score, best_weights = checks[-1], weights

trained = test(adv_learner.np_policy(best_weights), 20)
worst = min(constant + [trained])
with open(result_path + '.tmp', 'w') as f:
    json.dump(dict(strength=strength, constant=constant, checks=checks, trained=trained, worst=worst,
                   curve=curve, seconds=time.time() - start_time), f)
os.rename(result_path + '.tmp', result_path + '.json')
print('SECOND', name, 'worst %.0f' % worst, 'constant %.0f' % min(constant), 'trained %.0f' % trained,
      '%.0fs' % (time.time() - start_time), flush=True)
