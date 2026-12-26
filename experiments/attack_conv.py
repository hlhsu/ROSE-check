"""Train a new adversary against one frozen agent and report the strongest attack found.

usage: attack_conv.py OUT STRENGTH AGENT.npz START [MAX_ITR]

OUT       folder for the results
STRENGTH  force limit, as a fraction of the maximum (see --adv_fraction in run.py)
START     number of the attacker's random start (0 also tests constant pushes)
MAX_ITR   training iterations for the attacker (default 500)

The agent takes its mean action, both while the attacker trains and in the final test. Training
stops early only if the agent is already beaten and the attack has stopped improving. The reported
score ("worst") is the lowest mean return over all attacks.
"""
import json
import os
import sys
import time

from common import *

ATTACK_SEED = 10000     # keeps the attack separate from training (seeds 0-9)
HIDDEN_SIZES = [100, 100, 100]
BATCH_SIZE = 4000
TEST_EPISODES = 20
BEATEN_RETURN = 200     # below this, the agent counts as beaten

out_dir = sys.argv[1]
strength = float(sys.argv[2])
agent_file = sys.argv[3]
start = int(sys.argv[4])
max_itr = int(sys.argv[5]) if len(sys.argv) > 5 else 500

name = os.path.basename(agent_file)[:-4]        # e.g. Hopper_rose_s0
task = name.split('_')[0]
seed = int(name.rsplit('_s', 1)[1])
result_name = '%s_f%s_r%d' % (name, strength, start)
result_path = os.path.join(out_dir, result_name)
os.makedirs(out_dir, exist_ok=True)
if os.path.exists(result_path + '.json'):
    sys.exit()

start_time = time.time()
attack_seed = ATTACK_SEED + seed + 100000 * start
seed_all(attack_seed)
env = make_env(task, strength, attack_seed)
adv_learner = Learner(env, False, HIDDEN_SIZES)

# the frozen agent, without exploration
weights = np.load(agent_file)['theta'].astype(float)
agent = NumpyPolicy(weights, adv_learner.obs_dim, env.pro_action_space.flat_dim, HIDDEN_SIZES)
agent.std = agent.std * 0.0

# train the attacker
attacker_weights = adv_learner.init_params()
attacker_baseline = None
curve = []              # the agent's mean return in each iteration
for itr in range(max_itr):
    paths = sample(env, agent, adv_learner.np_policy(attacker_weights), BATCH_SIZE)
    curve.append(mean_return(paths))
    attacker_weights, attacker_baseline = adv_learner.update(attacker_weights, attacker_baseline, paths)
    if itr >= 99:
        now = np.mean(curve[-20:])
        before = np.mean(curve[-70:-50])
        if now < BEATEN_RETURN and now > 0.95 * before:
            break


class ConstantPush(object):
    std = 0.0

    def __init__(self, force):
        self.force = force

    def mean(self, obs):
        return self.force


def test(adversary, deterministic=True):
    returns = []
    for _ in range(TEST_EPISODES):
        episode = rollout(env, agent, adversary, deterministic=deterministic)
        returns.append(float(episode['rew'].sum()))
    return returns


attacker = adv_learner.np_policy(attacker_weights)
results = {}
results['none'] = test(None)
results['trained'] = test(attacker)
results['trained_noisy'] = test(attacker, deterministic=False)
if start == 0:
    # full force in each direction, one at a time
    for i, direction in enumerate(np.eye(adv_learner.act_dim)):
        results['const+%d' % i] = test(ConstantPush(direction))
        results['const-%d' % i] = test(ConstantPush(-direction))
worst = min(np.mean(returns) for attack, returns in results.items() if attack != 'none')

np.savez_compressed(result_path + '.npz', phi=attacker_weights.astype('f4'))
with open(result_path + '.tmp', 'w') as f:
    json.dump(dict(policy=agent_file, strength=strength, start=start, itr=len(curve), curve=curve,
                   res=results, worst=worst, seconds=time.time() - start_time), f)
os.rename(result_path + '.tmp', result_path + '.json')

means = {attack: round(np.mean(returns)) for attack, returns in sorted(results.items())}
print('CONV', result_name, 'worst %.0f' % worst, means, 'itr', len(curve), 'end %.0f' % np.mean(curve[-20:]),
      '%.0fs' % (time.time() - start_time), flush=True)
