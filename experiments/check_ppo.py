"""Check the PPO update: its loss, improvement, clipping, and that the same seed gives the same result."""
from common import *
from ppo import PPOLearner

HIDDEN = (100, 100, 100)


def log_prob(policy, data):
    means = np.array([policy.mean(obs) for obs in data['observations']])
    return -0.5 * (((data['actions'] - means) / policy.std) ** 2).sum(1) - np.log(policy.std).sum()


for is_pro in (True, False):
    seed_all(0)
    env = make_env('Hopper', 0.25, 0)
    learner = PPOLearner(env, is_pro, HIDDEN)
    other = Learner(env, not is_pro, HIDDEN)
    weights = learner.init_params()
    policy = learner.np_policy(weights)
    other_policy = other.np_policy(other.init_params())
    if is_pro:
        paths = sample(env, policy, other_policy, 4000)
    else:
        paths = sample(env, other_policy, policy, 4000)
    data = learner._process(weights, None, paths)
    advantages = data['advantages']

    # the same seed must give the same update
    np.random.seed(1)
    new_weights, _ = learner.update(weights, None, paths)
    np.random.seed(1)
    repeated, _ = learner.update(weights, None, paths)
    assert np.array_equal(new_weights, repeated), 'the update is not repeatable'

    # the loss must match the same formula in numpy
    ratio = np.exp(log_prob(learner.np_policy(new_weights), data) - log_prob(policy, data))
    loss = -np.mean(np.minimum(ratio * advantages, np.clip(ratio, 0.8, 1.2) * advantages))
    assert abs(loss - learner.info['loss']) < 1e-6, (loss, learner.info)

    gain = np.mean(ratio * advantages) - np.mean(advantages)
    assert gain > 0
    print('CHECK ppo', 'agent' if is_pro else 'adversary', 'gain %.4f' % gain, learner.info)

# a smaller clipping range must give a smaller step
normal_kl = learner.info['kl']
careful = PPOLearner(env, False, HIDDEN, clip=0.02)
careful.update(weights, None, paths)
print('CHECK clip 0.02 kl %.5f < clip 0.2 kl %.5f' % (careful.info['kl'], normal_kl))
assert careful.info['kl'] < normal_kl
print('CHECK ppo ok')
