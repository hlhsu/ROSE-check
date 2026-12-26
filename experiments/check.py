"""Check the numpy policy, the sampling speed and the SVPG update.

usage: check.py TASK        (for example: check.py Hopper)
"""
import sys
import time

from common import *

HIDDEN = (100, 100, 100)

if len(sys.argv) != 2:
    sys.exit('usage: check.py TASK')
task = sys.argv[1]
seed_all(0)
env = make_env(task, 0.25, 0)
obs_dim = env.observation_space.flat_dim


def check_policy(is_pro):
    """The numpy policy must give the same output as the Theano policy."""
    theano_policy = GaussianMLPPolicy(env_spec=env.spec, hidden_sizes=HIDDEN, is_protagonist=is_pro)
    action_space = env.pro_action_space if is_pro else env.adv_action_space
    weights = theano_policy.get_param_values()
    weights = weights + 0.1 * np.random.randn(weights.size)
    theano_policy.set_param_values(weights)
    numpy_policy = NumpyPolicy(weights, obs_dim, action_space.flat_dim, HIDDEN)

    error = 0
    for _ in range(50):
        obs = np.random.randn(obs_dim)
        info = theano_policy.get_action(obs)[1]
        error = max(error, abs(info['mean'] - numpy_policy.mean(obs)).max())
        error = max(error, abs(info['log_std'] - numpy_policy.log_std).max())
    assert error < 1e-9, error
    return numpy_policy, error


def slow_svpg_direction(X, G):
    """The SVPG formula written as a plain double loop."""
    n = len(X)
    distances = np.array([[((x - y) ** 2).sum() for y in X] for x in X])
    h = np.median(distances[np.triu_indices(n, 1)]) / np.log(n + 1)
    directions = []
    for i in range(n):
        total = 0
        for j in range(n):
            kernel = np.exp(-distances[j, i] / h)
            total = total + kernel * (G[j] - 2 / h * (X[j] - X[i]))
        directions.append(total / n)
    return np.array(directions)


def spread(X):
    return ((X[:, None] - X[None]) ** 2).sum()


def check_svpg_direction():
    X = np.random.randn(6, 4)
    G = np.random.randn(6, 4)
    assert np.allclose(svpg_direction(X, G)[0], slow_svpg_direction(X, G))

    # 100 particles should settle into a normal distribution with mean 2 and standard deviation 0.5
    particles = np.random.randn(100, 1) - 5
    for _ in range(3000):
        gradient = -(particles - 2) / 0.25
        particles = particles + 0.05 * svpg_direction(particles, gradient)[0]
    print('CHECK svpg mean/std (want 2, 0.5): %.3f %.3f' % (particles.mean(), particles.std()))
    assert abs(particles.mean() - 2) < 0.05
    assert abs(particles.std() - 0.5) < 0.08

    # without a gradient, the particles should only push each other apart
    moved = X + 1e-3 * svpg_direction(X, 0 * G)[0]
    assert spread(moved) > spread(X)


def objective_gain(learner, old_weights, new_weights, paths):
    """How much an update improves the adversary's objective on the same data."""
    data = learner._process(old_weights, None, paths)
    advantages = data['advantages']

    def log_prob(policy):
        means = np.array([policy.mean(obs) for obs in data['observations']])
        return -0.5 * (((data['actions'] - means) / policy.std) ** 2).sum(1) - np.log(policy.std).sum()

    change = log_prob(learner.np_policy(new_weights)) - log_prob(learner.np_policy(old_weights))
    return np.mean(np.exp(change) * advantages) - np.mean(advantages)


def check_svpg_update(agent):
    learner = Learner(env, False, HIDDEN)
    old = [learner.init_params() for _ in range(3)]
    batches = [sample(env, agent, learner.np_policy(weights), 1500) for weights in old]
    # with a tiny alpha the update is almost a plain policy gradient, so every adversary should improve
    new, _, info = learner.svpg_update(old, [None] * 3, batches, {}, alpha=1e-6, lr=1e-4)
    gains = [objective_gain(learner, x, y, paths) for x, y, paths in zip(old, new, batches)]
    print('CHECK svpg adversary surrogate gain (want > 0):', np.round(gains, 5), info)
    assert min(gains) > 0


agent, agent_error = check_policy(True)
adversary, adversary_error = check_policy(False)

start_time = time.time()
n_steps = sum(len(path['rew']) for path in sample(env, agent, adversary, 5000))
speed = n_steps / (time.time() - start_time)
print('CHECK %s policy err %.1e steps/s %d obs %d' % (task, max(agent_error, adversary_error), speed, obs_dim),
      'adv bounds', env.adv_action_space.bounds[1])

check_svpg_direction()
check_svpg_update(agent)
