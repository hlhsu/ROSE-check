"""Shared pieces: numpy policy inference, rollouts, TRPO learner wrapper.

One Theano policy + optimizer is compiled per side (agent / adversary); the
adversary ensemble is a list of flat parameter vectors swapped in and out. So
members cannot overwrite each other.
"""
import json, os, sys, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rllab.algos.multi_trpo import TRPO
from rllab.baselines.linear_feature_baseline import LinearFeatureBaseline
from rllab.envs.gym_env import GymEnv
from rllab.envs.normalized_env import normalize
from rllab.misc import ext, logger
from rllab.policies.gaussian_mlp_policy import GaussianMLPPolicy
from rllab.sampler import parallel_sampler

# This conda env's gym has no gym.envs.adversarial; the repo carries the same files.
import rllab.envs.adversarial as _adv
import rllab.envs.adversarial.mujoco as _advm
sys.modules['gym.envs.adversarial'] = _adv
sys.modules['gym.envs.adversarial.mujoco'] = _advm

# defaults of the original scripts: discount factor, GAE coefficient, KL constraint
GAMMA, LAM, KL = 0.995, 0.97, 0.01
ENVS = {'Ant': 'AntAdv-v1', 'InvertedPendulum': 'InvertedPendulumAdv-v1',
        'Hopper': 'HopperAdv-v1', 'HalfCheetah': 'HalfCheetahAdv-v1',
        'Walker2d': 'Walker2dAdv-v1'}


# a container that holds two actions at once: the agent's action and the adversary's push
class Act(object):
    pro = None
    adv = None


def make_env(task, adv_fraction, seed):
    # several env constructors call np.random.seed(0), which would give every seed the same noise
    state = np.random.get_state()
    env = normalize(GymEnv(ENVS[task], adv_fraction))
    np.random.set_state(state)
    env.wrapped_env.env.seed(seed)
    return env


class NumpyPolicy(object):
    """Same function as GaussianMLPPolicy.get_action, from a flat vector."""
    def __init__(self, flat, obs_dim, act_dim, hidden):
        self.layers, i, d = [], 0, obs_dim
        for h in list(hidden) + [act_dim]:
            W = flat[i:i + d * h].reshape(d, h); i += d * h
            b = flat[i:i + h]; i += h
            self.layers.append((W, b)); d = h
        self.log_std = np.maximum(flat[i:i + act_dim], np.log(1e-6)); i += act_dim
        assert i == len(flat)
        self.std = np.exp(self.log_std)

    def mean(self, o):
        for W, b in self.layers[:-1]:
            o = np.tanh(o.dot(W) + b)
        W, b = self.layers[-1]
        return o.dot(W) + b


def load_agent(agent_file, env):
    """A trained agent that always takes its mean action. Its network size is read from the settings of the run."""
    with open(agent_file[:-4] + '.json') as f:
        hidden = json.load(f)['config']['hidden']
    weights = np.load(agent_file)['theta'].astype(float)
    agent = NumpyPolicy(weights, env.observation_space.flat_dim, env.pro_action_space.flat_dim, hidden)
    agent.std = agent.std * 0.0
    return agent


def rollout(env, pro, adv, horizon=1000, deterministic=False, noise_std=0.0):
    """adv=None means zero force. noise_std: Gaussian noise on agent actions."""
    nadv = env.adv_action_space.flat_dim    # how many numbers make up the adversary's push
    # observations, protagonist's actions, adversary's actions, rewards,
    # means of the protagonist's actions, means of the adversary's actions
    O, PA, AA, R, PM, AM = [], [], [], [], [], []
    o = env.reset()
    for _ in range(horizon):
        o = np.asarray(o, dtype=float).ravel()
        pm = pro.mean(o)
        pa = pm if deterministic else pm + pro.std * np.random.randn(len(pm))
        if adv is None:
            am = aa = np.zeros(nadv)
        else:
            am = adv.mean(o)
            aa = am if deterministic else am + adv.std * np.random.randn(nadv)
        act = Act(); act.pro = pa; act.adv = aa
        if noise_std:
            act.pro = pa + noise_std * np.random.randn(len(pa))
        O.append(o); PA.append(pa); AA.append(aa); PM.append(pm); AM.append(am)
        o, r, d, _ = env.step(act)
        R.append(r)
        if d:
            break
    return dict(obs=np.array(O), pa=np.array(PA), aa=np.array(AA), pm=np.array(PM),
                am=np.array(AM), rew=np.array(R, dtype=float))


def sample(env, pro, adv, n_steps, horizon=1000):
    paths, n = [], 0
    while n < n_steps:
        p = rollout(env, pro, adv, horizon)
        paths.append(p); n += len(p['rew'])
    return paths


def mean_return(paths):
    return float(np.mean([p['rew'].sum() for p in paths]))


class Learner(object):
    """TRPO (the repo's implementation) for one side."""
    def __init__(self, env, is_pro, hidden, kl=KL):
        self.env, self.is_pro, self.hidden = env, is_pro, tuple(hidden)
        mk = lambda p: GaussianMLPPolicy(env_spec=env.spec, hidden_sizes=self.hidden, is_protagonist=p)
        self.policy = mk(is_pro)    # the network this learner trains
        other = mk(not is_pro)      # a network for the other side
        self.baseline = LinearFeatureBaseline(env_spec=env.spec)
        b2 = LinearFeatureBaseline(env_spec=env.spec)
        pro, adv = (self.policy, other) if is_pro else (other, self.policy)
        pb, ab = (self.baseline, b2) if is_pro else (b2, self.baseline)
        parallel_sampler.initialize(1)
        self.algo = TRPO(env=env, pro_policy=pro, adv_policy=adv, pro_baseline=pb,
                         adv_baseline=ab, batch_size=4000, max_path_length=1000, n_itr=1,
                         discount=GAMMA, gae_lambda=LAM, step_size=kl, is_protagonist=is_pro)
        self.obs_dim = env.observation_space.flat_dim
        self.act_dim = (env.pro_action_space if is_pro else env.adv_action_space).flat_dim

    def init_params(self):
        """Fresh random initialisation (same initialiser as the policy class)."""
        p = GaussianMLPPolicy(env_spec=self.env.spec, hidden_sizes=self.hidden, is_protagonist=self.is_pro)
        return p.get_param_values().copy()

    def np_policy(self, flat):
        return NumpyPolicy(flat, self.obs_dim, self.act_dim, self.hidden)

    def _process(self, flat, coeffs, paths):
        self.policy.set_param_values(flat)
        self.baseline.set_param_values(coeffs)
        a, m, s = ('pa', 'pm', 1.0) if self.is_pro else ('aa', 'am', -1.0)
        ls = np.maximum(flat[-self.act_dim:], np.log(1e-6))
        ps = [dict(observations=p['obs'], actions=p[a], rewards=s * p['rew'], env_infos={},
                   agent_infos=dict(mean=p[m], log_std=np.tile(ls, (len(p['rew']), 1)))) for p in paths]
        data = self.algo.sampler.process_samples(1, ps)
        del logger._tabular[:]
        return data

    def update(self, flat, coeffs, paths):
        """One TRPO step from `flat`; returns (new_flat, new_baseline_coeffs)."""
        self.algo.train(self._process(flat, coeffs, paths))
        return self.policy.get_param_values().copy(), self.baseline.get_param_values()

    def svpg_update(self, flats, coeffs, batches, opt_state, alpha=10.0, lr=1e-3):
        """One SVPG step (Liu et al. 2017, Algorithm 1) on the ensemble.

        dx_i = 1/n sum_j [k(x_j,x_i) grad_j J(x_j)/alpha + grad_{x_j} k(x_j,x_i)],
        J = the adversary's return (minus the agent's), flat prior,
        k = exp(-|x-x'|^2/h), h = med^2/log(n+1), step by Adam as in the SVPG paper.
        grad J is the plain policy gradient with rllab's standardised GAE advantages.
        opt_state: dict kept by the caller between iterations (Adam moments).
        """
        n, new_c, inputs, G = len(flats), [], [], []
        opt = self.algo.optimizer
        dist = self.policy.distribution.dist_info_keys
        for x, c, b in zip(flats, coeffs, batches):
            d = self._process(x, c, b)
            new_c.append(self.baseline.get_param_values())
            inp = (d['observations'], d['actions'], d['advantages']) + tuple(d['agent_infos'][k] for k in dist)
            inputs.append(inp)
            G.append(-opt._opt_fun['f_grad'](*inp) / alpha)   # f_grad is the gradient of -J
        X, G = np.array(flats), np.array(G)
        phi, K = svpg_direction(X, G)
        X_new = X + adam_step(phi, opt_state, lr)
        kls = []
        for i in range(n):                                     # diagnostic only, no constraint
            self.policy.set_param_values(X_new[i])
            kls.append(float(opt._opt_fun['f_constraint'](*inputs[i])))
        drive = K.dot(G) / n
        info = dict(kl=float(np.mean(kls)), kl_max=float(np.max(kls)),
                    offdiag_k=float(K[~np.eye(n, dtype=bool)].mean()),
                    repulsion_ratio=float(np.linalg.norm(phi - drive) / np.linalg.norm(drive)))
        return list(X_new), new_c, info


def adam_step(g, st, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Adam ascent step for gradient g; st holds the moments."""
    st['t'] = st.get('t', 0) + 1
    st['m'] = b1 * st.get('m', 0.0) + (1 - b1) * g
    st['v'] = b2 * st.get('v', 0.0) + (1 - b2) * g ** 2
    return lr * st['m'] / (1 - b1 ** st['t']) / (np.sqrt(st['v'] / (1 - b2 ** st['t'])) + eps)


def svpg_direction(X, G):
    """SVPG eq. (9) for particles X (n,d) with scores G = grad J / alpha; returns (phi, K)."""
    n = len(X)
    d2 = np.maximum(((X[:, None] - X[None]) ** 2).sum(-1), 0)
    h = np.median(d2[np.triu_indices(n, 1)]) / np.log(n + 1) + 1e-12
    K = np.exp(-d2 / h)
    return (K.dot(G) + 2.0 / h * (X * K.sum(1)[:, None] - K.dot(X))) / n, K


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); ext.set_seed(seed)
