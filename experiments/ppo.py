"""Clipped PPO (Schulman et al. 2017), used by run.py --algo ppo.

PPOLearner replaces only the policy update of common.Learner (TRPO from rllab). Sampling, GAE advantages and the
linear value baseline are shared, so the two algorithms differ only in the update step. No entropy bonus.
Adam's moments are reset at the start of every update, because one learner serves all adversaries in turn.
"""
import lasagne, theano
import theano.tensor as TT
from common import np, Learner


class PPOLearner(Learner):
    def __init__(self, env, is_pro, hidden, clip=0.2, lr=3e-4, epochs=10, minibatch=256):
        Learner.__init__(self, env, is_pro, hidden)
        self.epochs, self.minibatch = epochs, minibatch
        obs, act, mean, lstd = TT.matrices('obs', 'act', 'old_mean', 'old_log_std'); adv = TT.vector('adv')
        dist, old = self.policy.distribution, dict(mean=mean, log_std=lstd)
        new = self.policy.dist_info_sym(obs, {})
        ratio = dist.likelihood_ratio_sym(act, old, new)
        loss = -TT.mean(TT.minimum(ratio * adv, TT.clip(ratio, 1 - clip, 1 + clip) * adv))
        params = self.policy.get_params(trainable=True)
        updates = lasagne.updates.adam(loss, params, learning_rate=lr)
        self.moments = [v for v in updates if v not in params]
        opt = dict(allow_input_downcast=True, on_unused_input='ignore')
        self.step = theano.function([obs, act, adv, mean, lstd], loss, updates=updates, **opt)
        self.diagnose = theano.function([obs, act, adv, mean, lstd],
                                        [loss, TT.mean(dist.kl_sym(old, new)), TT.mean(TT.gt(abs(ratio - 1), clip))], **opt)
        self.info = {}

    def update(self, flat, coeffs, paths):
        """One PPO update from `flat`; returns (new_flat, new_baseline_coeffs)."""
        d = self._process(flat, coeffs, paths)
        x = [d['observations'], d['actions'], d['advantages'], d['agent_infos']['mean'], d['agent_infos']['log_std']]
        for v in self.moments:
            v.set_value(v.get_value() * 0)
        n = len(x[0])
        for _ in range(self.epochs):
            order = np.random.permutation(n)
            for i in range(0, n, self.minibatch):
                b = order[i:i + self.minibatch]
                self.step(*[y[b] for y in x])
        self.info = dict(zip(('loss', 'kl', 'clipped'), map(float, self.diagnose(*x))))
        new = self.policy.get_param_values().copy()
        assert np.all(np.isfinite(new)), 'PPO update gave non-finite weights'
        return new, self.baseline.get_param_values()
