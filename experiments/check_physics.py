"""Check that scaling the mass or friction, or pushing the robot, really changes the motion.

Every test starts from the same state and uses the same agent actions, so repeating it must give
exactly the same motion.
"""
from common import *

STEPS = 60


def final_position(env, friction=1.0, mass=1.0, push=0.0):
    sim = env.wrapped_env.env.unwrapped
    model = sim.model
    old_friction = np.array(model.geom_friction)
    old_mass = np.array(model.body_mass)
    new_friction = old_friction.copy()
    new_mass = old_mass.copy()
    new_friction[:, 0] *= friction
    new_mass[model.body_names.index(b'torso'), 0] *= mass
    model.geom_friction = new_friction
    model.body_mass = new_mass

    env.reset()
    sim.set_state(sim.init_qpos.ravel(), sim.init_qvel.ravel())
    rng = np.random.RandomState(1)
    for _ in range(STEPS):
        action = Act()
        action.pro = rng.uniform(-1, 1, env.pro_action_space.flat_dim)
        action.adv = np.ones(env.adv_action_space.flat_dim) * push
        env.step(action)
    position = np.array(model.data.qpos).ravel()

    model.geom_friction = old_friction
    model.body_mass = old_mass
    return position


for task in ('Hopper', 'HalfCheetah', 'Walker2d'):
    env = make_env(task, 0.25, 0)
    normal = final_position(env)

    def difference(**changes):
        return abs(final_position(env, **changes) - normal).max()

    repeat = difference()
    low_friction = difference(friction=0.7)
    high_friction = difference(friction=1.3)
    heavy = difference(mass=1.3)
    pushed = difference(push=1.0)
    print('PHYS %s repeat %.1e friction x0.7 %.1e x1.3 %.1e mass %.1e adversary %.1e' % (
        task, repeat, low_friction, high_friction, heavy, pushed))
    assert repeat == 0
    assert min(low_friction, high_friction, heavy, pushed) > 1e-6
print('PHYS ok')
