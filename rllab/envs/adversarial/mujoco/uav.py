import numpy as np
from gym import utils,spaces
from gym.envs.adversarial.mujoco import mujoco_env
import random
import gym


class UAV_Env(gym.Env):
    def __init__(self, len_state=1, ep_length=100, seed=0): #ep_length=30

        """ 
        Init function:
        len_state: shape of state that agent observes [250,1]: integer

        BVDP params
        nosc: number of oscillators: integer
        epsilon: coupling parameter: float
        frrms: width of the distribution of natural frequencies: float
        """

        super(UAV_Env, self).__init__()
        #Call init function and save params

        np.random.seed(seed)
        random.seed(seed)
       
    
        
        self.ep_length = ep_length

        #Dimensionality of our observation space
        adv_max_force = 1.0
        high_adv = np.ones(3)*adv_max_force
        low_adv = -high_adv
        self.adv_action_space = spaces.Box(low_adv, high_adv) # Box(3,)
        self.pro_action_space = self.adv_action_space



        # adv_max_force = 5.0
        # high_adv = np.ones(2)*adv_max_force
        # low_adv = -high_adv
        # self.adv_action_space = spaces.Box(low_adv, high_adv)

        # self.action_space = Box(low=-1.0, high=2.0, shape=(3, 1), dtype=np.float32) # vector starting from current to target position
        self.observation_space = spaces.Box(low=-1.0, high=2.0, shape=(3, 1))

        self.len_state = len_state
        #Reset environment
        self.curr_pos = self.reset()
    
    def _adv_to_xfrc(self, adv_act):
        new_xfrc = self.model.data.xfrc_applied*0.0
        # new_xfrc[self._adv_bindex] = np.array([adv_act[0], 0., adv_act[1], 0., 0., 0.])
        self.model.data.xfrc_applied = new_xfrc


    def sample_action(self):
        class act(object):
            def __init__(self,pro=None,adv=None):
                self.pro=pro
                self.adv=adv
        sa = act(self.pro_action_space.sample(), self.adv_action_space.sample())
        return sa

        

        

    def step(self, act):
        """
        Function that called at each step.

        action: signal to make perturbation: [[float]]
        returns: arrayed_version:np.array(1,len_state), 
        Reward: Our reward function :float, 
        done: Does it end? :Bool, 
        additional_information: Nothing to show :( :{} 
        """


        if hasattr(act, '__dict__'):
            # self._adv_to_xfrc(act.adv)
            action = act.pro
           
        else:
            action = act
        

        # print('action: ', action)
        # print('self.curr: ', self.curr_pos)
        self.curr_pos += action
        self.y_state.append(list(self.curr_pos))

        # print('self.curr_pos: ', self.curr_pos)
        
     
        # #Check length of our state
        if len(self.y_state) > self.len_state:
            self.y_state = self.y_state[1:]

        self.current_step += 1

        if self.current_step >= self.ep_length:
            self.done = True
        else:
            if any(num > 10 for num in list(self.curr_pos)) or any(num < 0 for num in list(self.curr_pos)):
                self.done = True
            

        # #Make vectorized form
        # arrayed_version = np.array(self.y_state)
        
        
        return self.curr_pos, self.Reward(self.curr_pos, self.target), self.done, {} 

    
    def reset(self):
        """
        Reset environment, and get a window 250 of self.len_state size

        Returns:arrayed_version:np.array(1,len_state)

        """
        self.current_step = 0 
        self.target = np.random.uniform(0.0, 10.0, 3)
        self.curr_pos = np.random.uniform(0.0, 10.0, 3)
        self.last_dist_goal = np.sqrt(np.sum(np.square(self.target - self.curr_pos)))
        self.done = False
        self.y_state = []


        self.y_state.append(list(self.curr_pos))
        
        

       
        return self.curr_pos
        
 

    def Reward(self,curr_pos, target):
        """
        Super duper reward function, i am joking, just sum of absolute values which we supress + penalty for actions
        returns: float
        """

        dist_goal = np.sqrt(np.sum(np.square(target - curr_pos)))

        # print('previous dist goal: ', self.last_dist_goal, dist_goal, self.last_dist_goal - dist_goal)

        difference = self.last_dist_goal - dist_goal
        self.last_dist_goal = dist_goal
        
        return difference
    
    def update_adversary(self, new_adv_max):
        from gym import spaces
        adv_max_force = new_adv_max
        adv_action_shape = self.adv_action_space.shape[0]
        high_adv = np.ones(adv_action_shape)*adv_max_force
        low_adv = -high_adv
        self.adv_action_space = spaces.Box(low_adv, high_adv)

  