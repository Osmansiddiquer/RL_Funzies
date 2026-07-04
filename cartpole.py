
import gymnasium as gym
import ale_py
import math
import torch
from torch import nn
from torch.distributions import Categorical

class Environment:
    def __init__(self, env, reward_func = None):
        """
        Initializes the Environment wrapper.
        Args:
            env: The environment to wrap.
            reward_func: A function that takes in the observation, reward, terminated, truncated, and info from the environment's step function and returns a modified reward. If None, the original reward is used.
        """
        self._env = env
        self.set_reward_func(reward_func)
        self.action_space = self._env.action_space

    def step(self, action):
        "returns an observation, reward, terminated, truncated, info"
        observation, reward, terminated, truncated, info = self._env.step(action)
        reward = self._reward_func(observation, reward, terminated, truncated, info)

    def reset(self, **kwargs):
        return self._env.reset(**kwargs)
    
    def set_reward_func(self, reward_func):
        if reward_func is None:
            self._reward_func = lambda obs, rew, ter, trun, info: rew
        else:
            self._reward_func = reward_func
   
class Agent:
    """
    Class representing an agent that interacts with an environment using a policy.
    It takes observations from the environment and returns actions based on the policy.
    """

    def __init__(self, policy):
        """
        Initializes the Agent.
        Args:
            policy: A callable that takes in an observation and returns an action. If None, a random policy is used.
        """
        self.set_policy(policy)

    def set_policy(self, policy):
        """
        Sets the policy for the agent.
        Args:
            policy: A callable that takes in an observation and returns an action.
        """
        if not callable(policy):
            raise ValueError("Policy must be a callable that takes in an observation and returns an action.")
        self._policy = policy

    def act(self, observation):
        """
        Returns an action based on the current observation using the policy.
        Args:
            observation: The current observation from the environment.
        Returns:
            The action to take based on the policy.
        """
        return self._policy(observation)

def to_rad(angle_deg: float):
    return angle_deg * math.pi/180

POLE_ANGLE_MIN = to_rad(-24)
POLE_ANGLE_MAX = to_rad(24)

POLE_ANGLE_SPAN = abs(POLE_ANGLE_MIN) + abs(POLE_ANGLE_MAX)

# def cartpole_reward(obs):
#     cart_pos        = obs[0]; cart_vel        = obs[1]
#     pole_angle      = obs[2]; pole_ang_vel    = obs[3]

#     err_pole_angle = abs(pole_angle)
#     reward_factor = 5
#     reward = reward_factor * (1 - (err_pole_angle/POLE_ANGLE_MAX))
#     return reward


# cartpole_policy = nn.Sequential(
#     nn.Linear(num_obs, 64),
#     nn.ReLU(),
#     nn.Linear(64, 64),
#     nn.ReLU(),
#     nn.Linear(64, 2),
# )

# obs_tensor = torch.as_tensor(observation, dtype=torch.float32)
# action = cartpole_policy(obs_tensor)


# reward_cum = 0
# for _ in range(100):
#     action = env.action_space.sample()
#     # print(action)
#     observation, reward, terminated, truncated, info = env.step(action)
#     # reward shaping
#     reward_cum += cartpole_reward(observation)

#     # print(observation)
    
#     if terminated or truncated:
#         observation, info = env.reset()
#         reward_cum = 0

#     env.render()
#     env.close()

def generate_episodes(env, policy, num_episodes = 10):
    """
    return [ ([(observation, action, reward), ...], total_reward), ...]
    """
    episodes_cum_reward = []
    for _ in range(num_episodes):
        episode = []
        total_reward = 0
        observation, info = env.reset()
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = policy(observation)
            next_observation, reward, terminated, truncated, info = env.step(action)
            episode.append((observation, action, reward))
            total_reward += reward
            observation = next_observation

        episodes_cum_reward.append((episode, total_reward))
    return episodes_cum_reward

def prepare_training_data_from_episodes(episodes):
    """
    Prepares training data from episodes.
    Args:
        episodes: A list of episodes, where each episode is a list of (observation, action, reward) tuples.
    Returns:
        A tuple of (observations, actions, rewards), where each is a list.
    """
    #TODO: implement this function
    training_data = []
    return training_data
    

def train_policy_from_data(training_data, policy=None):
    """
    Trains a policy using the provided training data.
    Takes in a previous model to continue training from, or creates a new model if None.
    """
    #TODO: handle the case where model is None and create a new model that matches the observation and action space of the environment

    #TODO: train loop for the model using the training data
    return policy

    


if __name__ == "__main__":
    env = Environment(gym.make("CartPole-v1", render_mode = 'human'))
    random_policy = lambda : env.action_space.sample()
    training_loops = 10 # Kinda online training?. We generate episodes, then train on them, then repeat.
    
    policy = random_policy

    for i in range(training_loops):
        episodes = generate_episodes(env, policy, num_episodes = 10)
        data = prepare_training_data_from_episodes(episodes)
        policy = train_policy_from_data(data)
    
