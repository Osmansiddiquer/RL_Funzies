
import gymnasium as gym
import ale_py
import math
import torch
from torch import nn
from torch.distributions import Categorical
from tqdm import tqdm
import numpy as np

class Environment:
    def __init__(self, env, reward_func = None):
        """
        Initializes the Environment wrapper.
        Args:
            env: The environment to wrap.
            reward_func: A function that takes in the observation, reward, terminated, truncated, and info from the environment's step function and returns a modified reward. If None, the original reward is used.
        """
        if(not hasattr(env, 'action_space')):
            raise ValueError("The provided environment does not have an action_space attribute. Please provide a valid environment.")
        
        self._env = env
        self.set_reward_func(reward_func)
        self.action_space = self._env.action_space
        

    def step(self, action):
        "returns an observation, reward, terminated, truncated, info"
        observation, reward, terminated, truncated, info = self._env.step(action)
        reward = self._reward_func(observation, reward, terminated, truncated, info)
        return observation, reward, terminated, truncated, info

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


def generate_episodes(env, policy, num_episodes = 10):
    """
    return [ ([(observation, action, reward), ...], total_reward, truncated), ...]
    """
    episodes_cum_reward = []
    total_rewards = []
    steps_list = []
    steps = 0
    for _ in range(num_episodes):
        episode = []
        total_reward = 0
        observation, info = env.reset()
        terminated = False
        truncated = False
        steps = 0
        while not (terminated or truncated):
            action = policy(torch.as_tensor(observation, dtype=torch.float32))
            next_observation, reward, terminated, truncated, info = env.step(action)
            episode.append((observation, action, reward))
            steps += 1
            total_reward += reward
            observation = next_observation

        episodes_cum_reward.append((episode, total_reward, truncated))
        total_rewards.append(total_reward)
        steps_list.append(steps)


    avg_reward = sum(total_rewards)/num_episodes
    median_reward = sorted(total_rewards)[len(total_rewards)//2]
    avg_steps = sum(steps_list)/num_episodes if steps_list else 0
    return episodes_cum_reward, avg_reward, median_reward, avg_steps

import random
def action_sampler(nn_policy):
    """
    Wraps a trained nn.Module policy into a callable that samples an action.
    """
    def policy_fn(observation):
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = nn_policy(obs_tensor)
            # add a random vector with the same shape as logits to break ties randomly
            if (random.random() < 0.001): 
                print(f"logits: {np.array(logits)[0]}") 
            logits += torch.randn_like(logits) * 0.1
            

        # dist = Categorical(logits=logits)
        # action = dist.sample()
        # print(f"action.item(): {action.item()}, action: {action}")
        # print(f"logits: {np.array(logits).shape}")
        return np.array(logits)[0]
    return policy_fn


def prepare_training_data_from_episodes(episodes, threshold_cum_reward=15):
    """
    Prepares training data from episodes.
    Args:
        episodes: A list of episodes, where each episode is a list of (observation, action, reward) tuples, with total reward.
    Returns:
        A list of tuple (observations, actions).
    """
    training_data = []
    valid_ep_counter = 0
    while(training_data == []):
        for i in range(len(episodes)):
            truncated = episodes[i][2]
            total_reward = episodes[i][1]
            if total_reward >= threshold_cum_reward:
                episode = episodes[i][0]
                num_steps = len(episode)
                valid_ep_counter += 1
                for step_no, step in enumerate(episode):
                    observation, action, reward = step
                    if truncated or step_no < num_steps - 10:
                        training_data.append((list(observation), action))
        if training_data == []:
            # print("warning: no training data found for threshold_cum_reward = ", threshold_cum_reward, " . Lowering threshold by 5.")
            threshold_cum_reward -= 5
        

    print(f"Valid episodes found: {valid_ep_counter}/{len(episodes)}. Training data size: {len(training_data)}. Threshold used: {threshold_cum_reward}")
    return training_data
    

def train_policy_from_data(training_data, policy):
    """
    Trains a policy using the provided training data.
    Takes in a previous model to continue training from
    
    """

    if not isinstance(training_data[0][0], list):
        num_obs = 1
    else:
        num_obs = len(training_data[0][0])

    num_actions = len(training_data[0][1])

    assert isinstance(policy, nn.Module), "Policy must be a PyTorch neural network model."
    # first assert that the given policy matches the given training data
    assert num_obs == policy[0].in_features, f"Policy input size does not match training data. {num_obs} != {policy[0].in_features}"
    
    num_actions_model = [layer for layer in policy if isinstance(layer, nn.Linear)][-1].out_features

    assert num_actions == num_actions_model, f"Policy output size does not match training data. {num_actions} != {policy[-1].out_features}"



    # adjust the weights of the provided policy using training_data
    observations = [observation for observation, _ in training_data]
    actions = [action for _, action in training_data]
    
    observation_tensor = torch.as_tensor(observations, dtype=torch.float32)
    action_tensor = torch.as_tensor(np.array(actions), dtype=torch.float32)

    training_dataset = torch.utils.data.TensorDataset(observation_tensor, action_tensor)
    training_loader = torch.utils.data.DataLoader(training_dataset, batch_size=32, shuffle=True)

    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)

    # turn on training mode for the policy
    loss = None
    policy.train()
    for epoch in range(50):  # number of epochs
        for batch_observations, batch_actions in training_loader:
            optimizer.zero_grad()
            logits = policy(batch_observations)
            loss = nn.MSELoss()(logits, batch_actions)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}: Loss: {loss.item()}")

    policy.eval()

    return policy


def initialize_random_policy(env: Environment):
    """
    Initializes a random policy for the given environment.
    Args:
        env: The environment for which to initialize the policy.
    Returns:
        A policy initialized for the environment.
    """
    # implement a random policy for the environment
    return lambda obs: env.action_space.sample()


def initialize_nn_policy(env: Environment):
    """
    Initializes a neural network policy for the given environment.
    Args:
        env: The environment for which to initialize the policy.
    Returns:
        A neural network policy initialized for the environment.
    """

    num_obs = env._env.observation_space.shape[0]
    num_actions = env._env.action_space.shape[0]
    policy = nn.Sequential(
        nn.Linear(num_obs, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, num_actions),
        nn.Tanh()  # Assuming actions are in the range [-1, 1]
    )
    return policy



if __name__ == "__main__":
    env = gym.make("BipedalWalker-v3")

    env = Environment(env)
    training_loops = 10 # Kinda online training?. We generate episodes, then train on them, then repeat.
    
    policy = initialize_random_policy(env)
    nn_policy = initialize_nn_policy(env)

    for i in tqdm(range(training_loops), desc="Training Loops"):
        episodes, avg_reward, med_reward, avg_steps = generate_episodes(env, policy, num_episodes = 50)
        print(f"Training loop {i}: Avg Reward: {avg_reward:.1f}, Median Reward: {med_reward:.1f}, Avg Steps: {avg_steps:.1f}")
        data = prepare_training_data_from_episodes(episodes, threshold_cum_reward=min(100, 15+30*i))
        nn_policy = train_policy_from_data(data, nn_policy)
        policy = action_sampler(nn_policy)
        # if (avg_reward == 500):
        #     print("Max reward reached. Stopping training.")
        #     break

    torch.save(nn_policy.state_dict(), f"bipedwalker_policy_{training_loops}.pt")

    # load the model and test it
    nn_policy.load_state_dict(torch.load(f"bipedwalker_policy_{training_loops}.pt"))

    env_render = gym.make("BipedalWalker-v3", render_mode="human")
    env_render = Environment(env_render)
    # policy = action_sampler(nn_policy)
    episodes, avg_reward, med_reward, avg_steps = generate_episodes(env_render, policy, num_episodes = 1)
    print(f"Final Test: Avg Reward: {avg_reward:.1f}, Median Reward: {med_reward:.1f}, Avg Steps: {avg_steps:.1f}")

