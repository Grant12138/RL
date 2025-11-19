"""
This program runs a CartPole environment created from the Gymnasium library. The core components of the environment include the state 
(notably, initial and final) of the pole, what the agent sees (observation), the action it decides to take (that modifies the state of the 
pole) after making an observation, and the feedback (reward) the agent receives after taking the action. The agent takes random action in this 
program and there is no training. The agent receives a reward if the pole does not fall for over 12 degrees after a single step, where a step 
is defined as one observation-action-observation loop. That said, the program terminates if the pole's angle relative to the vertical exceeds 
12 degrees.
"""

import gymnasium as gym

# ---- Define & initialize an Env instance --- #
env = gym.make("CartPole-v1", render_mode="human")                                                                                                                     
observation, info = env.reset()

print(f"Initial State: {observation}")

episode_over = False
total_reward = 0

# ---- Agent-Env Loop ---- #
while not episode_over:
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward += reward
    episode_over = terminated or truncated

print(f"Episode finished! Total reward: {total_reward}")
env.close()