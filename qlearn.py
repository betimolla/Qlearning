
import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt
from IPython.display import clear_output
import time


def train_q_learning(env, episodes=5000, alpha=0.7, gamma=0.95):
    
    state_size = env.observation_space.n
    action_size = env.action_space.n
    Q = np.zeros((state_size, action_size))
    
    epsilon = 1.0
    epsilon_decay = 0.999
    epsilon_min = 0.01
    
    rewards = []

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0

        for step in range(200):

            if random.uniform(0,1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            new_state, reward, done, truncated, _ = env.step(action)

            Q[state, action] = Q[state, action] + alpha * (
                reward + gamma * np.max(Q[new_state]) - Q[state, action]
            )

            state = new_state
            total_reward += reward

            if done or truncated:
                break

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)

        if (episode+1) % 500 == 0:
            print("Episode:", episode+1)

    return Q, rewards


def preview_game(env, Q):
    
    state, _ = env.reset()

    plt.ion()
    fig, ax = plt.subplots()

    for step in range(30):
        frame = env.render()
        ax.clear()
        ax.imshow(frame)
        ax.axis("off")
        ax.set_title(f"Step: {step+1}")
        plt.pause(0.5)

        action = np.argmax(Q[state])
        state, reward, done, truncated, _ = env.step(action)

        if done:
            frame = env.render()
            ax.clear()
            ax.imshow(frame)
            ax.axis("off")
            if reward == 1.0:
                ax.set_title("SUCCESS! Reached the Gift! 🎁")
                print("SUCCESS! Agent reached the gift!")
            else:
                ax.set_title("Fell in a hole!")
                print("Fell in a hole!")
            plt.pause(2)
            break

    plt.ioff()
    plt.show()



print("Choose environment:")
print("1 = FrozenLake (looks like ice grid)")
print("2 = Taxi (looks like city map)")

choice = input("Enter: ")


if choice == "1":
    
    env = gym.make("FrozenLake-v1", render_mode="rgb_array", is_slippery=False)
    
    print("Training agent...")
    Q, rewards = train_q_learning(env, episodes=10000, alpha=0.8, gamma=0.99)

    print("Showing preview...")
    preview_game(env, Q)


elif choice == "2":
    
    env = gym.make("Taxi-v3", render_mode="rgb_array")
    
    print("Training Taxi agent...")
    Q, rewards = train_q_learning(env, episodes=5000)

    print("Showing preview...")
    preview_game(env, Q)

else:
    print("Invalid choice")
