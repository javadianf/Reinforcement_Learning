# Reinforcement_Learning
Deep Reinforcement Learning course from Hugging Face 🤗

https://huggingface.co/learn/deep-rl-course/en/unit0/introduction

My notebooks for the hands-on part of each unit. Every trained agent is pushed to the Hugging Face Hub, where its model card shows the evaluation result and a replay video.

## Unit 1: PPO on LunarLander
Trained an agent to land the lunar lander on the landing pad.
 
- **Method:** Proximal Policy Optimization (PPO), an actor-critic policy gradient method with a clipped surrogate objective and Generalized Advantage Estimation (GAE).
- **Objective:** $L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$, with $r_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_{old}}(a_t|s_t)$
- **Setup:** `MlpPolicy` (fully connected network, input is an 8-value state vector, 4 discrete actions), 16 vectorized environments, 2M timesteps, Adam optimizer. Hyperparameters: n_steps 1024, batch_size 64, n_epochs 4, gamma 0.999, gae_lambda 0.98, ent_coef 0.01.
- **Packages:** Stable-Baselines3, PyTorch, Gymnasium (Box2D), huggingface_sb3

- Notebook: [unit1.ipynb](Reinforcement_Learning_courses/notebooks/unit1.ipynb)
- Result: [LunarLander-v3](https://huggingface.co/javadian/ppo-LunarLander-v3)


https://github.com/user-attachments/assets/f9e76543-8ea8-4efe-b96c-979843de46f6


Trained on LunarLander-v3, since gymnasium 1.x removed LunarLander-v2.

## Unit 2: Q-Learning on FrozenLake and Taxi
Implemented tabular Q-Learning from scratch with NumPy.
Used tabular Q-Learning from scratch.
 
- **Method:** Q-Learning, a value-based, off-policy, temporal difference (TD) control method. The Q-table stores one value per state-action pair: 16x4 for FrozenLake, 500x6 for Taxi.
- **Update rule (Bellman equation):** $Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$
- **Exploration:** epsilon-greedy policy with exponential decay, $\epsilon = \epsilon_{min} + (\epsilon_{max} - \epsilon_{min})\,e^{-\lambda \cdot episode}$. The final policy is greedy, $\arg\max_a Q(s,a)$.
- **Setup:** learning rate $\alpha$ = 0.7, $\gamma$ = 0.95. 10,000 training episodes for FrozenLake, 25,000 for Taxi. Taxi is evaluated on a fixed list of seeds.
- **Packages:** NumPy, Gymnasium (toy-text), imageio, pickle, huggingface_hub

- Notebook: [unit2.ipynb](Reinforcement_Learning_courses/notebooks/unit2.ipynb)
- Results: [FrozenLake-v1 4x4 no slippery](https://huggingface.co/javadian/q-FrozenLake-v1-4x4-noSlippery), [Taxi-v3](https://huggingface.co/javadian/q-Taxi-v3)


https://github.com/user-attachments/assets/28a99c2d-5d39-4385-b275-52972f6927ca



https://github.com/user-attachments/assets/9e801d08-fde0-49af-a82d-ce7a081cff7b



## Unit 3: Deep Q-Learning on Space Invaders
Trained a DQN agent on the Atari game Space Invaders with RL Baselines3 Zoo, 1M timesteps.
Trained an agent to play the Atari game Space Invaders from raw pixels.
 
- **Method:** Deep Q-Network (DQN). A convolutional neural network approximates $Q(s,a)$, with an experience replay buffer and a separate target network for stable training.
- **Loss:** TD error between the network and the target network, $y = r + \gamma \max_{a'} Q_{target}(s',a')$, minimized with the Huber (smooth L1) loss.
- **Preprocessing (AtariWrapper):** grayscale, resize to 84x84, frame skip 4, stack of 4 frames, reward clipping.
- **Setup:** `CnnPolicy`, 1M timesteps, replay buffer 100,000, batch_size 32, learning rate 1e-4, target network update every 1,000 steps, epsilon-greedy decaying linearly to 0.01 over the first 10% of training.
- **Packages:** RL Baselines3 Zoo, Stable-Baselines3, PyTorch, Gymnasium, ale-py (Arcade Learning Environment)

- Notebook: [unit3.ipynb](Reinforcement_Learning_courses/notebooks/unit3.ipynb)
- Result: [dqn-SpaceInvadersNoFrameskip-v4](https://huggingface.co/javadian/dqn-SpaceInvadersNoFrameskip-v4)



https://github.com/user-attachments/assets/1132b96f-29d0-4986-8c96-2dd63fca928e



## Unit 4: Policy Gradient (Reinforce) with PyTorch
Implemented the Reinforce algorithm from scratch and tested it on two environments.
 
- **Method:** REINFORCE (Monte Carlo policy gradient), a policy-based method that optimizes the policy directly by gradient ascent, without a value function.
- **Policy gradient:** $\nabla_\theta J(\theta) = \mathbb{E}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\, G_t\right]$, implemented as the loss $-\sum_t \log \pi_\theta(a_t|s_t)\, G_t$
- **Return:** discounted reward-to-go $G_t = r_{t+1} + \gamma G_{t+1}$, computed backwards in one pass and standardized (zero mean, unit variance) for stable training.
- **Setup:** policy network with fully connected layers, ReLU and a softmax output; actions are sampled from a Categorical distribution. Adam optimizer. CartPole: 1 hidden layer of 16, lr 1e-2, 1,000 episodes. Pixelcopter: 2 hidden layers (64, 128), lr 1e-4, 50,000 episodes, gamma 0.99.
- **Packages:** PyTorch, NumPy, Gymnasium, PyGame Learning Environment (Pixelcopter), imageio, huggingface_hub

- Notebook: [unit4.ipynb](Reinforcement_Learning_courses/notebooks/unit4.ipynb)
- Results: [CartPole-v1](Reinforce-CartPole-v1), [Pixelcopter](https://huggingface.co/javadian/PIXELCOPTER_REPO_NAME)

https://github.com/user-attachments/assets/fde23352-2c7a-4b70-be81-6b92e2e0f478


## Unit 5:


- Notebook: [unit4.ipynb](Reinforcement_Learning_courses/notebooks/unit5.ipynb)
- Results: [ppo-SnowballTarget](https://huggingface.co/javadian/ppo-SnowballTarget), [ppo-Pyramids](https://huggingface.co/javadian/ppo-Pyramids)

#### Unity environment
SnowballTarget: https://huggingface.co/spaces/ThomasSimonini/ML-Agents-SnowballTarget

Pyramids: https://huggingface.co/spaces/unity/ML-Agents-Pyramids


## Running the notebooks on Colab (2026)
The original course notebooks pin old package versions that no longer install on Colab's Python 3.13. Changes I made:
 
- Installed current `stable-baselines3`, `gymnasium` and `huggingface_sb3` instead of the course requirements files.
- Replaced `pickle5` with the built-in `pickle`.
- Pinned `gymnasium==1.0.0` for Unit 2, because gymnasium 1.4 removed Taxi-v3.
- Logged in to the Hub with a Colab secret (`HF_TOKEN`) instead of `notebook_login()`.
- Unit 3: pinned `huggingface_sb3<3.0` so `rl_zoo3.push_to_hub` works.
- Replay recording in `huggingface_sb3` fails with Stable-Baselines3 2.9, so I recorded `replay.mp4` in a separate cell and uploaded it with `HfApi().upload_file`.
