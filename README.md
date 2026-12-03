# Reinforcement_Learning
Deep Reinforcement Learning course from Hugging Face 🤗

https://huggingface.co/learn/deep-rl-course/en/unit0/introduction

My notebooks for the hands-on part of each unit. Every trained agent is pushed to the Hugging Face Hub, where its model card shows the evaluation result and a replay video.

## Unit 1: PPO on LunarLander
Trained a PPO agent with Stable-Baselines3 to land the lunar lander on the landing pad.

- Notebook: [unit1.ipynb](unit1.ipynb)
- Result: [javadian/ppo-LunarLander-v3](https://huggingface.co/javadian/ppo-LunarLander-v3)
- Video: [replay.mp4](https://huggingface.co/javadian/ppo-LunarLander-v3/resolve/main/replay.mp4)

VIDEO_UNIT1_LUNARLANDER


https://github.com/user-attachments/assets/f9e76543-8ea8-4efe-b96c-979843de46f6


Trained on LunarLander-v3, since gymnasium 1.x removed LunarLander-v2.

## Unit 2: Q-Learning on FrozenLake and Taxi
Implemented tabular Q-Learning from scratch with NumPy.

- Notebook: [unit2.ipynb](unit2.ipynb)
- Results: [FrozenLake-v1 4x4 no slippery](https://huggingface.co/xxx/q-FrozenLake-v1-4x4-noSlippery), [Taxi-v3](https://huggingface.co/xxx/q-Taxi-v3)
- Videos: [FrozenLake](https://huggingface.co/xxx/q-FrozenLake-v1-4x4-noSlippery/resolve/main/replay.mp4), [Taxi](https://huggingface.co/xxx/q-Taxi-v3/resolve/main/replay.mp4)

## Unit 3: Deep Q-Learning on Space Invaders
Trained a DQN agent on the Atari game Space Invaders with RL Baselines3 Zoo, 1M timesteps.

- Notebook: [unit3.ipynb](unit3.ipynb)
- Result: [xxx/dqn-SpaceInvadersNoFrameskip-v4](https://huggingface.co/xxx/dqn-SpaceInvadersNoFrameskip-v4)
- Video: [replay.mp4](https://huggingface.co/xxx/dqn-SpaceInvadersNoFrameskip-v4/resolve/main/replay.mp4)

## Unit 4: Policy Gradient (Reinforce) with PyTorch
Implemented the Reinforce algorithm from scratch in PyTorch.

- Notebook: [unit4.ipynb](unit4.ipynb)
- Results: [CartPole-v1](https://huggingface.co/xxx/Reinforce-CartPole-v1), [Pixelcopter](https://huggingface.co/xxx/PIXELCOPTER_REPO_NAME)
- Videos: [CartPole](https://huggingface.co/xxx/Reinforce-CartPole-v1/resolve/main/replay.mp4), [Pixelcopter](https://huggingface.co/xxx/PIXELCOPTER_REPO_NAME/resolve/main/replay.mp4)

## Running the notebooks on Colab (2026)
The original course notebooks pin old package versions that no longer install on Colab's Python 3.13. Changes I made:

- Installed current `stable-baselines3`, `gymnasium` and `huggingface_sb3` instead of the course requirements files.
- Replaced `pickle5` with the built-in `pickle`.
- Pinned `gymnasium==1.0.0` for Unit 2, because gymnasium 1.4 removed Taxi-v3.
- Logged in to the Hub with a Colab secret (`HF_TOKEN`) instead of `notebook_login()`.
- Unit 3: pinned `huggingface_sb3<3.0` so `rl_zoo3.push_to_hub` works.
- Replay recording in `huggingface_sb3` fails with Stable-Baselines3 2.9, so I recorded `replay.mp4` in a separate cell and uploaded it with `HfApi().upload_file`.
