import glob
import os
import sys
import time

from stable_baselines3 import PPO
from agent import SelfRightingEnv

# Use CLI path if provided, otherwise grab the latest checkpoint
if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = max(glob.glob("checkpoints/*.zip"), key=os.path.getmtime)
print("watching:", path)

model = PPO.load(path)
env = SelfRightingEnv(render_mode="human")

N_EPISODES = 10
for episode in range(N_EPISODES):
    obs, _ = env.reset()
    start = env.data.xmat[env.base_id][8]  # R33 after settling (1 = upright, -1 = inverted)

    done = False
    upright_steps = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        time.sleep(env.dt)

        if env.data.xmat[env.base_id][8] > 0.95:
            upright_steps += 1
        else:
            upright_steps = 0
        if upright_steps >= 25:
            break

        done = terminated or truncated