import glob
import os
from stable_baselines3 import PPO
from agent import SelfRightingEnv

latest = max(glob.glob("checkpoints/*.zip"), key=os.path.getmtime)
print("evaluating:", latest)
model = PPO.load(latest)
env = SelfRightingEnv()

N = 1000
down, recovered, ended_up = 0, 0, 0
for i in range(N):
    obs, _ = env.reset()
    start = env.data.xmat[env.base_id][8]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    end = env.data.xmat[env.base_id][8]

    if end > 0.9:
        ended_up += 1
    if start < 0.5:
        down += 1
        if end > 0.9:
            recovered += 1
    q = env.data.qpos[env.joint_qpos_adr]

print(f"\nended upright: {ended_up}/{N}")
print(f"bad landings: {down}, recovered: {recovered}"
      + (f"  ({100 * recovered / down:.0f}%)" if down else ""))