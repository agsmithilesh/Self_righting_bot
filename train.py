from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from agent import SelfRightingEnv

env = make_vec_env(SelfRightingEnv, n_envs=8)

# save_freq is per call across all 8 parallel envs (~50 episodes per env)
checkpoint = CheckpointCallback(save_freq=6_250 // 8, save_path="checkpoints", name_prefix="ppo")

model = PPO(
    "MlpPolicy",
    env,
    use_sde=True,
    learning_rate=3e-4,
    target_kl=0.02,
    verbose=1,
)
model.learn(total_timesteps=1_000_000, callback=checkpoint)
model.save("ppo_self_righting")