"""
Self-righting bot: Gymnasium environment

Run this file directly to test with random actions + the viewer:
    python self_righting_env.py
"""
import time
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class SelfRightingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    # ------------------------------------------------------------------
    # Settings (change these to match your XML)
    # ------------------------------------------------------------------
    XML_PATH = "main.xml"
    BASE_BODY = "bot_base"
    JOINTS = ["sg90_servo_Revolute-3", "sg90_servo_Revolute-6"]

    FRAME_SKIP = 20          # physics steps per policy step
    EPISODE_SECONDS = 5.0    # max episode length (sim time)
    DROP_HEIGHT = 0.1        # m, base starts this high at reset

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # --- Load the model ---------------------------------------------
        self.model = mujoco.MjModel.from_xml_path(self.XML_PATH)
        self.data = mujoco.MjData(self.model)

        # --- Timing ---------------------------------------------------------
        # Default timestep is 0.002 s (500 Hz); policy acts at 50 Hz
        self.dt = self.model.opt.timestep * self.FRAME_SKIP
        self.max_steps = int(self.EPISODE_SECONDS / self.dt)

        # --- Useful IDs / addresses -----------------------------------------
        self.base_id = self.model.body(self.BASE_BODY).id
        self.joint_qpos_adr = [self.model.joint(j).qposadr[0] for j in self.JOINTS]
        self.joint_qvel_adr = [self.model.joint(j).dofadr[0] for j in self.JOINTS]

        # --- Action space ---------------------------------------------------
        n_act = self.model.nu
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # --- Observation space ----------------------------------------------
        self.prev_action = np.zeros(n_act, dtype=np.float32)
        mujoco.mj_forward(self.model, self.data)
        obs_dim = self._get_obs().shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self.step_count = 0
        self.viewer = None

    # ======================================================================
    # Gymnasium API
    # ======================================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Free joint state: qpos[0:7] = [x, y, z, qw, qx, qy, qz]
        self.data.qpos[0:3] = [0.0, 0.0, self.DROP_HEIGHT]
        self.data.qpos[3:7] = self._random_orientation()

        # Random starting servo angles (within their ranges)
        for adr, j in zip(self.joint_qpos_adr, self.JOINTS):
            lo, hi = self.model.joint(j).range
            self.data.qpos[adr] = self.np_random.uniform(lo, hi)

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.data.qpos[self.joint_qpos_adr]

        # Let it fall and settle for 1 s so episodes start at rest
        settle_steps = int(1.0 / self.model.opt.timestep)
        for _ in range(settle_steps // self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data, nstep=self.FRAME_SKIP)
            if self.render_mode == "human":
                self.render()
                time.sleep(self.dt)

        self.mode = "policy"
        self.upright_steps = 0
        self.hold_action = np.zeros(self.model.nu, dtype=np.float32)

        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        R33 = self.data.xmat[self.base_id][8]
        if self.mode == "policy":
            self.upright_steps = self.upright_steps + 1 if R33 > 0.95 else 0
            if self.upright_steps >= 12:
                self.mode = "hold"
                self.hold_action = action.copy()
        else:
            # Ease servos back to 0 once upright; hand back control if tipped
            self.hold_action = 0.85 * self.hold_action
            action = self.hold_action
            if R33 < 0.7:
                self.mode = "policy"
                self.upright_steps = 0

        self.data.ctrl[:] = self.ctrl_low + (action + 1.0) / 2.0 * (self.ctrl_high - self.ctrl_low)

        self.r_rotate_sum = 0.0
        for _ in range(self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
            R = self.data.xmat[self.base_id]
            w = self.data.sensor("gyro").data
            rate = R[6] * w[1] - R[7] * w[0]  # R31*wy - R32*wx
            self.r_rotate_sum += rate * self.model.opt.timestep

        self.step_count += 1
        obs = self._get_obs()
        reward = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        self.prev_action = action
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, {}

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    # ======================================================================
    # Environment logic
    # ======================================================================
    def _random_orientation(self):
        numb = self.np_random.normal(size=4)
        mod = 0
        for i in numb:
            mod += i**2
        mod = abs(mod**0.5)
        for k in range(4):
            numb[k] = numb[k] / mod
        return numb

    def _get_obs(self):
        accel = self.data.sensor("accel").data / 9.81
        gyro = self.data.sensor("gyro").data
        angles = self.data.qpos[self.joint_qpos_adr]
        speeds = self.data.qvel[self.joint_qvel_adr]

        obs = np.concatenate([accel, gyro, angles, speeds, self.prev_action]).astype(np.float32)
        return obs

    def _compute_reward(self, action):
        R = self.data.xmat[self.base_id]
        R33 = R[8]
        wx = self.data.sensordata[3]
        wy = self.data.sensordata[4]
        w1 = 1
        w2 = 50
        w3 = 1
        w4 = 0.02

        r_upright = R33
        r_rotate = self.r_rotate_sum

        r_bonus = 0.0
        w_mag = np.sqrt(wx**2 + wy**2)
        if R33 > 0.95 and w_mag < 0.5:
            r_bonus = 1

        diff = action - self.prev_action
        r_smooth = np.sum(diff**2)

        reward = w1 * r_upright + w2 * r_rotate + w3 * r_bonus - w4 * r_smooth
        return float(reward)

    def _is_terminated(self):
        if np.isnan(self.data.qpos).any():
            return True
        return False


# ==========================================================================
# Quick test: random actions with the viewer
# ==========================================================================
if __name__ == "__main__":
    import time

    env = SelfRightingEnv(render_mode="human")
    obs, _ = env.reset(seed=0)
    print("obs shape:", obs.shape, "| actions:", env.action_space.shape,
          "| policy dt:", env.dt, "s | max steps:", env.max_steps)

    for episode in range(3):
        obs, _ = env.reset()
        total = 0.0
        for t in range(env.max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            time.sleep(env.dt)
            if terminated or truncated:
                break
        print(f"episode {episode}: return = {total:.2f}, steps = {t + 1}")

    env.close()