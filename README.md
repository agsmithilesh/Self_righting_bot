# Self-Righting Bot

A 2-servo robot trained in MuJoCo using PPO (`stable-baselines3`) to flip itself back upright from any landing pose.

Drop the bot from a random 3D orientation, let it bounce and settle on the ground for a second, and it uses nothing but its two servos and onboard-style IMU readings to rock, push, and right itself—then smoothly relaxes its arms back to neutral once it's standing.

## Demo

<!-- Add your main demo GIF here, e.g. ![self-righting demo](assets/demo.gif) -->

## What the bot actually does

At the start of each episode, the bot spawns at 0.1 m with a completely random 3D rotation (uniform quaternion) and random servo angles, then falls and settles for 1 second under gravity. Depending on how it lands, it could be on its side, tilted, flat on its back, or already upright.

From there, the loop runs at 50 Hz (simulating a microcontroller updating two SG90 servos):

1. **Senses its state** — reads only what a real robot with an IMU and servo feedback would have: accelerometer (scaled by `9.81`), gyroscope, joint angles, joint velocities, and the last command it sent.
2. **Figures out how to flip** — the PPO policy outputs continuous servo targets in `[-1, 1]` to swing its arms and build enough momentum to roll itself upright.
3. **Switches to hold mode** — once it stays upright (`R33 > 0.95`) for 12 consecutive steps, the controller stops running the policy and eases both servos back toward `0` so the bot sits still instead of twitching.
4. **Recovers if knocked over** — if anything tips it past `R33 < 0.7`, control hands right back to the policy to self-right again.

<!-- Optional: add a second GIF here showing bad landing -> flip -> hold mode, or early training vs final policy -->

## How training & evaluation work

The policy is trained with PPO across 8 parallel MuJoCo environments (`n_envs=8`) using `use_sde=True` for smoother exploration over continuous servo actions. Checkpoints are saved automatically to `checkpoints/` as it trains so you can watch how the behavior evolves over time.

The reward function balances four things:
- **Upright alignment (`R33`):** rewards getting the base's up-vector pointed straight up.
- **Rotation rate toward upright:** integrates `R31 * wy - R32 * wx` across physics substeps to give immediate feedback when the bot is rotating the right way.
- **Settled bonus:** extra reward when it's upright (`R33 > 0.95`) and not wobbling (`w_mag < 0.5`).
- **Action smoothness:** a small penalty on squared command changes so the servos don't jitter.

To see if the policy is actually learning rather than just getting lucky on landing, `baseline_eval.py` runs 1,000 random-action drops and counts how many *bad landings* (`R33 < 0.5`) end upright (`R33 > 0.9`). `eval.py` runs the exact same 1,000-drop test on the latest trained checkpoint so you can compare the two numbers directly.

## Files

- `agent.py` - the Gymnasium/MuJoCo environment (`SelfRightingEnv`)
- `train.py` - trains the PPO agent across 8 parallel envs and saves checkpoints
- `watch.py` - opens the MuJoCo viewer to watch a saved policy (defaults to the newest checkpoint)
- `eval.py` - evaluates the latest checkpoint over 1,000 random drops
- `baseline_eval.py` - evaluates random actions over 1,000 drops as a baseline
- `main.xml` - the MuJoCo robot model
- `meshes/` - `.stl`/`.obj` files referenced by `main.xml` (if any)

## Setup

```bash
pip install -r requirements.txt