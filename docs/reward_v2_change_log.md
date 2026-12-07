# Pick-and-Place Reward v2: z-gated release window (2026-12-06)

Orca task `task_69232e75fa01`. No PPO training run; verification scripts plus inference-only diagnostics of the baseline model.

## 1. Root cause (measured with `logs/ppo_pick_place/best_model.zip`, seeds 0..19, deterministic)
- 9/20 episodes enter Stage 4 **while grasped at cube_z = 0.196–0.260 m** (seeds 0,2,3,5,6,7,13,15,16,18). In the 7 failures among them (0,2,6,13,15,16,18) the grasped cube never goes below 0.172 m in Stage 4 (65–194 Stage 4 steps).
- Cause: `cube_in_box_xy` ignores z, so Stage 4 takes over at any height. The Stage 3 3D pull toward z=0.08 m disappears. Stage 4's descent term `0.45*(1-|z-0.02|/0.35)` has a slope of only 1.29/m (about 0.03 per 2.5 cm step), and opening high risks dropping the cube outside the box.
- Hover-proof gap in v1: Stage 4 can pay up to 0.90+0.45+0.35+0.18 = 1.88 per step, but the success bonus grows only 0.3 per remaining step. Undiscounted, delaying success by one step **gains** +1.58, so hovering in Stage 4 beats terminating under γ=1.

## 2. Changes in `envs/so101_pick_place_env.py` (`_compute_reward`, `reset`, `__init__`)
| Item | v1 (before) | v2 (after) |
|---|---|---|
| Stage 4 gate | `cube_in_box_xy` | `cube_in_box_xy and cube_z <= RELEASE_Z (0.10)` (box walls top at 0.032) |
| Stage 4 reward | `0.90 + 0.45*max(0,1-|z-0.02|/0.35) + 0.35*grip ± 0.18` | `1.50 + 0.40*clip((0.10-z)/0.083,0,1) + 25*clip(prev_zc - zc, ±0.08) + 0.30*grip ± 0.15`, with `zc = min(cube_z, 0.10)` |
| Stage 3 reward | `0.50 + 40Δd + 0.45e^{-6d} + 0.02vis + hold` | `0.65 + 40Δd + 0.30e^{-4d} + 0.25e^{-15d} + 0.02vis + hold` (goal still `[box_x, box_y, 0.08]`) |
| Stage 2 reward | `0.24 + 35Δz + 0.22*clip((z-0.015)/0.035) + hold` | `0.30 + 35Δz + 0.30*clip((z-0.015)/0.030) + hold` |
| Stage 1 | unchanged | unchanged |
| Success | `420 + 0.3*R` | `300 + 2.6*R` (R = remaining steps) |
| Over-box milestone +25 | on `cube_in_box_xy` | on the z-gated condition (`over_box_low`) |
| Drop penalty | none | one-shot `-10` when the cube was carried in Stage 3, is now not grasped, not over box XY, and lies on the table (`cube_z < 0.025`). Re-armed only by a new Stage 3 carry |
| Penalties `r_smooth`, `r_table` (`col_wrist` only), `r_effort` | — | unchanged (`_robot_table_gids = {wrist}` kept) |

Observation (32-dim) and `step()` are unchanged. `reward_info` gains `r_drop`.

### Monotonicity (per-step stage levels, holding action a5<0, progress terms excluded)
S1 ≤ 0.28 < S2 ∈ [0.40, 0.70] < S3 ∈ [0.75, 1.32] < S4 ∈ [1.35, 2.35]

### Hover-proof argument
Delaying success by one step while collecting the maximum Stage 4 reward r4 = 2.35:
Δ = r4 + γ(B + c(R−1)) − (B + cR) = r4 − γc − (1−γ)(B + cR), with B = 300 and c = 2.6.
- γ=1: Δ = 2.35 − 2.6 = −0.25 < 0 for every R. (v1: +1.58)
- γ=0.99: Δ ≤ 2.35 − 2.574 − 3.0 = −3.25 < 0. Infinite discounted hover = 2.35/0.01 = 235 < 300, the minimum success bonus.
- Progress terms telescope. Under γ, oscillation can leak at most (1−γ)·25·0.08 = 0.02 per step, which keeps the margin. The descent potential is clamped at z=0.10, so releasing high cannot farm it. A cube released above 0.10 m falls through Stage 1, losing reward. Releasing over the box never triggers the drop penalty.

## 3. Changes in `scripts/06_train_pick_place_ppo.py`
- `learning_rate`: constant 3e-4 → linear 3e-4 → 3e-5 (`--lr`, `--lr_final`). It also applies on `--resume` through `custom_objects`.
- `target_kl=0.03` (`--target_kl`, ≤0 disables): early-stops destructive updates (addresses the 80% → 40% late oscillation in PPO_21).
- `EvalCallback n_eval_episodes`: 10 → 20 (`--eval_episodes`), giving a less noisy `best_model` selection.
- Network, n_steps, batch, gamma, ent_coef and the curriculum are unchanged.

## 4. Verification
Baseline policy replayed under v2 (seeds 0,2,6,13,15,16,18 = hover failures): all high-grasped-over-box steps are now **Stage 3** (mean r_stage 0.888–0.943). Their returns are 143–241, against 862–875 for successful seeds 1, 4 and 10.
Targeted check: a lifted cube dropped outside the box → `r_drop = -10` once, then Stage 1.
Resume check: `PPO.load(best_model, custom_objects=...)` → lr(start) = 3.00e-04, lr(end) = 3.00e-05, target_kl = 0.03.

`.venv/bin/python scripts/04_test_pick_place_obs.py`
```
[1/3] Running SB3 check_env...
[OK] check_env passed.
[2/3] Running 50 random steps...
[OK] Random rollout ok | obs_shape=(32,) | dist_pinch_cube=0.273m | dist_cube_box=0.280m
[3/3] Testing physical grasp & lift contact detection...
  - Before close : is_grasped=True, gripper_err=-0.0000rad, cube_z=0.1769m
  - After close  : is_grasped=True (fixed=True, moving=True), gripper_err=-0.1077rad, cube_z=0.1663m
  - After lift   : is_grasped=True, gripper_err=-0.0521rad, cube_z=0.2033m (pinch_z=0.2106m)
[SUCCESS] Physical grasp & lift verified!
```
`.venv/bin/python scripts/05_test_pick_place_rewards.py`
```
[1/2] Running SB3 check_env...
[OK] check_env passed.
[2/2] Verifying 4-Stage Reward Progression...
  Stage 1 (Pre-Grasp)  : stage=1, r_total=+0.060, dist_pinch=0.199m, grasped=False
  Stage 2 (Grasp&Lift) : stage=1, r_total=-0.433, cube_z=0.038m, grasped=False
  Stage 3 (Transport)  : stage=3, r_total=+0.805, cube_z=0.168m, dist_box=0.265m
  Stage 4 (Over Box)   : stage=4, r_total=+27.651, cube_z=0.063m, in_box=False
  Stage 5 (SUCCESS!)   : stage=5, r_total=+918.770, terminated=True, in_box=True, grasped=False
[SUCCESS] All staged reward checks passed!
```
(v1 for comparison: Stage 3 +0.640, Stage 4 +26.384, Stage 5 +491.370. The "Stage 2" line printing stage=1/grasped=False is a pre-existing test-setup quirk, identical in v1. The script does not assert on it.)

## 5. Recommended training
Resume from the baseline. It grasps in 20/20 episodes and Stage 1 is unchanged, so only the S3/S4 behaviour and value scale must re-adapt. **Back up first, because EvalCallback overwrites `best_model.zip`:**
```
cp logs/ppo_pick_place/best_model.zip logs/ppo_pick_place/best_model_v1_baseline.zip
.venv/bin/python scripts/06_train_pick_place_ppo.py --resume logs/ppo_pick_place/best_model_v1_baseline.zip --timesteps 1000000 --n_envs 8
```
Expect a value-loss transient early on, because returns rescale (success about 860 against about 490 in v1). If the resumed run does not beat 80% by 600k, run a fresh 1.5M-step control with the same command minus `--resume`.
Evaluation is unchanged: `07_eval_pick_place.py --headless --episodes 10` and seeds 0..19.
