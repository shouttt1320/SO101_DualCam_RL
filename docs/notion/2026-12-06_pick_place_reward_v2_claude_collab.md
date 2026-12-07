# SO-101 Pick-and-Place Reward v2 개선 및 PPO 학습 결과 보고서

작성일: 2026-12-06
대상 환경: `envs/so101_pick_place_env.py` (`SO101PickPlaceEnv`, MuJoCo 듀얼캠 32-dim)
학습 스크립트: `scripts/06_train_pick_place_ppo.py`
협업 방식: Antigravity(오케스트레이터·검수·학습·평가) + Claude Code 터미널 워커(`term_389ba3df-d2fd-4c33-b178-765562b207b6`, Orca orchestration `run_9fd141b1a463` / `task_69232e75fa01`)

---

## 1. 협업 및 작업 흐름 개요

1. 기준 코드 및 모델 백업(`envs/so101_pick_place_env.py`, `scripts/06_train_pick_place_ppo.py`, `logs/ppo_pick_place/best_model_v1_baseline.zip`).
2. 열려 있던 로컬 Claude Code 터미널(`term_389ba3df-d2fd-4c33-b178-765562b207b6`)에 현재 환경, 목표, 보상함수 v1 수식 및 `seed=0..19` 실패 분석을 전달해 보상함수·학습 설정 개선 요청.
3. Claude Code의 Reward v2 변경안(`docs/reward_v2_change_log.md`) 코드 검수 및 하강 보상 래칫(`_min_release_z`) 보완 적용.
4. 환경/보상 검증 스크립트(`04_test_pick_place_obs.py`, `05_test_pick_place_rewards.py`) 통과 확인 후 1,000,000스텝 PPO 이어서 학습(`PPO_22`) 실행.
5. 동일 시드 벤치마크(`seed=0..19`, `seed=100..109`, 공식 `07_eval_pick_place.py` `seed=123`)로 전/후 정량 비교 및 시연 영상 기록(`logs/eval_pick_place.mp4`).

---

## 2. 기존(v1) 베이스라인 문제 진단

`best_model_v1_baseline.zip` (`PPO_20` 1M + `PPO_21` 500k, `curriculum_grasp_prob=0.0`) 평가 결과:
- `seed=0..19` (20 에피소드): **8/20 (40.0%)** 성공, 평균 최대 도달 단계 `4.05`, 성공 시 평균 길이 `100.1`스텝(범위 `59~225`).
- 실패 12건의 세부 분포:
  - `S1_no_grasp`: 0건 (20/20 모두 바닥 파지 성공)
  - `S2_no_lift`: 2건
  - `S3_transport_drop_or_stall`: 3건
  - `S4_hover_high` (`cube_z > 0.08m` 상공 정체): **6건 (전체 실패의 50%)**
  - `S4_drop_miss_or_stuck`: 1건
- 근본 원인:
  1. `Stage 4` 진입 조건(`cube_in_box_xy`)에 높이 제한이 없어, `z = 0.196~0.260m` 상공에서 `Stage 4`로 진입하자마자 `Stage 3`의 `z = 0.08m` 3D 목표 유인력이 사라지고 상공에 정체함(실패 7건은 `0.172m` 이하로 내려오지 않음).
  2. v1의 `Stage 4` 최대 스텝 보상(`1.88/step`)이 성공 보너스 시간 가중치(`0.3/step`)보다 커서 비할인 기준(`gamma=1.0`)으로 1스텝 지연 시 `+1.58` 이득이 발생하는 hover-proof 허점 존재.
  3. 후반 학습에서 `lr=3e-4` 고정 및 KL 제한 부재로 `PPO_21` 평가 성공률이 `80% -> 40%`로 진동.

---

## 3. Reward v2 설계 및 검수 보완 내역

### 3.1 Claude Code 개선 사항 (`docs/reward_v2_change_log.md`)
1. **`Stage 4` z-게이트 도입 (`envs/so101_pick_place_env.py`):**
   - `over_box_low = bool(cube_in_box_xy and cube_z <= RELEASE_Z)` (`RELEASE_Z = 0.10m`)로 제한해 높은 상공에서는 `Stage 3`(`TRANSPORT_GOAL_Z = 0.08m`)가 계속 하강을 유도하도록 변경.
   - `over_box_low` 마일스톤(`+25.0`)도 동일하게 z-게이트 조건으로 이동.
2. **엄격한 단조 계층 및 Hover-proof 보상 설계:**
   - 스테이지별 비진행 스텝 보상(파지 유지 `a5 < 0` 기준):
     - `Stage 1 <= 0.28 < Stage 2 [0.40, 0.70] < Stage 3 [0.75, 1.32] < Stage 4 [1.35, 2.35]`
   - `Stage 5` 성공 보너스를 `420 + 0.3 * R`에서 `300.0 + 2.60 * R` (`R = max_episode_steps - step_count`)로 변경:
     - 최대 `Stage 4` 보상(`2.35`) 기준 1스텝 지연 시 `gamma=1.0`에서 `-0.25`, `gamma=0.99`에서 `-3.25` 이하 손해.
     - 무한 할인 정체 상한 `2.35 / 0.01 = 235 < 300.0` (최소 성공 보너스).
   - `Stage 3`에 근접 가우시안 강화(`0.30*exp(-4d) + 0.25*exp(-15d)`), `Stage 2` 상승 비율 상향(`0.30 * clip((z-0.015)/0.030, 0, 1)`).
3. **단발성 드롭 패널티(`r_drop = -10.0`):**
   - `Stage 3` 이송 이력(`_carry_armed = True`) 후 상자 XY 밖 바닥(`cube_z < 0.025m`)에 놓치면 1회 `-10.0` 감점(재파지 후 재이송 시 재무장).
4. **학습 안정화 (`scripts/06_train_pick_place_ppo.py`):**
   - 선형 학습률 감쇠(`--lr 3e-4` -> `--lr_final 3e-5`, `--resume` 시 `custom_objects`로 함께 적용).
   - `target_kl = 0.03` 조기 중단 및 `EvalCallback` `n_eval_episodes = 20` 상향.

### 3.2 검수 단계 추가 보완 (`envs/so101_pick_place_env.py`)
- **발견한 허점:** Claude가 추가한 `d_desc_prog = clip(_prev_release_z - release_z, -0.08, 0.08)`는 `_prev_release_z`가 에피소드 전체에서 매 스텝 갱신되어, `Stage 4(z=0.02)`와 `Stage 3(z=0.11)` 경계를 상하 왕복할 경우 상승 패널티 없이 하강 보상만 반복 수령할 가능성이 있었음.
- **수정 적용:** `_prev_release_z`를 에피소드 내 최저 도달 높이 래칫(`_min_release_z`, 초기값 `RELEASE_Z = 0.10`)으로 교체해 최초 일방향 하강(`clip(_min_release_z - new_min_z, 0.0, 0.08)`)에만 1회성 하강 진행 보상을 지급하도록 변경.

---

## 4. 검증 및 학습 실행 명령

```bash
# 1. 환경 및 보상함수 단위 검증
.venv/bin/python scripts/04_test_pick_place_obs.py
.venv/bin/python scripts/05_test_pick_place_rewards.py

# 2. v1 베이스라인 백업 후 1,000,000스텝 이어서 학습 (PPO_22)
cp logs/ppo_pick_place/best_model.zip logs/ppo_pick_place/best_model_v1_baseline.zip
.venv/bin/python scripts/06_train_pick_place_ppo.py \
  --resume logs/ppo_pick_place/best_model_v1_baseline.zip \
  --timesteps 1000000 \
  --n_envs 8 \
  --eval_episodes 20

# 3. 공식 평가 및 시연 영상 녹화
.venv/bin/python scripts/07_eval_pick_place.py --headless --episodes 10 --record_video logs/eval_pick_place.mp4
```

- `04_test_pick_place_obs.py`: 통과 (`[SUCCESS] Physical grasp & lift verified!`)
- `05_test_pick_place_rewards.py`: 통과 (`Stage 1 +0.060`, `Stage 3 +0.805`, `Stage 4 +27.651`, `Stage 5 +918.770`, `terminated=True`)
- `PPO_22` 학습 소요 시간: `462.8s` (`2161 steps/sec`), 최종 `rollout/success_rate = 0.69`, `std = 0.474`, `explained_variance = 0.916`.

---

## 5. 전/후 정량 비교 결과 (`curriculum_grasp_prob = 0.0`, 바닥 시작)

| 평가 항목 | v1 베이스라인 (`best_model_v1_baseline.zip`) | v2 개선 후 (`best_model.zip`, `PPO_22`) | 변화 |
|---|---|---|---|
| `EvalCallback` 최고 성공률 | `80.0%` (`n_eval=10`, 420k) | **`100.0%` (20/20)** (`n_eval=20`, 520k·760k·820k) | `+20.0%p` |
| `EvalCallback` 최종 스텝 성공률 | `40.0%` (`n_eval=10`, 500k) | **`95.0%` (19/20)** (`n_eval=20`, 1000k) | `+55.0%p` |
| `EvalCallback` 최고 평균 보상 | `494.2` | `850.43` (520k, 스케일 변경 포함) | — |
| `seed=0..19` (20 에피소드) | `8/20 (40.0%)`, 평균 단계 `4.05`, `100.1`스텝 | **`18/20 (90.0%)`**, 평균 단계 `4.80`, `90.6`스텝 (`61~211`) | **`+50.0%p`** |
| `seed=0..19` `S4_hover_high` 실패 | `6건` (실패의 50%) | **`0건`** (완전 해소) | **`-6건`** |
| `seed=0..19` `S2_no_lift` / `S4_drop_miss` | `2건` / `1건` | **`0건`** / **`0건`** | **`-3건`** |
| `seed=0..19` `S3_transport_drop_or_stall` | `3건` | `2건` | `-1건` |
| `seed=100..109` (10 에피소드) | `8/10 (80.0%)` | `8/10 (80.0%)`, 평균 `73.9`스텝 (`63~84`, `final_model`은 `9/10`) | 속도 단축 |
| `07_eval_pick_place.py` (`seed=123`, 10 eps) | `5/10 (50.0%)`, 평균 단계 `4.20` | **`9/10 (90.0%)`**, 평균 단계 `4.80`, 성공 `60~71`스텝 | **`+40.0%p`** |

- 공식 시연 영상: `logs/eval_pick_place.mp4` (`977` 프레임, `Ep 1~6, 8~10` 성공, `Ep 7` `max_stage=3` 실패 1건).
- 참고: `final_model.zip`은 `seed=0..19`에서 `16/20 (80.0%, avg_steps=71.1)`, `seed=100..109`에서 `9/10 (90.0%, avg_steps=74.7)`을 기록했으며, 종합 안정성이 더 높은 `best_model.zip`을 기본 평가 모델로 채택함.

---

## 6. 다음 단계

1. 남은 소수 실패(`S3_transport_drop_or_stall` 1~2건) 원인(초기 큐브 위치별 이송 경로 이탈/낙하) 점검 및 필요 시 시드 확장(50~100 에피소드) 검증.
2. 실기(`RobotArm_SimtoReal`) 적용을 위한 Domain Randomization(양안 카메라 픽셀 노이즈·미검출 드롭아웃, 큐브 마찰/질량·제어 지연 랜덤화) 도입.
