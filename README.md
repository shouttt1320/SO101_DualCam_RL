# SO-101 Dual-Cam Reinforcement Learning (MuJoCo PPO)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0-005571?logo=python&logoColor=white)](https://mujoco.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-2E8B57)](https://gymnasium.farama.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PPO%20(SB3)-EE4C2C?logo=pytorch&logoColor=white)](https://stable-baselines3.readthedocs.io/)
[![Robot](https://img.shields.io/badge/Robot-SO--101%206--DOF%20Dual--Cam-0081FB)](https://github.com/shouttt1320/DualCamSO101_Sim_to_real_Project)

손목 양안 스테레오 카메라가 장착된 6-DOF **SO-101 로봇 암**을 대상으로, **MuJoCo + Gymnasium + PPO(Stable-Baselines3)** 기반의 능동 스테레오 추적(Stereo Intercept) 및 **Pick-and-Place 강화학습 파이프라인**을 구현한 프로젝트입니다.

<p align="center">
  <img src="docs/media/eval_pick_place_demo.gif" alt="SO-101 Dual-Cam Pick-and-Place PPO Evaluation Demo" width="720"/>
  <br/>
  <em>SO-101 Dual-Cam Pick-and-Place PPO (Reward v2) 평가 시연 — Overview / Left Wrist / Right Wrist</em>
</p>

---

## 핵심 성과 (Reward v2 개선: 성공률 40% → 90%)

초기 베이스라인(`v1`)은 바닥 파지(Grasp)를 20/20 성공했으나, **상자 상공(`z > 0.08m`)에서 내려오지 않고 정체하는 `S4_hover_high` 현상**이 전체 실패의 50%(6/12건)를 차지하며 성공률이 `40%`에 머물렀습니다.

### 문제 원인 및 Reward v2 해결 설계
1. **Stage 4 z-게이트 도입 (`RELEASE_Z = 0.10m`)**
   - 기존 `cube_in_box_xy` 조건에 `cube_z <= 0.10m` 게이트를 추가해 상공에서는 `Stage 3`(`TRANSPORT_GOAL_Z = 0.08m`)의 3D 하강 유인력이 계속 작동하도록 수정했습니다.
2. **Hover-Proof 단조 보상 계층 재설계**
   - 스테이지별 비진행 스텝 보상 상한을 엄격히 단조화(`Stage 1 <= 0.28 < Stage 2 [0.40, 0.70] < Stage 3 [0.75, 1.32] < Stage 4 [1.35, 2.35]`)하고, 성공 보상을 `300.0 + 2.60 * remaining_steps`로 재설계해 비할인(`gamma=1.0`)·할인(`gamma=0.99`) 조건 모두에서 1스텝 대기 시 손해가 발생하도록 차단했습니다.
3. **일방향 하강 래칫(`_min_release_z`) & 단발성 드롭 패널티(`-10.0`)**
   - 에피소드 내 최저 도달 높이 래칫을 도입해 경계 상하 왕복을 통한 보상 파밍을 차단하고, 이송 중 상자 외부 바닥 낙하 시 단발성 패널티를 부과했습니다.
4. **학습 안정화**
   - 선형 학습률 감쇠(`3e-4 → 3e-5`), `target_kl = 0.03` 조기 중단, `EvalCallback(n=20)`으로 후반 정책 진동을 억제했습니다.

### 전/후 정량 비교 (`curriculum_grasp_prob = 0.0`, 바닥 시작)

| 평가 기준 | v1 베이스라인 | **v2 개선 후 (`PPO_22`)** | 변화 |
| :--- | :---: | :---: | :---: |
| `EvalCallback` 최고 성공률 | `80.0%` (`n=10`) | **`100.0%` (20/20)** (`n=20`, 520k·760k·820k) | **+20.0%p** |
| `EvalCallback` 최종 성공률 | `40.0%` (`n=10`, 500k) | **`95.0%` (19/20)** (`n=20`, 1M) | **+55.0%p** |
| 독립 평가 (`seed=0..19`, 20 eps) | `8/20 (40.0%)` | **`18/20 (90.0%)`** | **+50.0%p** |
| `S4_hover_high` 상공 정체 실패 | `6건` (실패의 50%) | **`0건` (완전 해소)** | **-6건** |
| 공식 평가 `07_eval_pick_place.py` (`seed=123`, 10 eps) | `5/10 (50.0%)` | **`9/10 (90.0%)`** | **+40.0%p** |

---

## 환경 및 프로젝트 구조

- **Task 1 — Active Stereo Moving Target Intercept (`envs/so101_stereo_intercept_env.py`)**: 28-dim 스테레오 시차(disparity)·시야 플래그·관절 상태 기반 동적 표적 추적 환경
- **Task 2 — Dual-Cam Pick-and-Place (`envs/so101_pick_place_env.py`)**: Sim-to-Real 호환 32-dim 관측(관절 상태 + 좌/우 손목 카메라 큐브·상자 투영 특징) + MuJoCo 물리 접촉 기반 파지 판정(`col_fixed_jaw` & `col_moving_jaw`) + 6-DOF 관절 델타 제어(`max_delta_rad = 0.07`)

```text
.
├── assets/
│   └── so101_dual_cam_scene.xml        # SO-101 6-DOF + 양안 손목 카메라 MuJoCo 씬
├── envs/
│   ├── so101_stereo_intercept_env.py   # Task 1: 능동 스테레오 추적 환경 (28-dim)
│   └── so101_pick_place_env.py         # Task 2: Pick-and-Place 환경 (32-dim, Reward v2)
├── scripts/
│   ├── 00_build_mujoco_xml.py          # 로봇 메시 기반 MuJoCo XML 생성
│   ├── 01_verify_mujoco_scene.py       # 씬·카메라·조인트 검증
│   ├── 02_train_ppo.py                 # Task 1 PPO 학습
│   ├── 03_eval_viewer.py               # Task 1 평가 및 시각화
│   ├── 04_test_pick_place_obs.py       # Task 2 관측/물리 파지 단위 테스트
│   ├── 05_test_pick_place_rewards.py   # Task 2 보상 계층/종료 조건 단위 테스트
│   ├── 06_train_pick_place_ppo.py      # Task 2 PPO 학습 (Linear LR Decay, target_kl)
│   └── 07_eval_pick_place.py           # Task 2 공식 평가 및 영상 녹화
└── docs/
    ├── CAREER_HIGHLIGHTS.md            # 핵심 실험 성과 요약
    ├── reward_v2_change_log.md         # Reward v2 설계 변경 이력
    ├── media/eval_pick_place_demo.gif  # 평가 시연 GIF
    └── notion/                         # 상세 실험 보고서 및 트러블슈팅 가이드
```

---

## 실행 방법

```bash
# 1. 환경 및 보상함수 단위 테스트
python scripts/04_test_pick_place_obs.py
python scripts/05_test_pick_place_rewards.py

# 2. Pick-and-Place PPO 학습 (8 parallel envs, 1M steps)
python scripts/06_train_pick_place_ppo.py --timesteps 1000000 --n_envs 8 --eval_episodes 20

# 3. 평가 및 시연 영상 녹화
python scripts/07_eval_pick_place.py --headless --episodes 10 --record_video logs/eval_pick_place.mp4
```

> **Note:** `assets/meshes`는 [DualCamSO101_Sim_to_real_Project](https://github.com/shouttt1320/DualCamSO101_Sim_to_real_Project)의 SO-101 메시 자산을 참조합니다.

---

## 관련 프로젝트
- **Sim-to-Real 실물 전이 프로젝트**: [DualCamSO101_Sim_to_real_Project](https://github.com/shouttt1320/DualCamSO101_Sim_to_real_Project) (Isaac Sim + 14-D State-ACT + 실물 SO-101 자율 파지)
