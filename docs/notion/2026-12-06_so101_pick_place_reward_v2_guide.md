# SO-101 Pick-and-Place 보상함수 v2 완전 해설

대상 파일: `envs/so101_pick_place_env.py` (`SO101PickPlaceEnv._compute_reward`)
검증 스크립트: `scripts/05_test_pick_place_rewards.py`

이 문서는 SO-101 로봇팔이 책상 위 빨간 큐브를 집어서 왼쪽 검은 상자 안에 내려놓도록 학습시키는 Reward v2의 전체 구조, 단계별 수식, 직관적 의미, 그리고 보상 해킹을 막는 수학적 장치를 정리합니다.

---

## 1. 전체 보상 구조 한눈에 보기

매 스텝 종료 시 환경은 아래 6개 항을 합산해 `total_reward`를 반환합니다.

```text
total_reward = r_stage + r_milestone + r_drop + r_smooth + r_table + r_effort
```

| 항 | 의미 | 값 범위 / 특징 |
|---|---|---|
| `r_stage` | 현재 작업 단계(`Stage 1~5`)별 행동 유도 및 완료 보상 | 단계가 올라갈수록 스텝당 기본 보상이 엄격히 증가 (`S1 <= 0.28 < S2 < S3 < S4 << S5`) |
| `r_milestone` | 핵심 관문 최초 달성 시 지급하는 1회성 보너스 | 첫 파지 `+10.0`, 첫 리프트 `+20.0`, 첫 저고도 상자 진입 `+25.0` (에피소드당 최대 `+55.0`) |
| `r_drop` | 운반 중 상자 밖 바닥 낙하 패널티 | `Stage 3` 이후 상자 밖 바닥 낙하 시 1회 `-10.0` |
| `r_smooth` | 급격한 행동 변화 억제 (Sim-to-Real 떨림 방지) | `-0.03 * sum((action - prev_action)^2)` |
| `r_table` | 손목·카메라 마운트(`col_wrist`)의 책상 충돌 패널티 | 충돌 시 `-0.5`, 미충돌 시 `0.0` |
| `r_effort` | 관절 명령(`ctrl`)과 실제 각도(`qpos`) 괴리 억제 | `max(-0.20, -0.01 * sum((ctrl[:5] - qpos[:5])^2))` |

---

## 2. 핵심 판정 변수와 물리·기하 기준

보상함수는 MuJoCo 물리 접촉과 3차원 위치로부터 다음 상태 변수를 먼저 계산합니다.

1. **`is_grasped` (물리적 양측 파지 여부)**
   - 고정 집게(`col_fixed_jaw`)와 가동 집게(`col_moving_jaw`)가 **동시에** 빨간 큐브(`target_cube_geom`)와 접촉(`data.contact`)하고 있을 때만 `True`가 됩니다.
2. **`lift_z` (유효 들어올림 높이)**
   - `lift_z = min(cube_z, pinch_z)`로 정의합니다. 큐브만 튕겨 올라가거나 집게만 들리는 경우를 배제하고, 집게와 큐브가 함께 올라와야 리프트로 인정합니다.
3. **`cube_in_box_xy`와 `over_box_low` (상자 상공 및 투하 창 판정)**
   - `cube_in_box_xy`: 큐브 중심과 검은 상자 중심(`box_center`)의 XY 오차가 각각 `0.042m` 미만일 때 `True`입니다.
   - `over_box_low`: `cube_in_box_xy and cube_z <= RELEASE_Z` (`RELEASE_Z = 0.10m`).
   - v2 핵심 변경점으로, 큐브가 상자 XY 위 높은 공중(`z > 0.10m`)에 있을 때는 `Stage 4`로 보내지 않고 `Stage 3`에 남겨 목표 높이(`TRANSPORT_GOAL_Z = 0.08m`)로 내려오도록 만듭니다.
4. **`is_in_box`와 `is_success` (성공 판정)**
   - `is_in_box`: `cube_in_box_xy`이면서 `0.004m <= cube_z <= 0.040m`일 때 `True`입니다.
   - `is_success = is_in_box and (not is_grasped)`: 큐브가 상자 바닥 높이에 놓이고 집게 접촉이 완전히 떨어져야 성공(`terminated = True`)으로 종료합니다.
5. **보조 관측·행동 변수**
   - `grip_norm = obs[29]`: 정규화된 그리퍼 개방도 (`0.0` 닫힘 ~ `1.0` 최대 개방).
   - `action[5]`: 그리퍼 제어 명령 (`< 0.0` 닫기 방향, `> 0.0` 열기 방향).
   - `cube_vis_both`, `box_vis_both`: 좌·우 손목 카메라(`cam_left`, `cam_right`) 모두에 대상이 들어와 있으면 `1.0`, 아니면 `0.0`.

---

## 3. 5단계(`Stage 1~5`)별 수식과 작동 원리

`if / elif` 우선순위 순서대로 평가하므로, 상위 단계 조건을 만족하면 하위 단계 보상은 적용되지 않습니다.

### Stage 1: Pre-Grasp (접근 및 파지 준비)
- **진입 조건:** 위 상위 단계(`Stage 2~5`) 조건에 해당하지 않는 모든 초기·미파지 상태.
- **수식:**
  ```python
  d_app_prog = clip(prev_dist_pinch_cube - dist_pinch_cube, -0.08, 0.08)
  r_approach = (
      0.02 * exp(-5.0 * dist_pinch_cube)
      + 0.08 * exp(-25.0 * dist_pinch_cube)
      + 15.0 * d_app_prog
  )
  # 3cm 밖: 중간 개방도(0.50) 유지 유도 / 3cm 안: 닫기 유도
  if dist_pinch_cube > 0.030:
      r_grip = 0.04 * exp(-8.0 * (grip_norm - 0.50) ** 2)
  else:
      r_grip = 0.04 + 0.10 * (1.0 - grip_norm) + (0.03 if action[5] < 0.0 else -0.04)

  r_stage = r_approach + r_grip + 0.01 * cube_vis_both
  ```
- **작동 원리:**
  - `15.0 * d_app_prog`로 큐브에 가까워지는 속도를 직접 보상하고, `exp(-25*d)`로 3cm 근접 구간에서 강한 정밀 정렬 유인력을 줍니다.
  - 거리가 `0.030m`보다 멀 때는 그리퍼를 완전히 닫거나(`0.0`) 끝까지 벌리지(`1.0`) 않고 약 `45도` 준비 자세(`grip_norm = 0.50`)를 유지하게 합니다. `0.030m` 안으로 들어오면 그 즉시 닫기(`action[5] < 0`)로 전환해 파지를 완료하게 합니다.
- **정체 상한 (진행 항 제외):** `0.02 + 0.08 + 0.17 + 0.01 = 0.28 / step`.

### Stage 2: Grasp & Lift (파지 유지 및 들어올리기)
- **진입 조건:** `is_grasped == True` 이면서 `lift_z < 0.045m`.
- **수식:**
  ```python
  r_hold = 0.10 if action[5] < 0.0 else -0.25
  d_lift_prog = clip(lift_z - prev_cube_z, -0.08, 0.08)
  r_stage = (
      0.30
      + 35.0 * d_lift_prog
      + 0.30 * clip((lift_z - 0.015) / 0.030, 0.0, 1.0)
      + r_hold
  )
  ```
- **작동 원리:**
  - 잡자마자 기본 점수 `0.30 + 0.10 = 0.40`을 주어 `Stage 1` 최대(`0.28`)보다 확실히 높게 만듭니다. 따라서 잡은 뒤 일부러 놓아 `Stage 1`로 되돌아가는 꼼수를 막습니다.
  - 바닥에 닿아 멈춰 있으면 `0.40`에 그치지만, `0.045m`까지 들어 올리면 높이 비율 항(`+0.30`)이 더해져 `0.70`까지 올라가며 `Stage 3`로 자연스럽게 넘어갑니다.
- **정체 범위 (파지 유지 기준, 진행 항 제외):** `0.40 ~ 0.70 / step`.

### Stage 3: Transport (3차원 목표 상공으로 이송)
- **진입 조건:** `is_grasped == True` 이면서 `lift_z >= 0.045m` (단, `over_box_low`는 아직 아님).
- **수식:**
  ```python
  transport_goal = [box_x, box_y, 0.08]
  d_box_prog = clip(prev_dist_cube_box - dist_cube_box_goal, -0.08, 0.08)
  r_stage = (
      0.65
      + 40.0 * d_box_prog
      + 0.30 * exp(-4.0 * dist_cube_box_goal)
      + 0.25 * exp(-15.0 * dist_cube_box_goal)
      + 0.02 * box_vis_both
      + r_hold
  )
  ```
- **작동 원리:**
  - 3차원 목표점을 상자 바닥이 아닌 공중 `z = 0.08m`에 두어, 큐브가 상자 벽에 부딪히지 않고 안전한 높이에서 상자 위까지 수평 이동하도록 유도합니다.
  - v2에서는 상자 XY 위에 도달해도 `cube_z > 0.10m`이면 계속 `Stage 3`에 머무릅니다. 덕분에 높은 상공(`z ≈ 0.20~0.30m`)에서도 `40.0 * d_box_prog`와 이중 가우시안(`exp(-4d)`, `exp(-15d)`)이 `z = 0.08m` 아래로 계속 끌어내립니다.
- **정체 범위 (파지 유지 기준, 진행 항 제외):** `0.75 ~ 1.32 / step`.

### Stage 4: Release (저고도 투하 창에서 하강 및 놓기)
- **진입 조건:** `over_box_low == True` (`cube_in_box_xy` 이면서 `cube_z <= 0.10m`, 아직 `is_success` 아님).
- **수식:**
  ```python
  descent_frac = clip((0.10 - cube_z) / (0.10 - 0.017), 0.0, 1.0)
  new_min_z = min(self._min_release_z, min(cube_z, 0.10))
  d_desc_prog = clip(self._min_release_z - new_min_z, 0.0, 0.08)
  self._min_release_z = new_min_z

  r_release = 0.30 * grip_norm + (0.15 if action[5] > 0.0 else -0.15)
  r_stage = 1.50 + 0.40 * descent_frac + 25.0 * d_desc_prog + r_release
  ```
- **작동 원리:**
  - `Stage 2·3`과 달리 여기서는 `action[5]` 보상의 부호가 반전됩니다. 그리퍼를 닫고 있으면 `-0.15`, 열기 시작하면 `+0.15`와 `0.30 * grip_norm`을 받아 놓기 동작으로 빠르게 전환합니다.
  - **일방향 하강 래칫(`_min_release_z`):** 에피소드 내에서 `Stage 4`에 들어온 뒤 새로 갱신한 최저 높이(`new_min_z`)에만 `25.0 * d_desc_prog`를 지급합니다. 따라서 `z = 0.02m`와 `z = 0.11m` 경계를 위아래로 왕복하며 하강 보상을 중복 수령할 수 없습니다.
- **정체 범위 (진행 항 제외):** `1.35 ~ 2.35 / step` (상한 `STAGE4_MAX_STEP = 2.35`).

### Stage 5: Success (완료 종료)
- **진입 조건:** `is_in_box == True` 이면서 `is_grasped == False`.
- **수식:**
  ```python
  r_stage = 300.0 + 2.60 * (max_episode_steps - step_count)
  ```
- **작동 원리:** `max_episode_steps = 250` 기준, 빨리 성공할수록 스텝당 `2.60`점씩 더 큰 보너스를 받고 즉시 에피소드를 종료(`terminated = True`)합니다.

---

## 4. 마일스톤, 드롭 패널티, Sim-to-Real 안전 패널티

1. **1회성 마일스톤 (`r_milestone`):** 에피소드당 각 1회만 지급되므로 제자리에서 반복 획득이 불가능합니다.
   - 첫 파지(`is_grasped`): `+10.0`
   - 첫 리프트(`is_grasped and lift_z >= 0.045m`): `+20.0`
   - 첫 저고도 상자 상공 진입(`over_box_low`): `+25.0`
2. **단발성 드롭 패널티 (`r_drop`):**
   - `Stage 3`에 진입하면 `_carry_armed = True`가 됩니다.
   - 이 상태에서 상자 XY 밖 바닥(`not is_grasped and not cube_in_box_xy and cube_z < 0.025m`)에 큐브를 떨어뜨리면 `-10.0`을 1회 부과하고 `_carry_armed = False`로 해제합니다(다시 주워서 `Stage 3`에 오르면 재무장).
   - 상자 위(`cube_in_box_xy`)에서 정상 투하할 때는 절대 발동하지 않습니다.
3. **Sim-to-Real 안전·제어 패널티:**
   - **행동 부드러움 (`r_smooth`):** `-0.03 * sum((action - prev_action)^2)`로 실기 서보에 무리를 주는 급격한 꺾임을 줄입니다.
   - **책상 충돌 (`r_table`):** `_robot_table_gids = {col_wrist}`만 검사해 `-0.5`를 부과합니다. MuJoCo 기하상 3cm 큐브를 집는 정상 자세의 대부분에서 고정 집게(`col_fixed_jaw`)가 바닥에 닿기 때문에, 집게 접촉에는 패널티를 주지 않고 손목·카메라 충돌만 금지합니다.
   - **모터 추종 오차 (`r_effort`):** `max(-0.20, -0.01 * sum((ctrl[:5] - qpos[:5])^2))`로 목표 각도가 물리 한계나 장애물에 막혀 과도하게 벌어지는 것을 억제하면서 하한 `-0.20` 클램핑으로 가치 손실 폭주를 막습니다.

---

## 5. 보상 해킹 방지 2대 수학적 안전장치

### 5.1 엄격한 단조 계층 (되돌아가기 차단)
진행 항을 제외한 스텝당 정체 보상이 모든 경계에서 엄격히 증가합니다(파지 유지 `action[5] < 0` 기준):

```text
Stage 1 (<= 0.28) < Stage 2 (0.40 ~ 0.70) < Stage 3 (0.75 ~ 1.32) < Stage 4 (1.35 ~ 2.35)
```

따라서 상위 단계에 진입한 뒤 하위 단계로 퇴행하면 매 스텝 손해를 봅니다.

### 5.2 Hover-Proof 종료 보상 증명 (안 놓고 버티기 차단)
`Stage 4` 최대 스텝 보상 `r4_max = 2.35`를 받으며 완료를 1스텝 늦출 때 총 기대수익 변화 `Delta`는 다음과 같습니다 (`B = 300.0`, `c = 2.60`, 잔여 스텝 `R`):

```text
Delta = r4_max + gamma * (B + c * (R - 1)) - (B + c * R)
      = r4_max - gamma * c - (1 - gamma) * (B + c * R)
```

- **비할인 기준 (`gamma = 1.0`):** `Delta = 2.35 - 2.60 = -0.25 < 0` (모든 `R`에 대해 1스텝 늦출수록 손해).
- **학습 할인율 기준 (`gamma = 0.99`):** `Delta <= 2.35 - 0.99 * 2.60 - 0.01 * 300 = -3.224 < 0`.
- **무한 스텝 정체 상한 (`gamma = 0.99`):** `2.35 / (1 - 0.99) = 235.0 < 300.0` (최소 성공 보너스 `B`보다 항상 작음).

---

## 6. 실제 측정 수치 확인

1. **단위 검증 (`scripts/05_test_pick_place_rewards.py`):**
   - `Stage 1 (Pre-Grasp)`: `r_total = +0.060`
   - `Stage 3 (Transport)`: `r_total = +0.805`
   - `Stage 4 (Over Box)`: `r_total = +27.651` (`+25.0` 마일스톤 포함)
   - `Stage 5 (SUCCESS)`: `r_total = +918.770`, `terminated = True`
2. **평가 비교 (`scripts/07_eval_pick_place.py`, `best_model.zip`, `seed=123`):**
   - 성공 에피소드 9건(`60~71`스텝 완료): 총 보상 `857.5 ~ 883.0`
   - 실패 에피소드 1건(`Ep 7`, 250스텝 `Stage 3` 정체): 총 보상 `236.1`
   - `seed=0..19` 기준 v1 대비 성공률 `40% (8/20) -> 90% (18/20)` 상승, 기존 실패 원인의 절반이었던 `S4_hover_high` `6건 -> 0건` 완전 해소.
