# ReinforcementLearning Career Highlights

이 문서는 이력서 및 포트폴리오(`취업관련` 프로젝트)에 반영할 핵심 실험 성과와 트러블슈팅을 누적 기록하는 인덱스입니다.
실제 코드와 `logs/`에서 확인된 수치만 STAR(상황·과제 / 접근·구현 / 실측 결과 / 근거) 형식으로 추가합니다.

---

<!-- 예시 포맷 (실제 실험 정리 시 아래 형식으로 누적)
## [YYYY-MM-DD] 작업 제목
- **문제/목표:** ...
- **구현/해결:** ...
- **정량 결과:** ... (측정 조건, 에피소드 수 등 명시)
- **근거 파일 / Notion:** `docs/notion/...` / Notion URL
-->

## [2026-12-06] SO-101 Pick-and-Place Reward v2 개선 및 PPO 성공률 40% -> 90% 향상
- **문제/목표:** 듀얼캠 SO-101 Pick-and-Place PPO 베이스라인(`best_model_v1_baseline.zip`)이 바닥 파지는 20/20 성공했으나, 20개 시드(`seed=0..19`) 평가 성공률이 40%(8/20)에 머물고 실패의 절반(6/12건)이 상자 상공(`z > 0.08m`)에서 내려오지 않는 `S4_hover_high` 정체 현상으로 발생함.
- **구현/해결:** Claude Code 터미널 워커와의 Orca orchestration 협업을 통해 (1) `Stage 4` 진입에 `cube_z <= 0.10m` z-게이트를 추가해 상공에서 `Stage 3`의 `z=0.08m` 3D 유인력을 유지하고, (2) 성공 보상을 `300 + 2.6 * remaining_steps`로 재설계해 비할인/할인(`gamma=0.99`) 모두에서 1스텝 대기 시 손해가 나도록 hover-proof화하며, (3) 일방향 하강 래칫(`_min_release_z`), 단발성 드롭 패널티(`-10.0`), 선형 LR 감쇠(`3e-4 -> 3e-5`), `target_kl=0.03`을 적용해 1M 스텝 이어서 학습(`PPO_22`)을 수행함.
- **정량 결과:** 동일 조건(`curriculum_grasp_prob=0.0`, 바닥 시작)에서 `EvalCallback(n=20)` 최고 성공률 `100.0%` (20/20, 520k·760k·820k) 및 최종 `95.0%` (19/20, 1M) 달성. 독립 평가 `seed=0..19` 성공률 `40%(8/20) -> 90%(18/20)` (`S4_hover_high` `6건 -> 0건`), 공식 평가 `07_eval_pick_place.py`(`seed=123`, 10에피소드) `50%(5/10) -> 90%(9/10)`로 향상.
- **근거 파일 / Notion:** `docs/notion/2026-12-06_pick_place_reward_v2_claude_collab.md`, `docs/reward_v2_change_log.md`, `envs/so101_pick_place_env.py`, `scripts/06_train_pick_place_ppo.py`, `logs/eval_pick_place.mp4` | Notion: https://app.notion.com/p/42d531cd66428176934fe95e486c2335
