# Version completion checklist

Checklist này dùng để theo dõi từng phiên bản controller. Chỉ đánh dấu
`DONE` sau khi đã chạy đúng scenario và lưu lại score, comfort penalty,
energy và carbon.

Score phải ghi rõ metric, chiều tối ưu, nguồn (local/Kaggle), ngày và submission ID nếu có.
Chưa xác minh chiều tối ưu thì không kết luận score tăng/giảm là tốt hơn.

## Quy ước chung cho mọi version

- [ ] **BLOCKING:** chạy evaluator trên ít nhất một scenario development và lưu artifact/log; mọi đánh giá version đều chờ mục này.
- [ ] Đối chiếu A0 local với score tham chiếu `0.06753` bằng đúng protocol/metric; chỉ dùng local results để so sánh sau khi khớp trong tolerance đã ghi nhận.
- [ ] Dùng metric đúng: MAE của reward trung bình theo từng scenario so với target 0; **thấp hơn là tốt hơn** (theo `README.md`).
- [ ] Tắt feature mới của mỗi bậc phải tái tạo đúng policy ngay trước đó: A1 supervisor off = PID/A0; A2 recovery off = A1; A2' eco-band off = A2; các bậc sau cũng phải có ablation flag tương ứng.
- [x] Code entry point đã được nối qua `transfer_policy.py`.
- [x] `python -m py_compile` không có lỗi.
- [ ] Notebook tạo đúng file `submission.parquet`.
- [ ] Đã kiểm tra shape, dtype và action range `[-1, 1]`.
- [ ] Đã ghi score vào `execution_status/` hoặc bảng kết quả riêng.
- [ ] Không dùng dữ liệu holdout để chỉnh tham số.
- [ ] Khi mở holdout, ghi ngày, candidate/hash và số lần đã mở; chỉ mở theo protocol đã chốt.
- [x] Đã tạo commit Git mô tả rõ phần triển khai.

## A0 — PID baseline

- [x] Chạy PID baseline trên notebook Kaggle.
- [x] Ghi score baseline trên development run.
- [ ] Tham chiếu A1: supervisor-off action-equivalence với PID đã pass (xem mục A1; không duy trì phép kiểm tra trùng riêng ở A0).
- [ ] Ghi riêng comfort, energy và carbon.
- [ ] Lưu các tham số PID: `kp`, `ki`, `kd`, `integral_limit`.
- [x] Chốt score A0 trước khi thay đổi controller.

**Kết quả đã ghi nhận:** score `0.06753` từ notebook `baseline_pid`; comfort/energy/carbon chưa có.
**Trạng thái:** `PARTIAL` (chưa đủ breakdown để đánh dấu DONE theo quy ước chung).

## A1 — Semantic adapter / mode detection (theo thiết kế)

- [x] Đọc observation theo tên/index lấy từ metadata, không hard-code offset.
- [ ] Phân loại occupancy/comfort mode và ghi log, không thay action so với PID tương ứng.
- [ ] Có cờ supervisor trong `TransferPolicy` để tắt cả recovery lẫn eco-band override.
- [ ] Action-equivalence: với supervisor tắt, so continuous và discrete actions của `TransferPolicy` với `PIDPolicy` trên cùng observations; pass khi `max_abs_error <= 1e-6` cho float32 continuous actions và discrete actions khớp chính xác.
- [ ] Xác nhận notebook/bundle đã nộp đúng phiên bản A1 và lưu source hash/commit.
- [ ] Chạy A0 và A1 local trên cùng scenario, lưu paired reward/comfort/energy/carbon.
- [x] Metric/chiều tối ưu đã xác minh: MAE reward trung bình mỗi scenario so với 0; thấp hơn tốt hơn (`README.md`, Scoring).
- [ ] Xác nhận public/private leaderboard, ngày chấm chính xác và submission ID.

**Score Kaggle được người dùng cung cấp:** `0.03904` (ghi nhận 2026-12-06; chưa có submission ID hoặc leaderboard status).
**Lưu ý audit:** notebook hiện có trong workspace import `TransferPolicy` kế thừa `SupervisoryPIDPolicy`; code đó có recovery state machine và đổi comfort/eco band theo mode. Chưa chứng minh notebook này là đúng artifact đã tạo score 0.03904. Không quy score cho riêng semantic mapping cho tới khi xác định source đã nộp và hoàn tất action-equivalence.
**Trạng thái:** `PARTIAL`; score đã biết, attribution và breakdown chưa xác minh.

## A2 — Demand-triggered recovery

**Score Kaggle do người dùng cung cấp:** `0.07872`; A1 đạt `0.03904`. Theo MAE reward, thấp hơn tốt hơn, nên A2 kém A1 khoảng 2.02 lần MAE. Submission ID, leaderboard split, ngày chấm và bundle/hash chưa được cung cấp; đây là kết quả Kaggle tổng hợp, chưa phải paired local attribution.

**Quyết định:** tạm dừng A2 làm candidate chính. Không đưa recovery A2 vào A3 mặc định cho đến khi ablation chứng minh có lợi. Workspace hiện trỏ `TransferPolicy` sang A2, còn A1 dùng `SupervisoryPIDPolicy`, nên so sánh hiện tại không cô lập riêng recovery. Cần đóng băng/phục hồi đúng source A1 trước vòng so sánh tiếp theo.

- [ ] Lưu submission ID, leaderboard split và source bundle/hash của A1/A2.
- [ ] Chạy A1/A2 trên cùng development scenarios, ghi MAE cùng reward, comfort, energy và carbon theo scenario.
- [ ] Tách trigger guard, fast drift, comfort violation và deadline; đo tần suất/thời lượng recovery.
- [ ] Kiểm chứng recovery-time estimate; hiện dùng AHU command làm proxy cho phản ứng nhiệt của từng zone.
- [ ] Chỉ bật lại A2 nếu kết quả paired cải thiện ổn định, không gây regression nghiêm trọng theo scenario.

## A2 — Demand-triggered recovery và recovery guard

- [x] Recovery vào ngay khi guard violation hoặc fast drift; safety entry không bị chặn bởi dwell (unit test guard bypass).
- [x] Khi OCCUPIED và có occupancy, comfort-band violation kích hoạt recovery (unit test).
- [x] Hysteresis/dwell khi thoát: mọi zone liên quan nằm trong recovery target band và không fast drift đủ số bước liên tiếp (target-low oscillation unit test).
- [ ] Có hysteresis/cooldown cho deadline recovery; kiểm tra tín hiệu `comfort_soon` dao động không làm mode chattering.
- **Quyết định:** deadline-triggered recovery re-entry cooldown = 12 steps (60 phút); chỉ chặn tái vào do deadline. Guard violation, fast drift và occupied comfort violation vẫn kích hoạt ngay.
- **Tham số prototype:** `safety_margin_steps = 6` và `lookahead_steps = 12`; chốt trước dev để deadline còn phân biệt recovery demand, không tune theo holdout.
- [ ] Unit test: `comfort_soon` dao động trong cooldown không làm recovery bật/tắt liên tục; sự kiện guard/fast-drift vẫn bypass cooldown.
- [ ] Unit test: nhiệt độ dao động quanh `recovery_target_low` không bật/tắt recovery liên tục.
- [ ] Unit test: không có zone cần recovery thì `recovery_steps = 0` và không kích hoạt deadline recovery.
- [ ] Unit test worst-zone aggregation với nhiều zone; estimate phải bằng max recovery time.
- [ ] Unit test: estimate quá TTL được đánh dấu stale và recovery-time estimate dùng fallback rate.
- [ ] Ghi số lần recovery riêng theo guard, fast drift, comfort violation và deadline.
- [ ] A2 giữ nguyên PID action ngoài recovery; không thêm EMPTY_SAFE relaxed actions.
- [ ] Khi A2 bật nhưng recovery/guard/fast-drift không kích hoạt, action A2 khớp A1 với `max_abs_error <= 1e-6` cho continuous float32 và discrete action khớp chính xác.
- [ ] A2 tắt eco-band override; eco/relaxed band chỉ được bật trong A2'.
- [ ] Báo cáo riêng comfort penalty, recovery failure và thời gian dự đoán/thực tế trên development scenarios.

- [x] Code hiện có `comfort_soon`, lookahead fallback, heating/cooling rate, fallback rate và recovery target nội band.
- [ ] Xác minh schedule deadline/TTL và estimate stale trên rollout; code hiện tại dùng prototype lookahead cố định.
- [ ] So sánh thời gian hồi phục dự đoán với thời gian thực tế.
- [ ] Báo cáo riêng comfort penalty của A2.

## A2' — Empty-safe actions

- [x] Code có nhánh eco/relaxed setpoint khi không có người (chưa đo hiệu quả).
- [ ] Không tắt hoàn toàn thông gió tối thiểu do simulator áp đặt.
- [ ] Đo energy và carbon so với A1.
- [ ] Đo comfort penalty để kiểm tra đánh đổi.
- [ ] Xác nhận lợi ích của empty-safe không bị nhầm với lợi ích recovery.

## A3 — Safety guards

- [ ] Lấy `SupervisoryPIDPolicy` (A1) làm nền; không kế thừa A2 recovery mặc định.
- [ ] Thêm guard minimum ventilation và frost protection riêng, chỉ can thiệp khi ràng buộc bị vi phạm.
- [ ] Giữ A2 recovery thành nhánh ablation/feature flag riêng, mặc định tắt trong A3.
- [ ] Có minimum ventilation guard.
- [ ] Có frost guard hoặc xác nhận simulator đã xử lý frost.
- [ ] Nếu đặt frost water floor: quy đổi physical K qua action normalizer, xác minh action thuộc `water_indices`, kiểm tra normalized range.
- [ ] Action sau safety guard vẫn đúng action specification.
- [ ] Kiểm tra các scenario lạnh, đặc biệt Fairbanks và Denver.

## A4 — Stable mode transitions

- [x] Có `mode_dwell_steps` cho chuyển mode tối ưu.
- [ ] Guard/fast-drift recovery không bị chặn bởi dwell hoặc cooldown; deadline re-entry chịu cooldown 12 bước đã định nghĩa ở A2.
- [ ] Integral PID không bị windup khi đổi mode.
- [ ] Setpoint chuyển đổi bumpless.
- [x] Action ramp dùng đúng `ramp_steps`.
- [ ] Đếm số lần chuyển mode và kiểm tra không bị nhấp nháy.

## A5 — Candidate cuối

- [ ] Chạy ablation A0, A1, A2, A2', A3 và A4 trên cùng development set.
- [ ] Báo cáo score trung bình và độ lệch chuẩn.
- [ ] Báo cáo số scenario cải thiện so với A0.
- [ ] Kiểm tra paired difference theo từng scenario.
- [ ] Chốt tham số trước khi mở holdout.
- [ ] Ghi số lần mở holdout; protocol mục tiêu là đúng một lần cho candidate cuối.
- [ ] Chỉ mở holdout sau khi khóa code/config/hash và tham số candidate cuối.
- [ ] Tạo notebook version cuối có `submission.parquet`.
- [ ] Submit competition và lưu submission ID/score.

## Bảng kết quả

Tên A3/A4/A5 trong bảng là các bản đã nộp thực tế (khác kế hoạch các mục trên); chi tiết ở `A3_A4_A5_INSIGHTS.md`.

| Version | Score | Comfort | Energy | Carbon | Scenarios | Commit/source | Status |
|---|---:|---:|---:|---:|---:|---|---|
| A0 | 0.06753 | chưa có | chưa có | chưa có | development run (theo ghi chú) | notebook `baseline_pid` | PARTIAL |
| A1 | 0.03904 (người dùng cung cấp, Kaggle; 2026-12-06) | chưa có | chưa có | chưa có | Kaggle hidden/public-private chưa xác minh | source artifact chưa xác minh | PARTIAL |
| A2 | 0.07872 (người dùng cung cấp, Kaggle; ngày/submission chưa rõ) | chưa có | chưa có | chưa có | Kaggle split chưa xác minh | source artifact chưa xác minh | REGRESSION vs A1; PARTIAL |
| A2' |  |  |  |  |  |  | TODO |
| A3 | 0.03910 (Kaggle, `a3`/`a1_like`) | dev10 0.0361 | | | Kaggle | `a3-kit.zip`, base 422ad8d (dirty) | DONE; = A1, mốc rollback. Xem A3_A4_A5_INSIGHTS.md |
| A4 | 0.02660 (Kaggle, `a4`/`smooth`); dev10 0.01783 | prod −0.0019 | 0.042 | 0.041 | dev10, 1 tuần | `a4-kit.zip`, base 422ad8d (dirty) | DONE; −32% so với A1 |
| A5 | **0.01489** (Kaggle, `a4`/`a5` = smooth + setback 3 K khi trống); dev10 0.01610; kiểm định 20 scenario 0.00702 | prod −0.0026 | 0.038 | 0.035 | dev10 + 20 scenario ngoài dev10, 1 tuần | `a5-kit.zip`, base 422ad8d (dirty) | DONE; −44% so với A4, tốt hơn A4 ở 20/20 scenario kiểm định |
| A6 | **0.01477** (Kaggle, `a4`/`a6` = A5 + `oat_fix`; −0.8% so với A5); 12 scenario local 0.01344 vs A5 0.01368 (−1.7%) | | | | 12 scenario phân tầng, 1 tuần | `a6-kit.zip` bản build lại (economizer hoạt động), base 422ad8d (dirty) | DONE. Bản `a6-kit.zip` cũ (`a6_mid`, nộp tên "A5 v2") = 0.01568 (+5.3%) |
| A6b | **0.01449** (Kaggle, `a4`/`a6b`; −2.7% so với A5); 12 scenario local 0.01320 vs A5 0.01368 (−3.5%), không scenario nào tệ hơn A5 > 2% | | | | 12 scenario phân tầng, 1 tuần | `a6b-kit.zip` (`a4`/`a6b` = A5 + sửa đọc nhiệt độ ngoài trời + setback phía sưởi 8 K với optimal start, trần 298 K, nước nóng theo nhu cầu), base 422ad8d (dirty) | DONE; tốt nhất hiện tại |
| A7 | không nộp: nới trần làm mát lúc trống lên 302 K kèm optimal start làm mát → phoenix_5 +48%, singapore_4 +41% so với a6b (năng lượng tăng, không chỉ phạt năng suất) | | | | 12 scenario (lượt dừng giữa chừng, 24/36 lượt) | `a4_policy.py` biến thể `a7_*` | REJECTED |
| A8 | chờ Kaggle; 12 scenario local **0.01249** vs a6b 0.01320 (−5.3%), vs A5 0.01368 (−8.7%), tốt hơn a6b ở 12/12 | | | | 12 scenario phân tầng, 1 tuần | `a8-kit.zip` (`a4`/`a8` = a6b + không hồi nhiệt trước sáng thứ Bảy, Chủ Nhật), base 422ad8d (dirty) | READY |

## Hướng A/B sau A8 (thử nghiệm, chưa là version nộp)

- Hướng A: tối ưu hộp đen tham số A8 (`scripts/optimize_a8.py`, log `results/opt/`). Đang chạy; thế hệ 0 chưa thắng baseline. **Trạng thái:** `RUNNING`.
- Hướng B: MPC với mô hình nhiệt học online, cần qua bước kiểm sai số dự báo so với persistence. **Trạng thái:** `NOT STARTED`.
- A8: vẫn chờ điểm Kaggle từ người dùng.
