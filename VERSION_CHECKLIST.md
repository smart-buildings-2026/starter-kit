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

- [ ] A2 guard được giữ nguyên; A3 bổ sung minimum ventilation và frost protection.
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

| Version | Score | Comfort | Energy | Carbon | Scenarios | Commit/source | Status |
|---|---:|---:|---:|---:|---:|---|---|
| A0 | 0.06753 | chưa có | chưa có | chưa có | development run (theo ghi chú) | notebook `baseline_pid` | PARTIAL |
| A1 | 0.03904 (người dùng cung cấp, Kaggle; 2026-12-06) | chưa có | chưa có | chưa có | Kaggle hidden/public-private chưa xác minh | source artifact chưa xác minh | PARTIAL |
| A2 |  |  |  |  |  |  | TODO |
| A2' |  |  |  |  |  |  | TODO |
| A3 |  |  |  |  |  |  | TODO |
| A4 |  |  |  |  |  |  | TODO |
| A5 |  |  |  |  |  |  | TODO |
