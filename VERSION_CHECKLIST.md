# Version completion checklist

Checklist này dùng để theo dõi từng phiên bản controller. Chỉ đánh dấu
`DONE` sau khi đã chạy đúng scenario và lưu lại score, comfort penalty,
energy và carbon.

## Quy ước chung cho mọi version

- [x] Code entry point đã được nối qua `transfer_policy.py`.
- [x] `python -m py_compile` không có lỗi.
- [ ] Chạy được evaluator trên ít nhất một scenario development.
- [ ] Notebook tạo đúng file `submission.parquet`.
- [ ] Đã kiểm tra shape, dtype và action range `[-1, 1]`.
- [ ] Đã ghi score vào `execution_status/` hoặc bảng kết quả riêng.
- [ ] Không dùng dữ liệu holdout để chỉnh tham số.
- [x] Đã tạo commit Git mô tả rõ phần triển khai.

## A0 — PID baseline

- [x] Chạy PID baseline trên notebook Kaggle.
- [x] Ghi score baseline trên development run.
- [ ] `transfer_policy.py` chạy PID cơ bản độc lập như A0.
- [ ] Ghi riêng comfort, energy và carbon.
- [ ] Lưu các tham số PID: `kp`, `ki`, `kd`, `integral_limit`.
- [x] Chốt kết quả A0 trước khi thay đổi controller.

**Kết quả đã ghi nhận:** score `0.06753` từ notebook `baseline_pid`.

## A1 — PID + recovery state machine

- [x] Có trạng thái hiện tại: `OCCUPIED`, `RECOVERY`, `EMPTY_SAFE` và `UNOCCUPIED_ECO`.
- [x] `RECOVERY` không thoát ngay; phải đạt `recovery_exit_dwell_steps`.
- [x] `zones_needing_recovery` được dùng thống nhất cho vào và thoát recovery.
- [x] Không bật recovery khi không còn zone nào cần recovery.
- [x] `fast_drift` không gây vòng lặp vào/ra liên tục trong state machine.
- [x] Ghi số lần vào `RECOVERY` qua `recovery_entry_count`.

## A2 — Recovery trước comfort period

- [x] Có `comfort_soon` và `lookahead_steps`.
- [x] Có ước lượng tốc độ hồi phục riêng cho heating/cooling.
- [x] Có fallback rate khi chưa đủ lịch sử.
- [x] Có `recovery_target_low/high` nằm bên trong comfort band.
- [x] `recovery_is_too_slow=False` khi không có zone cần recovery.
- [ ] So sánh thời gian hồi phục dự đoán với thời gian thực tế.
- [ ] Báo cáo riêng comfort penalty của A2.

## A2' — Empty-safe actions

- [x] Khi không có người, dùng eco/relaxed setpoint.
- [ ] Không tắt hoàn toàn thông gió tối thiểu do simulator áp đặt.
- [ ] Đo energy và carbon so với A1.
- [ ] Đo comfort penalty để kiểm tra đánh đổi.
- [ ] Xác nhận lợi ích của empty-safe không bị nhầm với lợi ích recovery.

## A3 — Safety guards

- [x] Có `guard_low/high` tách biệt với comfort band.
- [x] Vi phạm guard bỏ qua dwell time và vào `RECOVERY` ngay.
- [ ] Có minimum ventilation guard.
- [ ] Có frost guard hoặc xác nhận simulator đã xử lý frost.
- [ ] Action sau safety guard vẫn đúng action specification.
- [ ] Kiểm tra các scenario lạnh, đặc biệt Fairbanks và Denver.

## A4 — Stable mode transitions

- [x] Có `mode_dwell_steps` cho chuyển mode tối ưu.
- [x] Chuyển recovery/safety không bị chặn bởi dwell.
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
- [ ] Chạy holdout đúng một lần cho candidate cuối.
- [ ] Tạo notebook version cuối có `submission.parquet`.
- [ ] Submit competition và lưu submission ID/score.

## Bảng kết quả

| Version | Score | Comfort | Energy | Carbon | Scenarios | Commit | Status |
|---|---:|---:|---:|---:|---:|---|---|
| A0 | 0.06753 |  |  |  | development run |  | DONE (score) |
| A1 |  |  |  |  |  |  | TODO |
| A2 |  |  |  |  |  |  | TODO |
| A2' |  |  |  |  |  |  | TODO |
| A3 |  |  |  |  |  |  | TODO |
| A4 |  |  |  |  |  |  | TODO |
| A5 |  |  |  |  |  |  | TODO |
