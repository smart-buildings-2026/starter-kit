# A1 — kết quả và cơ sở thiết kế

## Kết quả đã ghi nhận

- Kaggle score: **0.03904**, do người dùng cung cấp; ngày ghi nhận trong workspace: **2026-12-06**. Chưa có submission ID, timestamp Kaggle hoặc ảnh leaderboard để truy vết chính xác lần chấm.
- Điểm A0 trong `VERSION_CHECKLIST.md` là **0.06753**. Chưa xác minh từ luật chấm/leaderboard trong tài liệu hiện tại rằng metric tối ưu theo hướng thấp hơn; vì vậy chưa diễn giải chênh lệch này là cải thiện.
- Đây là score submission tổng hợp; file `submission.parquet` chưa được dùng để suy ra reward, comfort penalty, energy hay carbon theo scenario.
- A1 được giữ làm mốc thực nghiệm để so sánh A2 trên cùng development scenarios. Một điểm Kaggle tổng hợp không xác định được cơ chế tạo ra chênh lệch.

## A1 đã làm gì

A1 notebook nạp `TransferPolicy`; implementation tương ứng trong repository kế thừa `SupervisoryPIDPolicy`, không phải `PIDPolicy` thuần. Bộ điều khiển dùng mapping observation theo metadata, nhận diện occupancy/comfort mode, state machine recovery, và chọn comfort/eco band theo mode. Khi `EMPTY_SAFE`/`UNOCCUPIED_ECO`, `_pid_action_for_mode()` đổi `comfort_temp_window` sang `eco_temp_window`; khi `RECOVERY`, policy đổi band sang recovery target. Vì vậy A1 **có thể tạo action khác PIDPolicy**. Score 0.03904 không thể được quy riêng cho semantic mapping, occupancy supervisor hay recovery.

Tên `TransferPolicy` là adapter entry point được Kaggle notebook import; tại submission A1 nó kế thừa `SupervisoryPIDPolicy`. Nó không đồng nghĩa với PID baseline thuần. Cần kiểm tra tương đương action theo cùng observations để tách khác biệt do implementation/mapping khỏi khác biệt do mode logic.

## Kiến trúc và lý do

```text
observation + building metadata
        → semantic mapping theo tên/index metadata
        → PID low-level policy
        → continuous/discrete actions
        → simulator và reward
```

- **Giữ PID:** tái sử dụng hành vi điều khiển đã có, giảm số thay đổi đồng thời và giữ kết quả dễ đối chiếu.
- **Dùng metadata:** số zone/AHU và vị trí sensor khác nhau giữa building; index hard-code dễ điều khiển nhầm thiết bị.
- **Tách supervisor khỏi PID:** mode/schedule logic điều chỉnh band mục tiêu của PID mà không sửa simulator.
- **State machine:** recovery kéo dài qua nhiều bước; dwell khi thoát giảm chuyển mode do nhiễu.
- **Đánh giá bằng ablation:** mỗi run thêm một cơ chế để biết thay đổi score đến từ đâu, thay vì gộp nhiều heuristic.

## Những điều A1 chưa chứng minh

- Score Kaggle không tự cho biết comfort-energy tradeoff hay hiệu quả từng building.
- Chưa thể kết luận recovery estimate chính xác nếu chưa đối chiếu predicted/actual recovery steps trên development scenarios.
- A1 có empty/eco band behavior và recovery logic trong implementation; không phải thí nghiệm chỉ-log-mode.
- Chưa có paired action-equivalence test giữa `PIDPolicy` và A1, cũng chưa có A0/A1 local run cùng scenario với breakdown reward/comfort/energy/carbon.
- Chưa xác nhận public hay private leaderboard, hướng tối ưu score hoặc submission ID.

## Chuyển sang A2

A2 giữ nguyên PID/action behavior ngoài recovery và bổ sung demand-triggered recovery: guard violation, fast drift và recovery trước comfort schedule khi ước lượng thời gian hồi phục cộng safety margin vượt deadline. Recovery dùng comfort band có hysteresis làm target và chỉ thoát sau dwell liên tiếp. Không đưa empty-mode action relaxation, minimum-ventilation override hoặc frost override vào A2. So sánh A1/A2 trên cùng development scenarios; báo cáo score/reward, comfort penalty, energy/carbon và recovery events.

## Câu hỏi thiết kế

| Câu hỏi | Trả lời ở A1/A2 |
|---|---|
| Vì sao không dùng RL ngay? | PID đã có sẵn; supervisor theo rule dễ giải thích và cho phép đo riêng tác động của recovery. RL có thể xét sau khi có baseline và metric breakdown đáng tin. |
| Vì sao không dùng index cố định? | Metadata là nguồn ánh xạ theo building; hard-code không tổng quát khi số AHU/zone thay đổi. |
| Vì sao recovery cần state/dwell? | Nhiệt độ dao động quanh ngưỡng có thể làm mode bật/tắt liên tục; điều kiện thoát bền vững giảm chuyển mode do nhiễu. |
| Vì sao A2 không gộp empty actions? | Để A1→A2 đo tác động recovery; empty actions là giả thuyết khác (A2') và cần ablation riêng. |
| Score 0.03904 chứng minh gì? | Chỉ ghi nhận một score Kaggle do người dùng cung cấp. Đủ để giữ A1 làm mốc; chưa đủ kết luận cơ chế nào gây ra chênh lệch hoặc độ ổn định giữa scenario. |
