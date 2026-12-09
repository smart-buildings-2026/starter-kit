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

## Kết quả A2 và insight từ A1

- A2 Kaggle score do người dùng cung cấp là **0.07872**, so với A1 **0.03904**. README định nghĩa metric là MAE của reward trung bình theo scenario so với 0; thấp hơn tốt hơn. Theo metric này, A2 kém A1 khoảng 2.02 lần. Ngày/submission ID/split và source artifact chưa xác minh.
- Cơ chế có giả thuyết kinh tế rõ nhất của supervisory A1 là chuyển PID sang eco band trong `EMPTY_SAFE`/`UNOCCUPIED_ECO`, trong khi giữ comfort band khi có người và recovery band khi cần hồi phục. Đây là lý do hợp lý để giữ A1 làm empirical champion, nhưng chưa chứng minh thành phần nào tạo ra điểm tốt nếu thiếu paired breakdown.
- A1 cho thấy cấu trúc hữu ích cho A3: mode supervisor cấp cao đặt mục tiêu; PID cấp thấp điều khiển; guard an toàn được phép can thiệp ngay, không bị dwell cản. Cần thận trọng với occupancy normalization/default, tốc độ nhiệt suy ra từ delta không gắn chắc với actuator, `comfort_soon` dạng cờ thay cho deadline thật, và ramp toàn cục trên mọi continuous action.
- A2 là regression ở điểm tổng thể. Vì `TransferPolicy` trong workspace hiện kế thừa A2 trong khi A1 đã dùng `SupervisoryPIDPolicy`, hai submission chưa phải ablation sạch chỉ khác recovery. Trước khi quy nguyên nhân cần xác minh bundle/hash và chạy A1/A2 paired trên cùng development scenarios.

## Hướng cải tiến: A3 dựa trên A1

A3 nên dùng A1 làm nền, không bật demand-triggered recovery A2 theo mặc định. Thêm safety layer tối thiểu, chỉ áp dụng khi phát hiện ràng buộc cụ thể: minimum ventilation và frost protection. Đánh giá tuần tự `A1`, `A1 + ventilation guard`, `A1 + frost guard`, `A1 + cả hai`; giữ A2 recovery thành nhánh ablation riêng. Báo cáo đúng MAE cùng productivity/comfort regret, energy, carbon, intervention count, action clipping và kết quả theo từng climate/building. Không giữ guard nếu giảm energy nhưng làm score/comfort xấu đi.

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
