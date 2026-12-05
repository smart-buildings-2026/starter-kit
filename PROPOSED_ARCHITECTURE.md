# Kiến trúc đề xuất cho Smart Buildings Controller

## 1. Mục tiêu

Xây dựng một policy có thể giữ comfort tốt, giảm energy/carbon và thích nghi với building có số lượng AHU/zone khác nhau.

Baseline hiện tại là `PIDPolicy`, với điểm quan sát được khoảng `0.067`. Kiến trúc đề xuất giữ PID làm low-level controller và bổ sung một supervisory layer.

## 2. Kiến trúc tổng thể

```text
Observation từ simulator
        |
        v
Semantic Adapter
        |
        v
Supervisory Controller
  - occupied mode
  - eco mode
  - empty mode
  - pre-conditioning mode
        |
        v
PID Low-level Controller
        |
        v
Action Validator
        |
        v
continuous_action + discrete_action
        |
        v
Building Simulator
        |
        v
next_observation + reward
```

PID quyết định setpoint HVAC ở từng bước. Supervisory layer quyết định khi nào nên chạy PID ở mức comfort, eco hoặc standby.

## 3. Vì sao chọn kiến trúc này?

- Không cần neural network hoặc reinforcement-learning ngay lập tức.
- Tận dụng được PID đang chạy ổn định.
- Dễ debug và giải thích trong báo cáo.
- Có thể giảm energy bằng cách tránh conditioning khi building trống.
- Có thể mở rộng dần mà không sửa simulator.

Insight chính là: hiệu quả HVAC không chỉ phụ thuộc vào việc điều khiển tốt thế nào, mà còn phụ thuộc vào việc hệ thống có chạy vào đúng thời điểm hay không.

## 4. Observation và semantic mapping

Observation là vector số có kích thước thay đổi theo building. Nó có thể chứa:

- nhiệt độ từng zone;
- heating/cooling setpoint;
- damper và reheat position;
- AHU supply-air temperature, static pressure và airflow;
- recirculation và fan status;
- hot-water temperature;
- occupancy;
- `comfort_mode_now` và `comfort_mode_soon`;
- outside-air temperature;
- time of day và day of week.

Không được dùng offset cố định. Policy phải lấy index từ metadata:

```python
building_meta_data["observation_field_names"]
building_meta_data["temp_indices"]
building_meta_data["pressure_indices"]
building_meta_data["recirculation_indices"]
building_meta_data["water_indices"]
building_meta_data["zone_action_indices"]
```

Có thể xây một semantic state trung gian:

```python
state = {
    "occupancy": ...,
    "comfort_now": ...,
    "comfort_soon": ...,
    "outside_temperature": ...,
    "zone_temperatures": ...,
}
```

Đây là semantic mapping nhẹ: nó ánh xạ tên vật lý như AHU, VAV, damper và water system vào index trong vector. Nó chưa phải ontology/knowledge graph đầy đủ.

## 5. Supervisory modes

Phiên bản đầu tiên phân loại các mode sau:

```text
OCCUPIED       Có người hoặc comfort mode đang hoạt động
RECOVERY       Sắp vào comfort mode và zone không kịp hồi phục
UNOCCUPIED_ECO Không có người nhưng vẫn duy trì trạng thái tiết kiệm
EMPTY_SAFE     Building trống, chưa cần recovery và không có cảnh báo
FROST_SAFE     Nhiệt độ/cụm hot-water gần giới hạn chống đóng băng
```

Logic khởi đầu:

```python
if frost_risk:
    target_mode = "FROST_SAFE"
elif comfort_violation or recovery_is_too_slow:
    target_mode = "RECOVERY"
elif comfort_now and occupancy > occupancy_threshold:
    target_mode = "OCCUPIED"
elif occupancy <= occupancy_threshold:
    target_mode = "EMPTY_SAFE"
else:
    target_mode = "UNOCCUPIED_ECO"
```

`comfort_now=1` với occupancy bằng 0 là trường hợp unoccupied trong comfort schedule, cần đi qua recovery guard. Occupancy lớn hơn 0 nhưng comfort mode chưa bật nên được ghi rõ là `UNOCCUPIED_ECO`, không gọi chung là ECO.

Mode switch cần có:

- hysteresis cho occupancy và nhiệt độ;
- thời gian tối thiểu ở mỗi mode (dwell time);
- không chuyển mode chỉ vì một observation nhiễu;
- giữ hoặc decay PID integral thay vì reset đột ngột;
- ramp action khi chuyển mode để tránh spike.

## 6. PID low-level controller

PID xử lý:

- AHU run command;
- supply-air temperature;
- static pressure;
- recirculation;
- damper từng zone;
- reheat valve từng zone;
- hot-water temperature và pressure;
- hot-water run command.

PID tính:

```text
u = kp * error + ki * integral_error + kd * error_change
```

Sau đó chuyển `u` thành action chuẩn hóa trong `[-1, 1]`. PID không output nhiệt độ tòa nhà mới; nó output các setpoint/action để simulator thực thi.

### Ước lượng thời gian hồi phục

Late-start và pre-conditioning nên được gộp thành một cơ chế `demand-triggered recovery`. Mỗi zone duy trì tốc độ thay đổi nhiệt độ gần đây:

```text
delta_T = median(T[t] - T[t-1]) trong N bước gần nhất
```

Chỉ cập nhật tốc độ này khi zone đang được conditioning; dùng median hoặc EWMA để giảm nhiễu. Với nhiệt độ hiện tại `T`, comfort target `T_target` và thời gian còn lại `deadline_steps`:

```text
required_delta = abs(T_target - T)
recovery_rate  = max(abs(delta_T), minimum_rate)
recovery_steps = required_delta / recovery_rate
```

Bắt đầu recovery khi:

```text
recovery_steps + safety_margin_steps >= deadline_steps
```

Nếu chưa có đủ lịch sử, dùng tốc độ bảo thủ được calibrate trên training scenarios. `safety_margin_steps` có thể bắt đầu ở 6--12 bước, tương đương 30--60 phút, rồi được đánh giá.

Khi mode thay đổi, không reset integral đột ngột:

```text
occupied -> unoccupied: freeze hoặc decay integral
unoccupied -> recovery: giữ integral và ramp output
empty -> occupied: bumpless transfer từ action hiện tại
```

## 7. Action interface

Policy trả về:

```python
{
    "continuous_action": np.ndarray(dtype=np.float32),
    "discrete_action": np.ndarray(dtype=np.int32),
}
```

Với `K` AHU và `V` zone:

```text
discrete_action.shape   = (K + 1,)
continuous_action.shape = (3K + 2 + 2V,)
```

`discrete_action` dùng quy ước:

```text
0 = off
1 = on
```

`continuous_action` nằm trong `[-1, 1]`. Không được tự giả định index; dùng các metadata index của building.

Action validator phải kiểm tra:

```python
continuous = np.asarray(action["continuous_action"], dtype=np.float32)
discrete = np.asarray(action["discrete_action"], dtype=np.int32)

assert continuous.shape == action_spec["continuous_action"].shape
assert discrete.shape == action_spec["discrete_action"].shape
assert np.all(np.isfinite(continuous))
assert np.all((continuous >= -1.0) & (continuous <= 1.0))
assert np.all((discrete == 0) | (discrete == 1))
```

Safety layer cũng phải:

- giữ ventilation floor và minimum damper do simulator yêu cầu;
- không giảm hot-water dưới ngưỡng chống đóng băng;
- thoát `EMPTY_SAFE` về `RECOVERY` nếu zone vượt comfort guard hoặc đang lệch nhanh;
- chuyển sang `FROST_SAFE` khi outside/water temperature có rủi ro;
- không tắt cứng toàn bộ thiết bị chỉ vì một observation occupancy nhiễu.

`EMPTY_SAFE` không có nghĩa là mọi action bằng zero.

Một vòng simulator có dạng:

```python
obs, info = environment.reset()

for step in range(8640):
    action = policy.get_action(obs)
    obs, reward, terminated, truncated, info = environment.step(action)

    if terminated or truncated:
        break
```

`env.step(action)` là nơi simulator cập nhật AHU, VAV, hot-water system, nhiệt độ zone, energy và carbon.

## 8. Các giai đoạn triển khai

### Version 0: PID baseline

Giữ PID hiện tại và ghi nhận score.

### Version 1: Semantic Adapter

Chỉ tạo index có tên và log occupancy/mode. Chưa thay action.

### Version 2: Empty mode bảo thủ

Khi building trống:

- giảm reheat;
- giảm fan pressure;
- giảm hot-water demand;
- dùng eco band rộng hơn.

Không tắt cứng toàn bộ hệ thống ngay ở phiên bản đầu tiên.

### Version 3: Demand-triggered recovery

Gộp late-start và pre-conditioning: bắt đầu recovery khi comfort sắp bắt đầu và `recovery_steps + safety_margin_steps` lớn hơn thời gian còn lại.

### Version 4: Empty-mode safety

Thêm comfort guard, minimum ventilation và frost guard. Đo riêng tác động của safety layer.

### Version 5: Hysteresis và bumpless transfer

Thêm dwell time, hysteresis và quản lý PID integral khi đổi mode.

### Version 6: Mode-specific tuning

Điều chỉnh riêng PID gain, comfort margin, pressure limit và water setpoint cho từng mode.

## 9. Cách đánh giá

Nên dùng bảng ablation cộng dồn:

| Run | Controller | Cơ chế mới | Mục tiêu |
|---|---|---|---|
| A0 | PID | không có | baseline |
| A1 | PID | mode detection, chưa override action | kiểm tra phân loại |
| A2 | PID | demand-triggered recovery | late-start + pre-conditioning |
| A3 | PID | A2 + empty safety | comfort/frost guard |
| A4 | PID | A3 + hysteresis/dwell | ổn định chuyển mode |
| A5 | PID | A4 + tuning | candidate cuối |

Late-start và pre-conditioning được xem là một cơ chế trong A2, không báo cáo như hai cải tiến độc lập.

Không dùng tất cả 30 scenario để tinh chỉnh liên tục. Nên tạo thêm scenario bằng generator và giữ một holdout cố định:

```text
development set: dùng để điều chỉnh ngưỡng
holdout set: chỉ dùng để kiểm tra sau mỗi vài phiên bản
```

Mỗi scenario nên lưu:

```text
total reward, comfort penalty, energy cost, carbon cost,
time in each mode, number of mode switches, recovery failures, safety events
```

Báo cáo score trung bình, độ lệch chuẩn giữa các scenario và bootstrap confidence interval. Simulator deterministic nên độ lệch chuẩn phản ánh độ khó giữa scenario, không phải nhiễu của rollout.

Các giả thuyết cần kiểm chứng:

```text
H1: giảm conditioning khi empty làm giảm energy/carbon
H2: recovery guard ngăn comfort penalty tăng quá mức
H3: hysteresis làm giảm mode switching và action spike
```

## 10. Quan hệ với repository `sb26-stop-heating`

Repository đó không chủ yếu xây ontology. Nó xây một supervisory controller phía trên controller HVAC cơ bản: quyết định khi nào release heating, pre-condition và recovery. Ý tưởng có thể tận dụng là kiến trúc hai tầng, không phải copy code.

```text
Supervisor cấp cao
        |
        v
PID/controller cấp thấp
        |
        v
Action HVAC
```

Trong project này, `building_meta_data` đã cung cấp một semantic mapping đủ dùng. Không cần xây knowledge graph để bắt đầu.

## 11. Kết luận

Kiến trúc đề xuất là:

```text
Metadata-driven mapping
        +
Occupancy/schedule supervisor
        +
PID low-level controller
        +
Action safety validation
```

Đây là hướng có rủi ro thấp, phù hợp với baseline hiện tại và có tiềm năng cải thiện energy/carbon bằng cách tránh conditioning không cần thiết.

Mục tiêu trước mắt là chứng minh từng supervisory mechanism giúp giảm score mà không làm comfort penalty tăng quá mức.
