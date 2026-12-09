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
```

Logic khởi đầu phải là state machine, không phải chỉ là `if/elif` stateless:

```python
normal_mode = compute_normal_mode(obs)
recovery_exit_condition = (
    len(zones_needing_recovery) == 0
    and not fast_drift
)

if current_mode == "RECOVERY":
    if frost_risk:
        next_mode = "FROST_SAFE"
    elif recovery_exit_condition:
        recovery_exit_count += 1
        next_mode = "RECOVERY" if recovery_exit_count < recovery_exit_dwell_steps else normal_mode
    else:
        recovery_exit_count = 0
        next_mode = "RECOVERY"
else:
    recovery_exit_count = 0
    if frost_risk:
        next_mode = "FROST_SAFE"
    elif guard_violation or fast_drift:
        next_mode = "RECOVERY"
    elif comfort_now and occupancy >= occupancy_threshold and comfort_band_violation:
        next_mode = "RECOVERY"
    elif comfort_soon and recovery_is_too_slow:
        next_mode = "RECOVERY"
    elif comfort_now and occupancy >= occupancy_threshold:
        next_mode = "OCCUPIED"
    elif occupancy < occupancy_threshold:
        next_mode = "EMPTY_SAFE"
    else:
        next_mode = "UNOCCUPIED_ECO"

current_mode = next_mode
```

`compute_normal_mode(obs)` là hàm state-independent chỉ trả về `OCCUPIED`, `UNOCCUPIED_ECO` hoặc `EMPTY_SAFE`; nó bỏ qua nhánh RECOVERY/FROST_SAFE. Vì vậy sau recovery hệ thống không bị ép thành OCCUPIED khi building vẫn trống.

`FROST_SAFE` là **safety override**, không phải mode tối ưu thông thường. Nếu có frost risk, safety layer ghi đè action cuối cùng, bất kể supervisory mode hiện tại là gì.

`occupancy_threshold` được tính theo số người vật lý. Với `occupancy_threshold = 1`, một người đã được xem là có người (`>= 1`); building trống là `< 1`. Occupancy lớn hơn 0 nhưng comfort mode chưa bật được ghi rõ là `UNOCCUPIED_ECO`, không gọi chung là ECO.

Định nghĩa các biến mode:

```text
comfort_band_violation = comfort_now và tồn tại zone có (T < comfort_low hoặc T > comfort_high)
guard_violation        = tồn tại zone có (T < guard_low hoặc T > guard_high)
comfort_soon           = comfort_mode_soon == 1
recovery_is_too_slow   = comfort_soon và zones_needing_recovery không rỗng
                         và recovery_steps + safety_margin_steps >= deadline_steps
```

Trong `OCCUPIED`, vi phạm comfort band kích hoạt recovery ngay cả khi chưa vượt guard. Trong `UNOCCUPIED_ECO`, việc nằm ngoài comfort band không tự động kích hoạt recovery; chỉ `guard_violation`, `fast_drift`, frost risk hoặc recovery sắp tới mới kích hoạt. Log riêng số lần recovery do từng nguyên nhân.

Định nghĩa comfort nhất quán:

```text
comfort band = [comfort_low, comfort_high]
guard_low    = comfort_low  - comfort_hysteresis
guard_high   = comfort_high + comfort_hysteresis
guard band   = [guard_low, guard_high]
```

`comfort_low` và `comfort_high` phải lấy từ cùng comfort schedule/setpoint mà reward simulator sử dụng. Nếu reward có band hoặc lịch khác, controller phải dùng reward band làm nguồn chuẩn; guard chỉ là phần đệm điều khiển bên ngoài band đó.

```text
guard_violation = T < guard_low hoặc T > guard_high
```

Guard chỉ là ngưỡng cảnh báo khẩn cấp. Recovery dùng comfort band làm mục tiêu:

```text
recovery_target_low  = comfort_low  + comfort_hysteresis
recovery_target_high = comfort_high - comfort_hysteresis
```

Recovery chỉ thoát khi mọi zone liên quan thỏa:

```text
recovery_target_low <= T <= recovery_target_high
```

trong đủ `recovery_exit_dwell_steps`, đồng thời `fast_drift == False`. Như vậy zone phải nằm bên trong comfort band với khoảng đệm, thay vì chỉ được đưa tới biên guard.

`fast_drift` được định nghĩa bằng dự báo ngắn hạn:

```text
predicted_T = T + signed_rate * drift_horizon_steps
fast_drift = predicted_T < guard_low hoặc predicted_T > guard_high
```

`fast_drift` chỉ được dùng như cảnh báo sớm khi zone vẫn còn trong guard; nó không thay thế `comfort_band_violation` hoặc `guard_violation`.

`signed_rate` là median có dấu của `T[t] - T[t-1]` trong `rate_median_window_N` bước gần nhất. Giá trị dương nghĩa là zone đang ấm lên; giá trị âm nghĩa là zone đang nguội đi. Đây là đại lượng duy nhất dùng cho `fast_drift`; `heating_rate` và `cooling_rate` chỉ dùng cho recovery-time estimate.

Khi RECOVERY được kích hoạt bởi `guard_violation` hoặc `fast_drift`, đây là recovery khẩn cấp và không cần `deadline_steps`. Recovery do `comfort_band_violation` trong OCCUPIED cũng không cần deadline. Deadline chỉ bắt buộc với recovery do `comfort_soon`; khi đó `comfort_soon` phải bằng 1.

Mode switch cần có ngay từ cơ chế recovery:

- hysteresis guard và `recovery_exit_dwell_steps` thuộc A2;
- không chuyển mode chỉ vì một observation nhiễu;
- `mode_dwell_steps` và quản lý PID integral thuộc A4;
- ramp action khi chuyển mode thuộc safety/bumpless transfer.

`dwell time` chỉ áp dụng cho chuyển mode tối ưu thông thường. Các lối thoát an toàn bỏ qua dwell:

```text
EMPTY_SAFE -> RECOVERY  ngay lập tức nếu có guard_violation hoặc fast drift
mọi mode   -> FROST_SAFE ngay lập tức khi có frost risk
```

Ngưỡng vào và thoát recovery khác nhau:

```text
vào recovery: T < comfort_low hoặc T > comfort_high
thoát recovery: recovery_target_low <= T <= recovery_target_high
```

Recovery chỉ thoát khi **mọi zone liên quan** thỏa `recovery_target_low <= T <= recovery_target_high` và `fast_drift == False` trong ít nhất `recovery_exit_dwell_steps` bước liên tiếp. Vì state machine giữ `current_mode`, zone không thể thoát recovery ngay khi vừa hết violation rồi vào lại ở bước kế tiếp.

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

Late-start và pre-conditioning nên được gộp thành một cơ chế `demand-triggered recovery`. `comfort_mode_soon` chỉ là cờ nhị phân; deadline phải được lấy từ schedule/metadata. Nếu schedule có thời điểm bắt đầu comfort, dùng:

```text
deadline_steps = steps_until(next_comfort_start)
```

Nếu gateway chỉ cung cấp cờ `comfort_mode_soon`, định nghĩa một cửa sổ nhìn trước cố định trong metadata, ví dụ `lookahead_steps`. Khi cờ bật thì:

```text
deadline_steps = lookahead_steps
```

Không được dùng `comfort_mode_soon` như thể nó đã là số bước.

Mỗi zone duy trì tốc độ thay đổi nhiệt độ gần đây:

```text
delta_T = median(T[t] - T[t-1]) trong N bước gần nhất
```

Chỉ cập nhật tốc độ này khi zone đang được conditioning; dùng median hoặc EWMA để giảm nhiễu. Đại lượng có dấu dùng cho `fast_drift` là:

```text
signed_rate = median(T[t] - T[t-1]) trong rate_median_window_N bước gần nhất
```

Giá trị dương nghĩa là zone đang ấm lên; giá trị âm nghĩa là zone đang nguội đi. Các tốc độ theo hướng phục vụ recovery-time estimate là:

```text
heating_rate = EWMA(positive temperature change while heating)
cooling_rate = EWMA(abs(negative temperature change while cooling))
```

Nếu `T < recovery_target_low` hoặc `T > recovery_target_high`, zone thuộc `zones_needing_recovery`. Nếu zone nằm trong recovery target band, recovery demand của zone bằng 0. Cùng định nghĩa này được dùng cho cả quyết định thoát recovery và tính thời gian hồi phục.

Với nhiệt độ hiện tại `T`, target là cạnh gần nhất của `recovery_target_low` hoặc `recovery_target_high` và thời gian còn lại `deadline_steps`:

```text
T_target = recovery_target_low  nếu T < recovery_target_low
T_target = recovery_target_high nếu T > recovery_target_high
required_delta = abs(T_target - T)
recovery_rate  = max(direction_specific_rate, minimum_rate)
recovery_steps = required_delta / recovery_rate
```

Định nghĩa tập zone và worst-zone estimate:

```text
zones_needing_recovery = {
    z for z in zones
    if T[z] < recovery_target_low or T[z] > recovery_target_high
}

recovery_steps = 0                              nếu tập rỗng
recovery_steps = max(recovery_steps[z] for z in zones_needing_recovery)
                                                nếu tập không rỗng
```

Bắt đầu recovery khi:

```text
recovery_steps + safety_margin_steps >= deadline_steps
```

Nếu chưa có đủ lịch sử hoặc ước lượng đã quá cũ, dùng fallback rate cố định theo hướng và đánh dấu `estimate_stale=True`; không tiếp tục dùng vô hạn một estimate cũ. TTL prototype là 72 bước (6 giờ). `safety_margin_steps` prototype là 6 bước (30 phút), theo quyết định tham số được giải thích ở phần bộ tham số.

RECOVERY không chỉ là một nhãn. Trong mode này controller phải:

- dùng `recovery_target_low/high` làm setpoint nội band;
- ramp action từ action hiện tại tới action PID recovery trong `ramp_steps`;
- ưu tiên zone tệ nhất nhưng vẫn ghi action cho tất cả zone;
- giữ AHU/pump hoạt động đủ để đạt target, thay vì chuyển ngay về action ECO;
- sau khi vượt qua target và đủ dwell time, chuyển về OCCUPIED hoặc mode trước đó.

OCCUPIED dùng PID comfort bình thường; RECOVERY dùng target nội band và ramp có chủ đích. Vì vậy A2 tạo ra thay đổi hành vi thực tế, không chỉ thêm log mode.

Công thức này là tuyến tính hóa prototype. Trên development set, cần so sánh `recovery_steps` dự đoán với thời gian thực tế:

```text
prediction_error = actual_recovery_steps - predicted_recovery_steps
```

Nếu sai số có xu hướng dương, tăng safety margin hoặc dùng fallback rate bảo thủ hơn. Không dùng holdout để chỉnh liên tục.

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
- thoát `EMPTY_SAFE` về `RECOVERY` nếu `guard_violation` hoặc `fast_drift == True`;
- chuyển sang `FROST_SAFE` khi outside/water temperature có rủi ro;
- không tắt cứng toàn bộ thiết bị chỉ vì một observation occupancy nhiễu.

`EMPTY_SAFE` không có nghĩa là mọi action bằng zero.

### Hành động của FROST_SAFE

`FROST_SAFE` là safety override:

```text
1. giữ hoặc bật hot-water circulation theo action_spec;
2. giữ supply-water temperature không thấp hơn frost_min_water_K;
3. dùng water pressure tối thiểu cần thiết để tuần hoàn;
4. không bật cooling/AHU chỉ để tối ưu comfort nếu không có nhu cầu;
5. chuyển lại RECOVERY/OCCUPIED khi frost risk biến mất.
```

`frost_min_water_K` là nhiệt độ vật lý, không phải giá trị action. Trước khi ghi vào action phải ánh xạ qua normalizer của simulator:

```text
normalized = action_normalizer.to_normalized(frost_min_water_K)
```

Sau đó kiểm tra `normalized` nằm trong `[-1, 1]` và thuộc đúng `water_indices` trong `action_spec`. `frost_min_water_K` và giới hạn pressure phải lấy từ simulator/config, không tự suy đoán theo building ID.

### Bộ tham số prototype và đơn vị

Mỗi simulator step tương đương 5 phút, vì 8.640 bước tương đương 30 ngày. Các giá trị khởi đầu:

```text
occupancy_threshold       = 1 occupant
comfort_hysteresis        = 0.25 K
mode_dwell_steps          = 12 steps (60 phút)
recovery_exit_dwell_steps = 6 steps (30 phút)
minimum_rate              = 0.01 K/step
fallback_heating_rate     = 0.01 K/step
fallback_cooling_rate     = 0.01 K/step
estimate_ttl_steps        = 72 steps (6 giờ)
safety_margin_steps       = 6 steps (30 phút)
```

`frost_min_water_K` và minimum ventilation là tham số an toàn, đọc từ config nếu có; không calibrate để lấy score tốt hơn. Nếu config không công bố frost floor, phải ghi rõ một prototype constant (ví dụ `278.15 K`) và kiểm tra nó nằm trong action range; không được tối ưu constant này theo leaderboard. Các tham số còn lại chỉ calibrate trên development set, sau đó khóa lại khi đánh giá holdout.

Các tham số còn thiếu được chốt cho prototype:

```text
lookahead_steps       = 12 steps (60 phút), chỉ là fallback khi không có schedule time
drift_horizon_steps   = 6 steps (30 phút)
ewma_alpha            = 0.20
rate_median_window_N  = 6 steps (30 phút)
ramp_steps            = 6 steps (30 phút)
```

Nguồn của `lookahead_steps` ưu tiên là schedule/metadata; giá trị 12 chỉ dùng khi gateway chỉ trả cờ `comfort_mode_soon`. Prototype chốt `safety_margin_steps = 6` (30 phút) trước khi đánh giá development để deadline trigger cần ít nhất khoảng 6 bước hồi phục ước tính; nếu margin bằng lookahead 12 thì mọi zone có recovery demand sẽ kích hoạt và estimate mất khả năng phân biệt. Không chỉnh margin theo holdout. `ewma_alpha`, `N`, `ramp_steps` và các threshold điều khiển được calibrate trên development set; `frost_min_water_K` và minimum ventilation là safety constants.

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

### Version 0 / Run A0: PID baseline

Giữ PID hiện tại và ghi nhận score.

### Version 1 / Run A1: Semantic Adapter

Chỉ tạo index có tên và log occupancy/mode. Chưa thay action.

### Version 2: Empty mode bảo thủ

Khi building trống:

- giảm reheat;
- giảm fan pressure;
- giảm hot-water demand;
- dùng eco band rộng hơn.

Không tắt cứng toàn bộ hệ thống ngay ở phiên bản đầu tiên.

Version 2 là mô tả ý tưởng; thí nghiệm đo tác động của nó là Run A2'.

### Version 3 / Run A2: Demand-triggered recovery

Gộp late-start và pre-conditioning: bắt đầu recovery khi comfort sắp bắt đầu và `recovery_steps + safety_margin_steps` lớn hơn thời gian còn lại. Guard tối thiểu của A2 chỉ gồm `guard_violation`, `fast_drift`, `recovery_exit_dwell_steps` và action shape/range validation. A2 chưa thêm EMPTY_SAFE relaxed actions, minimum-ventilation override hoặc frost override mới. Khi zone vượt guard, chuyển RECOVERY ngay lập tức. Báo cáo riêng comfort penalty của A2.

### Version 3b / Run A2': Empty-mode actions

Đây là ablation riêng để kiểm chứng H1: A1 + relaxed setpoint trong `EMPTY_SAFE` (giảm reheat/fan/water). A2' chỉ giữ action validator và các floor mà simulator tự áp đặt; chưa thêm custom supervisory comfort/frost override. Báo cáo riêng energy, carbon và comfort penalty. Không dùng A2' để chọn tham số sau khi đã mở holdout.

### Version 4 / Run A3: A1 + bounded safety layer

Kết quả Kaggle được cung cấp sau khi lập kế hoạch ban đầu cho thấy A1 đạt `0.03904`, A2 đạt `0.07872`; theo MAE scoring, thấp hơn tốt hơn, nên A2 là regression. Vì vậy A3 lấy `SupervisoryPIDPolicy` của A1 làm nền, không lấy A2 làm nền và không bật recovery A2 mặc định.

Tiến hành ablation theo thứ tự: (1) A1 đóng băng, (2) A1 + minimum-ventilation guard, (3) A1 + frost guard, (4) A1 + cả hai. Mỗi guard phải chỉ sửa actuator liên quan khi vượt điều kiện đã định nghĩa và phải log trigger, action trước/sau, thời lượng can thiệp. Tránh thay comfort/eco mode logic cùng lúc. A2 recovery được giữ làm nhánh riêng, feature flag mặc định tắt; chỉ tích hợp nếu paired dev results cải thiện metric và không gây hại đáng kể cho comfort theo climate/building.

### Version 5 / Run A4: Hysteresis và bumpless transfer

Thêm dwell time, hysteresis và quản lý PID integral khi đổi mode.

### Version 6 / Run A5: Mode-specific tuning

Điều chỉnh riêng PID gain, comfort margin, pressure limit và water setpoint cho từng mode.

## 9. Cách đánh giá

Nên dùng bảng ablation cộng dồn:

| Run | Controller | Cơ chế mới | Mục tiêu |
|---|---|---|---|
| A0 | PID | không có | baseline |
| A1 | PID + supervisory modes | `EMPTY_SAFE`/`UNOCCUPIED_ECO`, comfort band, recovery và ramp theo code A1 | empirical champion Kaggle; phân tích thành phần chưa tách |
| A2 | PID + demand-triggered recovery | guard/drift/deadline recovery; Kaggle `0.07872` vs A1 `0.03904` | regression; không dùng làm nền A3 |
| A2' | A1 | tắt eco-band/empty actions theo ablation riêng | đo riêng energy/comfort; chưa có kết quả |
| A3 | A1 | thêm ventilation/frost guards lần lượt, rồi cùng lúc | safety với can thiệp tối thiểu |
| A4 | A3 | cải thiện dwell/ramp/integral nếu evidence chỉ ra vấn đề | ổn định chuyển mode |
| A5 | PID | A4 + tuning | candidate cuối |

Ban đầu A3 được dự kiến gộp A2 và A2'. Kết quả mới khiến kế hoạch đổi: A3 bắt đầu từ A1; recovery A2 chỉ là nhánh ablation. A2' phải so sánh với chính A1 (không mặc định so với A2), để đo đóng góp của empty-mode actions.

Không dùng tất cả 30 scenario để tinh chỉnh liên tục. Nên tạo thêm scenario bằng generator và chốt một holdout cố định:

```text
development set: dùng để điều chỉnh ngưỡng
holdout set: không xem trong quá trình tuning; chỉ mở một lần cho candidate A5
```

Ghi rõ số lần holdout được mở trong báo cáo; mục tiêu là một lần cho A5, không phải kiểm tra sau mỗi vài version.

Mỗi scenario nên lưu:

```text
total reward, comfort penalty, energy cost, carbon cost,
time in each mode, number of mode switches, recovery failures, safety events
```

Báo cáo score trung bình, độ lệch chuẩn giữa các scenario, chênh lệch theo từng scenario so với A0 và số scenario cải thiện. Vì simulator deterministic, dùng so sánh paired trên cùng scenario là chính; không diễn giải bootstrap trên rollout như sai số ngẫu nhiên. Nếu cần khoảng bất định mô tả, có thể báo cáo paired bootstrap trên vector chênh lệch scenario, nhưng kết luận chính vẫn là mean paired difference và số scenario thắng/thua.

Các giả thuyết cần kiểm chứng:

```text
H1: giảm conditioning khi empty làm giảm energy/carbon
H2: A2 recovery có thể giảm comfort regret, nhưng Kaggle score hiện cho thấy tổng hiệu quả kém; cần xác định energy/comfort tradeoff trước khi dùng lại
H3: hysteresis làm giảm mode switching và action spike
H4: bounded ventilation/frost guards ngăn rủi ro vận hành mà không làm score/comfort xấu đi đáng kể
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

### Kế hoạch thực hiện sau kết quả Kaggle A2

1. Ghi lại submission ID/split và đóng băng source chính xác của A1, A2. Hiện `transfer_policy.py` trong workspace trỏ tới A2, nên không dùng nhãn branch hiện tại làm bằng chứng về artifact đã nộp.
2. Khôi phục A1 làm baseline chạy được trong evaluator. Chạy A1 và A2 trên cùng development set, cùng seed/protocol; xuất MAE đúng công thức cuộc thi, reward và components theo scenario.
3. Tạo A3 theo từng ablation: A1 → ventilation guard → frost guard → cả hai. Không tune nhiều yếu tố đồng thời; giữ toàn bộ logs can thiệp và kiểm tra tác động với các thành phố lạnh/nóng.
4. Chọn candidate theo paired MAE và số scenario thắng/thua, đồng thời đặt ngưỡng regression cho comfort/productivity. Chỉ sau khi khóa cấu hình mới chạy holdout một lần; sau đó mới nộp Kaggle.
5. Điều tra A2 độc lập: kiểm tra calibration recovery rate đối actuator thực, thời gian tới comfort schedule, occupancy metadata và trigger counts. Chỉ tích hợp lại khi ablation chỉ ra trigger nào đáng tin cậy.

KPI báo cáo cho mỗi candidate: Kaggle metric/local proxy đã khớp, scenario MAE, paired delta vs A1, comfort/productivity regret, energy, carbon, safety interventions, action saturation, mode transitions, breakdown theo climate/building. Kaggle score tổng chưa đủ để chọn guard hoặc quy nguyên nhân.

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
