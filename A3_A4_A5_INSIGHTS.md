# A3 → A4 → A5 → A6: kết quả, insight và chỉ dẫn code

Metric: trung bình theo scenario của |mean per-step reward|, càng thấp càng tốt.
Reward `r = 0.6·productivity_regret − 0.2·energy − 0.2·carbon` luôn ≤ 0, nên không có cách bù trừ;
productivity regret chỉ tính khi tòa nhà có người.

## 1. Bảng điểm

| Version | Policy (`transfer_policy.py`) | Local dev10, 1 tuần | Kaggle |
|---|---|---:|---:|
| A0 | PID | 0.130 | 0.06753 |
| A1 | supervisory PID | 0.0360 | 0.03904 |
| A2 | demand-triggered recovery | 0.139 | 0.07872 |
| A3 | `a3` / `a1_like` | 0.0361 | 0.03910 |
| A4 | `a4` / `smooth` | 0.01783 | 0.02660 |
| A5 | `a4` / `a5` | 0.01610 | 0.01489 |
| A6 (bản cũ `a6_mid`, "A5 v2") | `a4` / `a6_mid` | 12 scenario 0.01477 | 0.01568 |
| A6 | `a4` / `a6` (= `a6c_econ`) | 12 scenario 0.01344 | 0.01477 |
| A6b | `a4` / `a6b` | 12 scenario 0.01320 | **0.01449** |
| A8 | `a4` / `a8` | 12 scenario 0.01249 | chờ |

dev10 là 10 scenario cố định ([run_ablation.py:119](scripts/run_ablation.py#L119)), chọn từ các scenario PID chạy tệ nhất,
nên khoảng cách giữa các policy trên local lớn hơn trên Kaggle (PID 0.130 vs 0.068), nhưng thứ hạng khớp.

## 2. Insight từ A3

**2.1. Logic occupancy của A1 chưa bao giờ chạy.** Observation `num_occupants` là số người thô, nhưng
A1 giải mã như giá trị đã chuẩn hóa với hằng số 125
([supervisory_pid.py:105-110](smart_buildings/baselines/supervisory_pid.py#L105-L110)), nên mọi nhánh
dựa trên số người là code chết. A3 đọc đúng cả hai kiểu mã hóa
([a3_policy.py:110](smart_buildings/baselines/a3_policy.py#L110)).

**2.2. A1 thực chất = dải thoải mái 24/7 + làm mượt action.** Biến thể `a1_like`
([a3_policy.py:223](smart_buildings/baselines/a3_policy.py#L223)) chỉ giữ hai thành phần này và đạt
Kaggle 0.03910 so với A1 0.03904. Ablation local tách riêng từng phần:

| Biến thể A3 | dev10 |
|---|---:|
| `smooth_only` (lịch PID + làm mượt) | 0.0436 |
| `comfort_only` (dải 24/7, không làm mượt) | 0.1406 |
| `a1_like` (cả hai) | 0.0361 |

**2.3. Làm mượt action là yếu tố quyết định, ở mọi họ policy.** Simulator phạt nặng action giật.
Bộ lọc bậc một: [a3_policy.py:170](smart_buildings/baselines/a3_policy.py#L170),
[a4_policy.py:360](smart_buildings/baselines/a4_policy.py#L360).

| Họ | Không làm mượt | Có làm mượt |
|---|---:|---:|
| PID / A3 | 0.130 | 0.044 |
| A4 | 0.110 (n=7) | 0.018 |

Mọi hướng sau (MPC, RL) đều cần lớp làm mượt hoặc giới hạn tốc độ thay đổi action.

**2.4. Kaggle gần như không có nhiễu.** A1 và A3 lệch 0.00006, nên chênh lệch ≥ 0.001 giữa hai bài nộp là thật.

**2.5. A3 là mốc rollback.** Đổi `SUBMISSION_POLICY = "a3"`, `SUBMISSION_VARIANT = "a1_like"` trong
[transfer_policy.py:22-23](smart_buildings/baselines/transfer_policy.py#L22-L23) để quay lại bản 0.039.

## 3. Nguyên nhân gốc: zone bị thiếu gió (dẫn tới A4)

- PID/A1 điều khiển mỗi AHU theo nhiệt độ **trung bình** các zone và tắt AHU khi trung bình nằm trong dải
  ([pid.py:235-249](smart_buildings/baselines/pid.py#L235-L249)). Zone lạnh hoặc nóng lệch khỏi trung bình bị bỏ mặc.
- AHU tắt thì áp suất tĩnh = 0 ([air_handler.py:229](smart_buildings/smart_control/simulator/air_handler.py#L229)),
  VAV gần như không có gió, và nhiệt reheat tỷ lệ với lưu lượng gió, nên zone không được sưởi.
- Reheat bị chặn bởi nhiệt độ cấp tối đa 35 °C ([vav.py:369](smart_buildings/smart_control/simulator/vav.py#L369)),
  nên muốn sưởi mạnh phải tăng gió (dual-max).
- AHU chỉ làm mát được (supply = min(mixed, setpoint)); mọi nhiệt sưởi đến từ reheat bằng nước nóng.

Đo bằng [sysid_probe.py](scripts/sysid_probe.py) dưới `a1_like`, các bước có người:

| Scenario | Zone-step ngoài dải | Quan sát |
|---|---:|---|
| denver_8 | 60% | 73% bước zone lạnh rơi vào lúc AHU tắt |
| fairbanks_1 | 52% (lạnh) | damper chỉ 0.43 khi zone lạnh: thiếu dual-max |
| phoenix_4 | 84% | chỉ vượt khoảng 0.2 K: lỗi do điều khiển theo trung bình |

Mô hình nhiệt tuyến tính bậc một dự báo 1 giờ kém hơn persistence (Denver 1.34 K vs 0.48 K),
nên MPC/RLS được hoãn.

## 4. A4: controller cấp zone, dual-max

Lớp `A4Policy` trong [a4_policy.py](smart_buildings/baselines/a4_policy.py):

| Thành phần | Code | Ý nghĩa |
|---|---|---|
| PI từng zone | [a4_policy.py:279-283](smart_buildings/baselines/a4_policy.py#L279-L283) | nhu cầu sưởi/làm mát riêng từng zone, tích phân chặn trong [0, 1] |
| Dual-max | [a4_policy.py:287-293](smart_buildings/baselines/a4_policy.py#L287-L293) | reheat trước ở gió tối thiểu, sau đó mới tăng gió tới `heat_damper_max` |
| AHU chạy khi có zone cần | [a4_policy.py:303-307](smart_buildings/baselines/a4_policy.py#L303-L307) | không còn tắt AHU theo trung bình; có `run_hold_steps` chống nhấp nháy |
| Trim & respond áp suất | [a4_policy.py:311-317](smart_buildings/baselines/a4_policy.py#L311-L317) | giữ áp suất ở sàn 200 Pa, chỉ tăng khi damper bão hòa |
| Reset SAT | [a4_policy.py:319-332](smart_buildings/baselines/a4_policy.py#L319-L332) | làm lạnh vừa đủ cho zone nóng nhất |
| Economizer | [a4_policy.py:334-340](smart_buildings/baselines/a4_policy.py#L334-L340) | trộn khí ngoài khi trời mát hơn khí hồi |
| Vòng nước nóng | [a4_policy.py:342-354](smart_buildings/baselines/a4_policy.py#L342-L354) | 350 K khi có zone cần sưởi, 310 K khi không |
| Làm mượt | [a4_policy.py:360-366](smart_buildings/baselines/a4_policy.py#L360-L366) | alpha riêng cho action zone và action AHU |

Kết quả dev10, 1 tuần:

| Biến thể | dev10 | Ghi chú |
|---|---:|---|
| `default` (alpha AHU 0.5, zone 1.0) | 0.0532 | dao động ở khí hậu nóng |
| `no_smooth` | 0.1104 (n=7) | |
| **`smooth`** (alpha AHU 1/6, zone 1/3) | **0.0178** | thắng A1 ở 10/10 scenario; productivity regret ≈ 0 |

Với A4 smooth, gần như toàn bộ phần mất điểm còn lại là năng lượng và carbon; Fairbanks_1 (0.077)
chiếm khoảng 43% tổng, chủ yếu do sưởi gas.

## 5. A5: setback khi tòa nhà trống

**Thay đổi so với A4 smooth.** Cùng lớp `A4Policy`, chỉ thêm chế độ `band_policy="occupancy"` trong
`_band` ([a4_policy.py:212-242](smart_buildings/baselines/a4_policy.py#L212-L242)):

- Ngoài giờ lịch (`comfort_mode_now` và `comfort_mode_soon` đều tắt) **và** không có người:
  nới dải thêm `setback_k` mỗi phía, không vượt eco window.
- Có người (kể cả ngoài giờ lịch): giữ dải thoải mái.

Biến thể `a5` = `smooth` + `band_policy="occupancy"` + `setback_k=3.0`
([a4_policy.py:413](smart_buildings/baselines/a4_policy.py#L413)). Mọi phần khác giữ nguyên.

Ablation trên nền `smooth`, dev10, 1 tuần
(log: `results/ablation/a5_dev10_week_part1.log`, `results/ablation/a5_dev10_week2.log`):

| Biến thể | dev10 | Kết luận |
|---|---:|---|
| `smooth` (A4) | 0.01783 | mốc |
| `s_sb1` (setback 1 K) | 0.01686 | tốt hơn |
| `s_sb2` (2 K) | 0.01638 | tốt hơn |
| **`s_sb3` (3 K) = `a5`** | **0.01610** | chọn: tốt hơn hoặc bằng ở 10/10 scenario |
| `s_sb5` (tới eco window) | 0.01605 | hòa, nhưng tăng regret ở fairbanks_1 (0.0759 vs 0.0732) |
| `s_sb3_w330` | 0.01607 | nước 330 K gần như không tác dụng |
| `s_sb3_dmin05` | 0.01625 | xấu hơn |
| `s_water330` | 0.01778 | không tác dụng |
| `s_dmin05` (gió tối thiểu 5%) | 0.01791 | xấu hơn |
| `s_margin01` (biên 0.1 K) | xấu hơn ở 3/3 scenario đã chạy | biên 0.3 K hợp lý |

So sánh theo scenario:

| Scenario | A4 smooth | A5 | Thay đổi |
|---|---:|---:|---:|
| fairbanks_1 | 0.07683 | 0.07315 | −4.8% |
| phoenix_5 | 0.01758 | 0.01662 | −5.5% |
| denver_8 | 0.01215 | 0.00981 | −19% |
| phoenix_6 | 0.01148 | 0.01101 | −4.1% |
| singapore_1 | 0.00576 | 0.00538 | −6.6% |
| singapore_4 | 0.00718 | 0.00682 | −5.0% |
| atlanta_8 | 0.01327 | 0.00924 | −30% |
| fairbanks_7 | 0.01308 | 0.00920 | −30% |
| phoenix_4 | 0.01345 | 0.01267 | −5.8% |
| singapore_7 | 0.00755 | 0.00706 | −6.5% |
| **Trung bình** | **0.01783** | **0.01610** | **−9.7%** |

dev10 vừa dùng để chọn biến thể (12 biến thể đã thử), nên trước khi nộp ước tính Kaggle chỉ tốt hơn A4
khoảng 5–10%. Thực tế tốt hơn nhiều (Mục 5.1).

### 5.1. Điểm Kaggle và kiểm định ngoài dev10

**Kaggle: A5 = 0.01489, giảm 44% so với A4 (0.02660).** Đây là bước tiến lớn nhất từ trước đến nay, và lớn
hơn hẳn mọi ước tính local:

| Tập | A4 smooth | A5 | Thay đổi |
|---|---:|---:|---:|
| dev10 (10 scenario khó) | 0.01783 | 0.01610 | −9.7% |
| Kiểm định 20 scenario ngoài dev10 | 0.00860 | 0.00702 | −18.5% |
| **Kaggle** | **0.02660** | **0.01489** | **−44%** |

Tập kiểm định là 20 scenario training không thuộc dev10, phủ đủ 5 khí hậu
(log: `results/ablation/holdout20_week.log`). A5 tốt hơn A4 ở **20/20** scenario, mức giảm từ 4% tới 49%;
giảm mạnh nhất ở các tòa nhà trống nhiều (atlanta_2 −49%, denver_7 −44%, phoenix_1 −42%, fairbanks_4 −40%).

**Hiệu chỉnh mới.** Tỷ lệ Kaggle/dev10 đi từ 1.49 (A4) xuống 0.92 (A5): tập ẩn thưởng cho tiết kiệm lúc
tòa nhà trống mạnh hơn dev10 nhiều. Khả năng là tập ẩn có tỷ lệ thời gian trống cao hơn hoặc chạy dài hơn
1 tuần. Hệ quả: dev10 chỉ dùng để biết **hướng** đúng hay sai, không dùng để đoán **độ lớn**; mọi hướng giảm
năng lượng lúc trống đáng được ưu tiên.

### 5.2. A5 còn mất điểm ở đâu

Chẩn đoán theo thiết bị ([diagnose_a5.py](scripts/diagnose_a5.py), dev10, 1 tuần; kết quả
`results/ablation/diagnose_a5.json`). Mỗi ô là phần đóng góp vào điểm, đã chia theo lúc có người / lúc trống:

| | Quạt | Máy lạnh | Bơm | Gas | Năng suất | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Có người (~39% số bước) | 0.00037 | 0.00374 | 0.00029 | 0.00315 | 0.00156 | 0.00911 |
| **Trống** (~61% số bước) | 0.00029 | 0.00175 | 0.00034 | **0.00460** | 0 | **0.00698** |

- **43% điểm còn lại của A5 rơi vào lúc tòa nhà trống**, khi năng suất không bị phạt. Gas lúc trống là ô lớn
  nhất bảng, gần như toàn bộ từ Fairbanks (fairbanks_1 trống: gas 0.0325).
- **Khung eco đang chặn setback.** Mọi scenario dùng comfort 294–297 K, eco 289–298 K. Setback 3 K của A5 bị
  cắt ở eco, nên phía làm mát chỉ nới được +1 K (297 → 298 K). Ở Phoenix AHU vẫn chạy 94–97% thời gian,
  máy lạnh lúc trống chiếm khoảng 1/3 điểm. Reward không phạt nhiệt độ lúc trống, nên khung eco chỉ là
  setpoint đêm mặc định của tòa nhà, không phải ràng buộc của metric.
- **Lò hơi chạy theo AHU.** Code A5 bật lò khi có zone cần sưởi **hoặc** khi bất kỳ AHU nào chạy
  ([a4_policy.py:354](smart_buildings/baselines/a4_policy.py#L354)), kể cả khi chỉ đang làm mát.
- Cờ `comfort_mode_soon` chỉ báo trước 1 giờ
  ([environment.py:1341-1345](smart_buildings/smart_control/environment/environment.py#L1341-L1345)), nên
  setback càng sâu thì càng cần bắt đầu hồi nhiệt sớm hơn để tránh phạt năng suất buổi sáng.

### 5.3. Hướng đã loại: gió cấp lạnh nhất khi trời nóng (cold-SAT)

Ý tưởng: khi ngoài trời nóng hơn khí hồi, AHU phải làm mát ít nhất 30% khí ngoài cho mỗi m³ gió, nên dùng
gió cấp lạnh nhất để cần ít gió nhất. Biến thể `a5_cs_noheat` (chỉ bật khi không zone nào của AHU đang sưởi):

| Tập | A5 | `a5_cs_noheat` | Kết luận |
|---|---:|---:|---|
| dev10 | 0.01610 | 0.01590 (−1.2%) | thắng nhẹ ở Phoenix/Singapore |
| Kiểm định 20 scenario | 0.00702 | 0.00703 (±0) | **tệ hơn A5 quá 2% ở 10/20 scenario** |

Tệ nhất: atlanta_2 +14%, fairbanks_4 +11%, denver_7 +11%, phoenix_1 +8%; tốt nhất: singapore −3 đến −6%.
Chỗ thua trùng đúng các tòa nhà mà setback của A5 giúp nhiều nhất (trống lâu). Giải thích: lúc trống dải
nhiệt đã rộng, gió lạnh nhất làm zone ở gió tối thiểu bị lạnh quá rồi phải sưởi lại. **Không nộp.**
*Cập nhật A6:* lý do sâu hơn là lỗi đọc nhiệt độ ngoài trời (Mục 6.1): điều kiện "ngoài trời nóng hơn" luôn
đúng, nên biến thể này thực chất là "luôn dùng gió cấp lạnh nhất", ở mọi khí hậu. Bài học:
một hướng thắng trên dev10 vẫn có thể là "tốt nơi này, tệ nơi kia"; luôn kiểm định ngoài dev10 với tiêu
chí không scenario nào tệ đi quá 2%.

**Hiệu chỉnh local–Kaggle sau khi có điểm A4.** A1→A4 giảm 50% trên dev10 nhưng chỉ 32% trên Kaggle
(0.03904 → 0.02660); tỷ lệ Kaggle/dev10 tăng từ khoảng 1.08 (A1) lên 1.49 (A4). Phần lợi của A4 đến từ
các scenario khó của dev10, còn tập ẩn có phần mất điểm mà dev10 không phủ (nhiều khả năng là năng lượng
nền ở các scenario dễ). Vì vậy cần kiểm định trên cả 30 scenario training trước khi tin một mức cải thiện.

**Hạn chế còn lại.** Fairbanks_1 vẫn 0.073, khoảng 45% tổng dev10 (chẩn đoán chi tiết ở Mục 5.2). Tòa nhà phải sưởi gần như liên tục
và AHU luôn trộn ít nhất 30% khí ngoài (recirculation tối đa 0.7), nên mỗi giờ AHU chạy trong giá lạnh đều tốn gas.

## 6. A6: các hướng đã thử, lỗi nhiệt độ ngoài trời và hướng mới

Mốc so sánh: A5 trên 12 scenario phân tầng theo khí hậu (3 Fairbanks, 3 Phoenix, 2 Singapore, 2 Denver,
2 Atlanta; trộn dev10 và tập kiểm định), 1 tuần, trung bình **0.01368**.

### 6.1. Lỗi: nhiệt độ ngoài trời bị đọc thành khoảng 3000 K (có từ A4)

Observation trả nhiệt độ phòng **đã chuẩn hóa** (−0.2 tương ứng 294 K) nhưng nhiệt độ ngoài trời là **Kelvin thô**
(Fairbanks 272.5 K, Phoenix 306 K, Singapore 301 K). `_outside_temp` lại giải chuẩn hóa thêm một lần
(`obs·10 + 295`), cho khoảng 3000 K
([a4_policy.py:251-258]({A}#L251-L258)). Hậu quả với A4 và A5:

- **Economizer chưa bao giờ chạy** ([a4_policy.py:337]({A}#L337)): không bao giờ "ngoài trời mát hơn khí hồi",
  nên không lần nào dùng gió trời mát để làm mát miễn phí.
- **Cold-SAT luôn bật** (Mục 5.3): "ngoài trời nóng hơn" luôn đúng.
- **Mọi điều kiện theo nhiệt độ ngoài trời đều vô hiệu**, kể cả điều kiện chặn setback sâu khi trời quá lạnh
  (Mục 6.4): kết quả có điều kiện trùng tới 5 chữ số với bản không điều kiện.

Sửa bằng tùy chọn `oat_fix` (giá trị > 150 coi là Kelvin, còn lại giải chuẩn hóa như cũ, nên vẫn đúng nếu môi
trường chấm khác local). Mặc định tắt để A5 tái lập đúng như bản đã nộp. Bài học: **kiểm tra giá trị vật lý
của mọi tín hiệu policy đọc**, đừng tin metadata chuẩn hóa; unit test cũ không bắt được lỗi vì dùng observation
giả đã chuẩn hóa.

### 6.2. Từng thành phần, thêm riêng vào A5

Log: `results/ablation/a6_parts12.log`, `results/ablation/a6_fast12.log`. Các lượt này chạy **trước** khi sửa lỗi 8.1.

| Biến thể | 12 scenario | So với A5 | Kết luận |
|---|---:|---|---|
| `a6_boiler`: lò chỉ bật khi có zone cần sưởi | 0.01368 | giống hệt tới 5 chữ số | không tác dụng: lò không tốn gas khi không van sưởi nào mở |
| `a6_wreset`: nước nóng 330–350 K theo nhu cầu sưởi | 0.01366 | **không scenario nào tệ hơn**; atlanta_2 −2.6%, denver_7 −3% | giữ |
| `a6_pre2`: hồi nhiệt sớm 2 giờ mọi ngày | 0.01405 | tệ hơn ở 7/12 (atlanta_2 +22%, denver_7 +17%) | loại |
| `a6_lo8x`: setback phía sưởi xuống 286 K, trần 298 K | 0.01396 | tốt hơn ở 7/12 (phoenix_1 −30%, atlanta_8 −16%, denver_8 −15%), fairbanks_1 +12% | hướng đúng, cần sửa hồi nhiệt |
| `a6_mid` = nộp Kaggle dưới tên "A5 v2": setback 5 K không trần + hồi nhiệt 2 giờ + lò + nước | 0.01477 | tệ hơn ở 9/12 (phoenix_5 +45%, singapore_4 +35%) | loại |
| `a6_all`: như trên, setback 8 K | 0.01496 | tệ hơn ở 8/12 | loại |

Nguyên nhân "A5 v2" tệ đi đã tách được:

- **Nới phía nóng vượt khung eco** (lên 302 K) làm hỏng khí hậu nóng: tường, sàn tích nhiệt ban đêm, sáng ra máy
  lạnh kéo không kịp (phạt năng suất phoenix_5 từ 0.0002 lên 0.0051) và tốn điện hơn. Khung eco không bị phạt
  trong reward nhưng có giá trị vật lý.
- **Hồi nhiệt sớm cố định** tốn năng lượng mọi ngày, mọi phòng, kể cả khi phòng chưa nguội.

### 6.3. Setback sâu là trao đổi: năng lượng ban đêm đổi lấy phạt buổi sáng

Tách điểm của `a6_lo8x` theo trọng số reward (0.2 năng lượng, 0.2 CO2, 0.6 năng suất); tổng khớp với điểm đo:

| Scenario | Tiết kiệm năng lượng + CO2 | Phạt năng suất tăng thêm | Phạt / tiết kiệm | Điểm |
|---|---:|---:|---:|---:|
| atlanta_8 | 0.00256 | 0.00114 | 45% | −16% |
| denver_8 | 0.00266 | 0.00120 | 45% | −15% |
| fairbanks_2 | 0.00430 | 0.00336 | 78% | −3.5% |
| fairbanks_1 | 0.00928 | 0.01836 | **200%** | +12% |

- Phạt năng suất tăng ở **mọi** scenario có sưởi ban đêm (atlanta_8 gấp 5, denver_8 gấp 3.5, fairbanks_1 từ 0.023
  lên 0.054), không chỉ Fairbanks. Ngay cả nơi thắng, phạt buổi sáng ăn mất gần nửa phần tiết kiệm.
- Gốc là **hồi nhiệt không kịp**: `comfort_mode_soon` chỉ báo trước 1 giờ, còn từ 286 K về 294 K cần lâu hơn,
  càng lạnh càng lâu (nhiệt sưởi bị giới hạn bởi gió cấp 35 °C và ít nhất 30% gió ngoài).
- Hồi nhiệt sớm cố định (`a6_pre2`) là sai cách. Cái cần là bắt đầu **đúng lúc**, theo mức phòng đang lạnh và
  tốc độ sưởi thực tế. Nếu làm được, phần lớn tiết kiệm được giữ lại, và fairbanks_1 chuyển từ thua sang thắng.
- Scenario không có sưởi ban đêm (phoenix_5, Singapore) không đổi, nên hướng này an toàn cho khí hậu nóng.

### 6.4. Kết quả sau khi sửa lỗi nhiệt độ ngoài trời

Log `results/ablation/a6c_fix12.log`, 12 scenario, A5 = 0.01368:

| Biến thể | 12 scenario | Tệ hơn A5 > 2% | Nổi bật |
|---|---:|---|---|
| **`a6c_econ`** = A5 + `oat_fix` (= `a6` đã build) | **0.01344** (−1.8%) | **không** | fairbanks_4 −27%, phoenix_8 −24%, atlanta_2 −24%, denver_7 −10% |
| `a6c_lo8_t263` (+ setback phía sưởi 286 K khi ngoài trời ≥ −10 °C) | 0.01317 (−3.7%) | fairbanks_1 +3.4% | atlanta_2 −36%, phoenix_1 −36%, fairbanks_4 −39% |
| `a6c_lo8_t263_wr` (+ nước nóng theo nhu cầu) | **0.01315** (−3.9%) | fairbanks_1 +3.5% | |
| `a6c_lo8_t273_wr` (ngưỡng 0 °C) | 0.01318 | fairbanks_1 +3.9% | |

- Economizer chỉ có tác dụng ở nơi có đêm/mùa mát (Atlanta, Denver, Phoenix mùa đông, Fairbanks mùa chuyển);
  phoenix_5 và Singapore không đổi vì không bao giờ mát hơn khí hồi.
- Điều kiện nhiệt độ ngoài trời nay đã có tác dụng: fairbanks_1 từ +12% xuống +3.5%, nhưng vẫn bị phạt buổi sáng
  (0.034 so với 0.023 của A5) vì nhiệt độ ngoài trời lúc đêm nhiều khi trên −10 °C. Optimal start là cách sửa gốc.

### 6.5. Optimal start

Hồi nhiệt bắt đầu khi thời gian còn lại tới `morning_start_hour` nhỏ hơn
(294.3 K − nhiệt độ phòng lạnh nhất) / tốc độ ấm lên + biên an toàn; tốc độ ấm lên (K/giờ, khởi đầu 1.5) học online
trong lúc hồi nhiệt (`_optimal_start` trong [a4_policy.py](smart_buildings/baselines/a4_policy.py)). Log `results/ablation/a6d_os12.log`:

| Biến thể | 12 scenario | Tệ hơn A5 > 2% | fairbanks_1 (A5 0.07315) |
|---|---:|---|---:|
| **`a6d_os`** = `a6b` (setback 8 K, biên 15 phút) | **0.01320** (−3.5%) | **không** | **0.07245** |
| `a6d_os_m05` (biên 30 phút) | 0.01324 (−3.2%) | không | 0.07233 |
| `a6d_os5` (setback 5 K) | 0.01381 (+0.9%) | fairbanks_1 | 0.07734 |

- Optimal start sửa được fairbanks_1: phạt năng suất 0.026 (so với 0.034 khi chỉ có điều kiện nhiệt độ ngoài trời),
  và lần đầu một bản setback sâu thắng A5 ở fairbanks_1.
- Đổi lại nó hồi nhiệt sớm hơn cần thiết ở khí hậu ôn hòa: atlanta_2 0.0019 (bản không optimal start 0.0014),
  phoenix_1 0.0031 (0.0024). Nghi do tốc độ khởi đầu thận trọng và vẫn hồi nhiệt vào sáng ngày không có lịch.
- `a6d_os5` tệ hơn `a6d_os` ở fairbanks_1 là bất thường, cần xem lại trước khi tin hướng setback nông hơn.

**Kaggle so với local 12 scenario** (mốc A5: Kaggle 0.01489, local 0.01368):

| Bản | Local 12 scenario | Kaggle | Thay đổi local | Thay đổi Kaggle |
|---|---:|---:|---:|---:|
| `a6_mid` ("A5 v2") | 0.01477 | 0.01568 | +8.0% | +5.3% |
| `a6` = A5 + sửa đọc nhiệt độ ngoài trời | 0.01344 | 0.01477 | −1.7% | −0.8% |
| **`a6b`** = `a6` + setback sâu phía sưởi + optimal start + nước nóng | 0.01320 | **0.01449** | −3.5% | −2.7% |

- **Thứ hạng khớp 4/4** (A5, a6_mid, a6, a6b): bộ 12 scenario phân tầng đáng tin để chọn hướng.
- **Độ lớn khác nhau theo loại thay đổi.** Economizer: Kaggle chỉ được khoảng nửa mức local (−0.8% so với −1.7%),
  có lẽ tập ẩn ít đêm mát hơn bộ 12 scenario. Setback sâu + optimal start (a6 → a6b): Kaggle −1.9%, local −1.8%,
  gần bằng nhau, phù hợp với nhận xét ở Mục 5.1 rằng tập ẩn thưởng mạnh cho tiết kiệm lúc trống.

### 6.6. A7: nới trần làm mát lúc trống, có optimal start làm mát (đã loại)

Optimal start đối xứng: học tốc độ kéo nhiệt độ phòng nóng nhất xuống (K/giờ) và bắt đầu làm mát kịp trước giờ có
người (`_cool_need_h` trong [a4_policy.py](smart_buildings/baselines/a4_policy.py)). Log `results/ablation/a7_osc12.log`
(lượt dừng giữa chừng, `a7_osc_305` chưa chạy):

| Scenario | a6b | `a7_osc_298` (trần 298 K) | `a7_osc_302` (trần 302 K) |
|---|---:|---:|---:|
| phoenix_5 | 0.01666 | 0.01672 | **0.02464 (+48%)** |
| singapore_4 | 0.00685 | 0.00697 | **0.00968 (+41%)** |
| singapore_8 | 0.00843 | 0.00847 | 0.00929 (+10%) |
| khí hậu lạnh, ôn hòa | | như a6b | như a6b |

- Lần thứ hai (sau `a6_mid`) nới phía làm mát lúc trống làm hỏng khí hậu nóng, kể cả khi đã có optimal start.
- Không chỉ phạt năng suất tăng (phoenix_5 0.0004 lên 0.0045): **năng lượng cũng tăng** (0.067 lên 0.089). Để phòng
  nóng lên rồi kéo xuống tốn hơn giữ nó ở 298 K: nhiệt tích vào tường, sàn phải lấy ra cùng lúc lúc sáng, khi dampers
  bão hòa thì áp suất tĩnh bị đẩy lên (quạt tốn), và AHU phải chạy hết công suất với 30% gió ngoài.
- **Kết luận cứng:** ở khí hậu nóng, giữ trần làm mát lúc trống ở khung eco (298 K). Phần làm mát còn lại ở
  Phoenix/Singapore phải giảm bằng cách khác (Mục 6.7).

### 6.7. Gas ở Fairbanks đi đâu (đo trên a6b)

[diagnose_gas.py](scripts/diagnose_gas.py) ghi từng lần simulator tính nhiệt reheat của VAV và tách ở nhiệt độ phòng:
phần **sưởi gió cấp** (đưa gió cấp có ≥ 30% gió ngoài lên bằng nhiệt độ phòng) và phần **phòng thật sự nhận**
(trên nhiệt độ phòng). Gas = nhiệt coil + thất thoát bồn + nạp bồn; thất thoát bồn < 0.5 kW, không đáng kể.
Log `results/ablation/diagnose_gas.log`, kW trung bình 1 tuần:

| Scenario | Ngoài trời | Gas | Sưởi gió cấp | Phòng nhận | Gas lúc trống |
|---|---:|---:|---:|---:|---:|
| fairbanks_1 | −26 °C | 190 | 93 (49%) | 96 | 115 (60%) |
| fairbanks_2 | −13 °C | 154 | 64 (41%) | 90 | 96 (62%) |
| fairbanks_4 | +12 °C | 9 | 2 | 6 | 6 |

- Gần nửa gas ở khí hậu lạnh chỉ để bù gió cấp lạnh. Lúc có người tỉ lệ sưởi gió cấp / phòng nhận ≈ 1.07, sát giới hạn
  lý thuyết với gió ra tối đa 35 °C (khoảng 1.0). **Lúc trống tỉ lệ 0.91 trong khi lý thuyết ở 286 K chỉ khoảng 0.5**:
  khi hồi nhiệt damper mở tới 50%, nhiều gió làm gió ra nguội hơn 35 °C nên phải sưởi nhiều gió ngoài hơn.
- **Không hạ được gió tối thiểu**: simulator chặn damper ≥ 10%
  ([vav.py:497](smart_buildings/smart_control/simulator/vav.py#L497)); điều này giải thích vì sao `dmin05` (Mục 5)
  không có tác dụng.
- Đòn bẩy còn lại: sưởi bằng **ít gió nhất, gió ra nóng nhất** (giảm `heat_damper_max`, tăng phần reheat trước khi tăng
  gió, giữ nước nóng tối đa khi trời lạnh). Đang thử ở lượt A8 (`a8_*`).

### 6.8. A8: từng quy tắc trên nền a6b

Log `results/ablation/a8_*.log` (12 lượt đầu lỗi hết RAM khi chạy 6 tiến trình, đã chạy lại với 2–4 tiến trình):

| Biến thể | Kết quả so với a6b | Kết luận |
|---|---|---|
| **`a8_wkend`**: optimal start không hồi nhiệt trước sáng thứ Bảy, Chủ Nhật | **−5.3%** trên 12 scenario, **tốt hơn ở 12/12**: atlanta_2 −24%, phoenix_1 −21%, fairbanks_4 −13%, denver_7 −11%, fairbanks_1 −5.3% | **= A8** |
| `a8_csat`: gió cấp lạnh nhất khi ngoài trời nóng hơn khí hồi > 1 K, chỉ lúc có người | −0.6%; singapore_8 −5.9%, phoenix_5 −3.1%, nhưng denver_7, phoenix_1 +2.3% | chưa giữ; lần đầu chạm được khí hậu nóng |
| `a8_reheat08`, `a8_wcold` | ±0.1% | không tác dụng |
| `a8_hresp`: tăng áp gió khi van sưởi bão hòa dưới −10 °C | fairbanks_2 **+120%** | loại |
| `a8_hdmax03`: damper tối đa khi sưởi 0.3 | atlanta_8 +43%, fairbanks_1 +48%, fairbanks_2 +38% (phạt năng suất tăng mạnh) | loại |

- Optimal start của a6b sưởi lại tòa nhà mỗi sáng cuối tuần dù không ai đến; bỏ đi là lợi lớn nhất của vòng này.
  Biến `dow_*` khớp 100% với lịch (thứ Hai–Sáu có lịch, thứ Bảy, Chủ Nhật không; kiểm trên fairbanks_1).
- Ở khí hậu lạnh việc sưởi đang **bị giới hạn bởi lưu lượng gió**: bớt gió làm phòng lạnh (phạt năng suất), còn tăng áp
  gió thì tốn gas nhiều hơn phần phạt giảm được. Hiệu suất sưởi lúc có người đã sát giới hạn vật lý (Mục 6.7).

### 6.9. Hướng tiếp theo sau A8

Đã xong: sửa đọc nhiệt độ ngoài trời, setback sâu phía sưởi với optimal start, nước nóng theo nhu cầu.
Đã loại: hồi nhiệt cố định, nới phía làm mát lúc trống (2 lần), tắt lò theo AHU (không tác dụng).

1. **Máy lạnh lúc có người ở khí hậu nóng** (61–68% điểm của phoenix_5, Singapore; chưa hướng nào chạm tới):
   cold-SAT với điều kiện đúng (ngoài trời thật sự nóng hơn khí hồi, chỉ lúc có người, không zone nào đang sưởi);
   giảm biên an toàn phía trên dải thoải mái (0.3 K) để phòng không bị làm mát hơn mức cần.
2. **Tinh chỉnh optimal start**: không hồi nhiệt vào ngày không có lịch; tốc độ sưởi khởi đầu cao hơn
   (atlanta_2: 0.0019 có optimal start, 0.0014 khi không).
3. **Gas lúc có người ở Fairbanks** (fairbanks_1 vẫn khoảng 0.072, hơn nửa tổng 12 scenario).
4. **Setback trong giờ có lịch khi không có người**: cần đo trước tỉ lệ bước như vậy.

### 6.10. Hướng A và B sau A8 (đang chạy)

Cấu trúc điều khiển A8 dựa trên luật và PID có sàn vật lý ước tính khoảng 0.0115 local (12 scenario), so với A8 0.01249.
Chỉnh luật thêm chỉ còn tối đa khoảng 8%, nên thử hai hướng khác:

| Hướng | Nội dung | Trạng thái |
|---|---|---|
| A | Tối ưu hộp đen 16 tham số của A8 bằng chiến lược tiến hóa, mô phỏng trong vòng lặp ([scripts/optimize_a8.py](scripts/optimize_a8.py)). 6 scenario huấn luyện, 1152 bước, mục tiêu là trung bình tỉ lệ điểm so với A8 | Đang chạy (20 thế hệ, khoảng 14 phút mỗi thế hệ). Thế hệ 0: chưa ứng viên nào thắng baseline (1.0001) |
| B | Điều khiển dự báo (MPC) với mô hình nhiệt học online; trước hết kiểm sai số dự báo so với "giữ nguyên nhiệt độ" | Chưa bắt đầu |

Baseline A8 trên 6 scenario huấn luyện (1152 bước): fairbanks_1 0.05109, fairbanks_2 0.03218, phoenix_5 0.01624,
denver_8 0.00975, atlanta_8 0.00952, singapore_4 0.0068, trung bình 0.02093.
Kết quả cuối (nếu có) phải kiểm lại trên các scenario còn lại và holdout trước khi nộp.

## 7. Quy tắc khi thử hướng mới

- Giữ lớp làm mượt; so sánh paired trên đúng dev10 rồi mới nộp.
- Kiểm tra giá trị vật lý của mọi tín hiệu mới mà policy đọc (Mục 6.1), trên observation thật chứ không chỉ observation giả của unit test.
- Mỗi thay đổi lớn: tách từng thành phần trước khi gộp; một bản gộp chưa kiểm định có thể giấu thành phần gây hại (Mục 6.2).
- Chọn biến thể xong phải kiểm định trên 20 scenario ngoài dev10; chỉ nộp khi không scenario nào tệ hơn
  mốc quá 2%. Ưu tiên hướng tiết kiệm lúc tòa nhà trống: Kaggle khuếch đại loại lợi này (Mục 5.1).
- Không ghi nhớ occupancy giữa các scenario: lần chạy lại cuối dùng seed occupancy khác.
  Nhận dạng hệ thống trong cùng một scenario thì an toàn.
- Mỗi lần nộp: chọn biến thể trong [transfer_policy.py](smart_buildings/baselines/transfer_policy.py),
  build zip bằng `python scripts/build_a3_kit.py --output <tên>-kit.zip`, upload thành Kaggle Dataset,
  kiểm tra cell 2 của notebook in đúng `Submission: <policy> <variant> <kwargs>`.

## 8. Chạy lại

```bash
# unit test
PYTHONPATH=. python -m unittest smart_buildings.baselines.a4_policy_test smart_buildings.baselines.a3_policy_test
# ablation dev10, 1 tuần mỗi scenario
PYTHONPATH=. python -u scripts/run_ablation.py --policies a4:smooth a4:a5 \
    --scenarios dev10 --steps 2016 --workers 5 --out results/ablation/check.json
# kiểm định 20 scenario ngoài dev10 (danh sách đầy đủ ở đầu results/ablation/holdout20_week.log)
PYTHONPATH=. python -u scripts/run_ablation.py --policies a4:smooth a4:a5     --scenarios building_train_1/atlanta_2 building_train_1/denver_7 ... --steps 2016 --workers 6
# chẩn đoán A5 theo thiết bị, có người / trống
PYTHONPATH=. python -u scripts/diagnose_a5.py --variant a5 --workers 6
# chẩn đoán năng lượng / nhận dạng hệ thống
PYTHONPATH=. python scripts/diagnose_energy.py
PYTHONPATH=. python scripts/sysid_probe.py --scenarios building_train_2/denver_8
```
