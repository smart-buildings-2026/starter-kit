# Bàn giao đánh giá policy Smart Buildings trong 3 ngày

Người 2 bàn giao ngày **02/12/2026** và nhận kết quả từ Người 3 hoặc agent hỗ trợ.

Mục tiêu là đo xem **BC + eco shutdown hiện tại thắng hoặc thua ở kịch bản nào, vì sao**, rồi dùng cùng bộ benchmark để đo phần cải thiện của **Residual RL**. Người 3 có thể chạy toàn bộ đối chứng và phân tích kết quả hiện tại trong khi Người 2 dựng wrapper và huấn luyện pilot RL.

## 1. Policy và kết quả đang có

| Bằng chứng | Kết quả | Dùng để làm gì |
| --- | --- | --- |
| Kaggle, lần nộp đầu theo kết quả Người 2 cung cấp | **0.05909** | Mốc so sánh các lần nộp trên cùng leaderboard. Người 2 bổ sung URL, version notebook và ngày giờ nộp vào manifest khi bàn giao. |
| Log gateway trên `building_train_1 / atlanta_2` | Tổng reward **−268.43**, mean reward **−0.0311** trên **8.641 bước**, 619 giây | Kiểm tra một kịch bản public thuộc split train. Baseline `pid_water` trong repo ghi **−208.21** cho 8.640 bước. Cần chạy đối chứng ghép cặp để định lượng chênh lệch. |
| Local, `building_train_7 / denver_5`, seed 42, 864 bước | Tổng reward: `pid_water_stable` **−8.077**, BC **−9.346**, BC + eco shutdown **−7.225**. Với BC + eco shutdown, cả 5 thiết bị OFF trong **516 bước eco**. | Bằng chứng trên pilot ba ngày đã dùng trong phát triển. Đánh giá thêm thời tiết nóng và lạnh trước khi đề xuất policy cuối. |

BC hiện tại học trực tiếp `action[t]` từ `obs[t]`, metadata và lịch sử nhân quả 4 bước. Ridge dự đoán setpoint, Logistic Regression dự đoán ON/OFF. Teacher là `pid_water_stable`, khác với baseline chính thức `pid_water`. Checkpoint đã học trên `building_train_1/fairbanks_1`, `building_train_4/atlanta_5`, `building_train_2/phoenix_6`. Eco shutdown bắt buộc tắt mọi AHU và HWS khi `comfort_mode_now < 0.5` và `comfort_mode_soon < 0.5`. Trong comfort hoặc pre-comfort, BC dùng lịch sử lệnh thực sự đã gửi.

**Ứng viên RL dự kiến.** Người 2 dùng PPO để học một mức hiệu chỉnh áp suất có giới hạn, áp dụng cho các AHU đang ON trong comfort hoặc pre-comfort. BC + eco giữ quyền quyết định ON/OFF. RL học từ reward gốc của simulator trên rollout thuộc split train. Người 2 bàn giao checkpoint, cấu hình giới hạn áp suất, schema đặc trưng, thống kê chuẩn hóa nếu có và adapter suy luận với `get_action(obs)`. Chỉ benchmark RL sau khi có bundle này.

## 2. File cần nhận và cách mở

| File | Vai trò |
| --- | --- |
| [03_kaggle_bc_eco_submission.ipynb](../notebooks/03_kaggle_bc_eco_submission.ipynb) | Notebook Kaggle nhúng trọng số NumPy và khai báo `TransferPolicy`. Dùng để xác định bundle đã nộp và đối chiếu với bản local. |
| [policy_development.py](../notebooks/policy_development.py) và [eco_shutdown_policy.py](../notebooks/eco_shutdown_policy.py) | Tạo rollout closed-loop, nạp model và dựng BC gốc hoặc BC + eco shutdown. |
| [closed_loop_diagnostics.py](../notebooks/closed_loop_diagnostics.py) | Trích bảng bước, thiết bị và zone bằng `trajectory_tables()`. |
| [splits.yaml](../configs/splits.yaml), [baseline_returns.json](../baseline_returns.json) và [reward_analysis.md](reward_analysis.md) | Split theo tòa, baseline tham chiếu và cách đọc reward. |
| [01_pid_imitation_data.ipynb](../notebooks/01_pid_imitation_data.ipynb) | Notebook phát triển và thí nghiệm của Người 2. |

Trên máy Người 2, thư mục checkpoint là `data/policy_development/pid_imitation_pilot/d43cb7d02026/behavior_cloning/6dd8055a75d8/`. Cần nhận `model.joblib`, `configuration.json`, manifest pilot tại `data/policy_development/pid_imitation_pilot/d43cb7d02026/manifest.json` và bản đối chiếu cũ tại `eco_shutdown/88ddaa6290d1/comparison.csv` trong thư mục checkpoint. Nếu muốn dùng helper tái lập pilot từ checkpoint dữ liệu, cần thêm thư mục episode mà trường `checkpoint` của manifest trỏ tới.

Tại thời điểm bàn giao, nhánh local là `feature/policy`, HEAD `802eba7`. `notebooks/` và `src/pid_plus_workflow.py` hiện chưa được Git theo dõi và `data/` nằm trong `.gitignore`. Người 2 cần chuyển các file code và artifact nêu trên qua kênh nội bộ của nhóm hoặc chia sẻ nhánh chứa code. Ghi SHA-256 của notebook và model trong manifest để pin đúng phiên bản. Với import local, dùng Python 3.12 và dependencies theo [README_setup.md](../README_setup.md). Chỉ nạp `model.joblib` do Người 2 bàn giao.

## 3. Kế hoạch song song

| Ngày | Người 3 | Người 2 | Kết quả chuyển giao |
| --- | --- | --- | --- |
| **1 — 02/12** | Pin commit, notebook, model và phiên bản simulator. Smoke test 288 bước trên `building_train_1/atlanta_2` theo mục 4. Sau smoke, ưu tiên chạy cặp `pid_water` và BC + eco đủ 8.640 bước trên kịch bản này nếu có thời gian. | Chuyển bundle đã nộp và metadata submission. Dựng wrapper RL và kiểm tra residual bằng 0 tái lập được BC + eco. | `manifest.json`, log smoke, tình trạng từng rollout và mọi lỗi có thể tái lập. |
| **2 — 03/12** | Chạy các đối chứng ở `building_train_7/denver_5`, `phoenix_3` và `fairbanks_7` theo ma trận dưới. Đọc riêng lúc chuyển eco → pre-comfort → comfort. | Chạy pilot PPO trên train sau khi wrapper qua kiểm tra. Bàn giao tối đa một ứng viên RL, kèm ID và config. | Bảng so sánh ghép cặp và các khung giờ hoặc thiết bị gây chênh lệch. |
| **3 — 04/12** | Nếu đã nhận bundle RL, so `bc_eco_rl` với `bc_eco` trên cùng validation. Xếp hạng các policy có đủ kết quả ghép cặp và đề xuất phương án dự phòng. Chạy test một lần nếu nhóm đã chốt phiên bản và còn thời gian. | Xem bằng chứng và chốt policy hoặc xác định lỗi cần xử lý ở vòng sau. | Báo cáo quyết định, file kết quả, lệnh tái lập và danh sách run còn thiếu. |

**Ma trận ưu tiên.** Chạy `pid_water`, `pid_water_stable`, `bc` và `bc_eco`. Cặp `bc` với `bc_eco` dùng cùng trọng số để đo tác động của shutdown. Cặp `pid_water_stable` với `bc` đo ảnh hưởng của việc chuyển từ teacher sang BC trong closed-loop. Dùng `denver_5` để tái lập pilot, `phoenix_3` và `fairbanks_7` để kiểm tra thời tiết nóng và lạnh. Ưu tiên horizon 8.640 bước trên các cặp đầy đủ. Nếu thiếu compute, hoàn thành đủ bốn policy trên một kịch bản trước. Các run 864 bước dùng để chẩn đoán và báo riêng với benchmark 30 ngày. Tập test nội bộ là `building_train_8` theo [splits.yaml](../configs/splits.yaml).

## 4. Chạy benchmark local

**Mục đích.** Mỗi policy điều khiển một lần chạy simulator mới. Lệnh ở bước trước ảnh hưởng đến nhiệt độ và reward ở bước sau. Đo theo cách này giúp Người 3 trả lời hai câu hỏi độc lập. Shutdown cải thiện được bao nhiêu so với BC gốc? Sau khi có checkpoint RL, hiệu chỉnh áp suất cải thiện được bao nhiêu so với BC + eco?

### 4.1. Kiểm tra máy bằng baseline PID

Từ thư mục gốc repo trên Windows, chạy khối sau để kiểm tra Python, dependencies và khả năng khởi động simulator bằng policy `pid_water` có sẵn. Lệnh cuối chạy **288 bước, tức một ngày**, và lưu kết quả vào `data/evaluation_handoff/cli_smoke/`. Nếu lệnh lỗi, lưu traceback và xử lý môi trường hoặc assets trước khi chạy tiếp. Nếu chưa có môi trường local, làm theo [README_setup.md](../README_setup.md).

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m smart_buildings.evaluate --policies pid_water --buildings building_train_1 --weathers atlanta_2 --steps 288 --results-dir data/evaluation_handoff/cli_smoke
```

### 4.2. Đo các policy bằng cùng đoạn chạy

Khối sau mặc định chạy **BC + eco trong 288 bước** để kiểm tra nạp checkpoint, tạo action và xuất CSV. Khi khối này chạy thành công, đặt `STEPS = 8640` để so sánh đầy đủ. Với `SCENARIO = "building_train_1/atlanta_2"`, chạy một lần với `POLICY = "pid_water"` rồi một lần với `POLICY = "bc_eco"`. Cả hai lần dùng chính khối Python này, với cùng `SEED`, `SCENARIO`, `STEPS` và phiên bản simulator. Kiểm tra timestamp đầu/cuối trùng nhau trước khi so reward. Có thể dùng chung `RUN_ID` cho hai policy vì kết quả nằm ở thư mục riêng. Đổi `RUN_ID` khi chạy lại cùng policy và scenario.

**Cách đọc output.** Xem `metrics.csv` để biết policy nào có reward cao hơn. Dùng `building_timeline.csv` để tìm lúc reward giảm và xác định mode, `device_commands.csv` để xem thiết bị đã nhận và báo lệnh gì, và `zone_temperatures.csv` để tìm zone vượt band. Một cửa sổ smoke toàn eco chỉ xác nhận được nhánh shutdown. Dùng cửa sổ có comfort hoặc pre-comfort để kiểm tra phần hiệu chỉnh áp suất.

```powershell
@'
import json
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

repo = Path.cwd()
sys.path.insert(0, str(repo / "notebooks"))
import policy_development as lab
from closed_loop_diagnostics import trajectory_tables
from eco_shutdown_policy import EcoShutdownPolicy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

SCENARIO = "building_train_1/atlanta_2"
POLICY = "bc_eco"
STEPS = 288
SEED = 42
RUN_ID = "day1_smoke_001"
checkpoint = repo / (
    "data/policy_development/pid_imitation_pilot/d43cb7d02026/"
    "behavior_cloning/6dd8055a75d8/model.joblib"
)
config = repo / "smart_buildings" / "training_scenarios" / SCENARIO / "config.gin"
factories = {"pid_water": PIDWaterResetPolicy, "pid_water_stable": None}
if POLICY in {"bc", "bc_eco"}:
    controller = EcoShutdownPolicy if POLICY == "bc_eco" else lab.BehaviorCloningPolicy
    factories[POLICY] = partial(controller, model=joblib.load(checkpoint))

output = repo / "data" / "evaluation_handoff" / RUN_ID / SCENARIO / POLICY
output.mkdir(parents=True, exist_ok=False)
started = perf_counter()
episode = lab.generate_trajectory(config, POLICY, STEPS, SEED, policy_factory=factories[POLICY])
runtime_s = perf_counter() - started
metrics = lab.episode_metrics(episode, anomaly_k=2.0)
metrics["runtime_s"] = runtime_s
metrics["requested_steps"] = STEPS
metrics["comfort_regret_sum"] = episode.steps["comfort_regret"].sum()
metrics["first_timestamp"] = episode.steps["timestamp"].iloc[0]
metrics["last_next_timestamp"] = episode.steps["next_timestamp"].iloc[-1]
pd.DataFrame([metrics]).to_csv(output / "metrics.csv", index=False)
timeline, commands, zones = trajectory_tables(episode)
timeline.to_csv(output / "building_timeline.csv", index=False)
commands.to_csv(output / "device_commands.csv", index=False)
zones.to_csv(output / "zone_temperatures.csv", index=False)
print(json.dumps(lab.jsonable(metrics), indent=2))
'@ | .\.venv\Scripts\python.exe -
```

Nếu so trên gateway Kaggle, dùng notebook từ input chính thức của cuộc thi và chạy cùng kịch bản với hai policy bằng cùng version gateway. Ghi số bước gateway thực sự báo và phiên bản notebook vào bảng. Chỉ nộp bài khi Người 2 và nhóm đồng ý.

### 4.3. Gắn ứng viên RL khi nhận được bundle

Mẫu ở mục 4.2 chạy được với bốn policy hiện tại. Khi Người 2 bàn giao adapter RL, thêm factory `bc_eco_rl` vào `factories`. Factory nhận `building_meta_data, action_spec` và trả policy có `get_action(obs)`. Nếu adapter có trạng thái, `reset()` phải xóa lịch sử khi bắt đầu episode. Dùng checkpoint cố định và chế độ suy luận deterministic trong benchmark.

Trước rollout dài, kiểm tra **residual = 0** cho action và reward từng bước khớp với `bc_eco`. Với residual khác 0, kiểm tra thay đổi chỉ nằm ở setpoint áp suất của AHU được phép, action nằm trong spec và lệnh ON/OFF vẫn do BC + eco quyết định ở từng bước. Adapter cần ghi lại action cuối vào lịch sử của BC. Sau đó ghép cặp `bc_eco_rl` với `bc_eco` trên cùng validation. Nếu chưa nhận được bundle RL, hoàn tất bảng đối chứng và ghi `bc_eco_rl` là chờ bàn giao.

## 5. Phân tích và tiêu chí chọn policy

- **Đầu vào hợp lệ.** Kiểm tra rollout đủ bước, action nằm trong spec, NaN/Inf, lỗi dừng sớm và fallback. Chỉ xếp hạng các rollout hợp lệ trên cùng tập kịch bản. Ghi riêng lỗi và kịch bản thiếu.
- **Reward.** Với benchmark local đủ 8.640 bước, báo `local_scenario_loss = |mean_reward|` và lấy trung bình đồng trọng số giữa các kịch bản chung. Ghi riêng Kaggle score **0.05909**. Dùng `comfort_regret`, `energy_cost`, `carbon_kg`, điện và gas để tìm nguồn chênh lệch. Nếu cần quy chênh lệch về điểm reward, lấy các thành phần đã chuẩn hóa từ evaluator tương ứng.
- **Chẩn đoán eco.** Tính theo `eco`, `eco_precomfort` và `comfort`. Ghi thiết bị nào bật muộn, tắt muộn hoặc có nhiều switch. Phân biệt `command_sent`, `supervisor_echo_next` và `equipment_report_next`. Với BC + eco, liệt kê bước có lệnh ON ngoài comfort/pre-comfort nếu phát hiện. Xem p95 và max của `|ΔT|`, zone vượt band nhiều nhất và mức lệch band ở đầu comfort. Khi không có zone có người, ghi tỷ lệ vi phạm comfort là N/A.
- **Quyết định.** Ưu tiên policy có loss validation ghép cặp thấp hơn và action hợp lệ. Kiểm tra cả scenario thua nhiều nhất để tránh chọn policy chỉ tốt ở Denver. Nếu BC eco thua do đầu giờ comfort, gửi timestamp, zone, AHU/HWS liên quan và số phút lệch so với đối chứng. Nếu comfort tương đương mà cost/carbon cao hơn, gửi thiết bị và giai đoạn phát sinh. Các kết luận về nguyên nhân cần dẫn tới log hoặc bảng, và giả thuyết còn mở nên được ghi rõ.
- **Phạm vi của RL pilot.** Hiệu chỉnh áp suất chỉ tác động khi AHU đã ON. Nếu log cho thấy phần lớn tổn thất tập trung lúc AHU còn OFF trước giờ comfort, gửi bằng chứng đó cho Người 2 để cân nhắc thử một policy khởi động sớm ở vòng sau.

## 6. Output Người 3 gửi lại Người 2

| Deliverable | Nội dung tối thiểu |
| --- | --- |
| `manifest.json` | Run ID, thời gian, Git SHA, SHA-256 của model và notebook, phiên bản runtime/simulator, split, scenario, config, seed, số bước yêu cầu/thực tế, trạng thái, lệnh tái lập. Ghi URL/version Kaggle và score nếu có. |
| `benchmark_summary.csv` | Một dòng mỗi policy × scenario × seed × horizon. Có `total_reward`, `mean_reward`, `local_scenario_loss` nếu đủ horizon, comfort regret, tỷ lệ zone có người vi phạm band, energy cost, carbon kg, điện/gas kWh, p95/max `abs_delta_t_k`, switch rate, action validity, fallback rate và runtime. |
| `mode_summary.csv` và `device_mode_summary.csv` | Kết quả theo mode và thiết bị. Kèm timeline, lệnh và nhiệt độ zone cho các cửa sổ chuyển mode hoặc trường hợp tệ nhất. Có thể dùng các bảng raw từ mẫu chạy để truy lại. |
| `evaluation_report.md` | Policy đề xuất, phương án dự phòng, bảng chênh lệch reward trên các cặp đầy đủ, 2–3 lỗi quan trọng nhất có bằng chứng và việc cụ thể Người 2 cần sửa. Với RL, ghi kết quả kiểm tra residual bằng 0, chênh lệch so với `bc_eco` và tác động theo mode. Ghi rõ rollout chưa chạy hoặc chưa đủ điều kiện xếp hạng. |

Gửi báo cáo, CSV tổng hợp và đường dẫn tới log/artifact nội bộ cuối Ngày 3. Nếu Người 2 bàn giao ứng viên sau khi ma trận đã chạy, giữ nguyên baseline và protocol rồi chạy ứng viên trên đúng các kịch bản đã chốt. Nếu đến hạn vẫn thiếu dữ liệu để chọn policy, báo phần đã đo và điều kiện còn thiếu để chốt.
