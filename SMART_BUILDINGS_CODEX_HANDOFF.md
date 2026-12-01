# Smart Buildings — Handoff cho Codex (local Windows)

Ngày tổng hợp: 30/11/2026. Phạm vi: project Smart Buildings, các trao đổi 24–30/11/2026. Mục tiêu: tái lập pipeline Kaggle trên máy cá nhân, xây dựng policy mới và đánh giá bằng simulator. Đây là tài liệu bàn giao, không phải log thực thi mới.

## 1. Nguồn và mức độ xác nhận

- Competition: https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview
- Starter kit: https://github.com/smart-buildings-2026/starter-kit.git
- Repo nhóm: `tmkhue/INT3405E2_KCN`; đã trao đổi về branch `develop`, `feature/policy`.
- Notebook: https://www.kaggle.com/code/trnmkhue/pid-plus-data?scriptVersionId=376090378
- Notebook trên từng trả về 404 khi trợ lý truy cập; chưa đọc được toàn bộ cell/output. Không suy diễn rằng notebook đã chạy hoàn chỉnh.
- **Đã xác nhận**: số liệu/lỗi do người dùng báo cáo. **Đề xuất**: code và hướng sửa chưa được kiểm thử local. **Chưa rõ**: thông tin cần đối chiếu source/notebook thực tế.
- Nhóm 3 người, thời gian khoảng 3 tuần; ưu tiên baseline ổn định, pipeline tái lập, policy có cải thiện đo được. Người 2 phụ trách policy.

## 2. Môi trường và lỗi cài đặt

### Windows / Git Bash

Máy có Python 3.14; repo yêu cầu Python 3.12. Lệnh đã thử:

```bash
py -3.12 -m venv .venv
```

Lỗi: `No suitable Python runtime found` (launcher gợi ý `--list (-0)`, winget hoặc Microsoft Store).

Đề xuất: cài Python 3.12 song song, không cần thay Python mặc định. Venv không tự cài interpreter. Sau khi cài:

```bash
py -0p
py -3.12 -m venv .venv
source .venv/Scripts/activate
python --version
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip check
```

Chạy từ root repo. Kiểm tra `pyproject.toml` trước khi cài; nếu dependency không hỗ trợ Windows, ghi lỗi chính xác và cân nhắc WSL2. Không tự ý đổi dependency pin của starter kit.

### Kaggle

Đã gặp lỗi build subprocess khi pip lấy source distribution của `numpy==2.0.2` và `numba==0.60.0`. Chưa có toàn bộ traceback để kết luận nguyên nhân.

| Package | Repo yêu cầu | Kaggle báo đang có |
|---|---|---|
| absl-py | 1.4.0 | 2.0.0 |
| google-auth | 2.47.0 | 2.49.0 |
| google-genai | 1.68.0 | 2.12.1 |
| holidays | 0.95 | 0.107 |
| imageio | 2.37.3 | 2.38.1 |
| numba | 0.60.0 | 0.61.2 |
| numpy | 2.0.2 | chưa có số phiên bản thực tế |

Cảnh báo khác: `bigframes 2.51.0 requires google-cloud-bigquery-storage, which is not installed.`

Hướng đã dùng/trao đổi trên Kaggle: `%pip install -e . --no-deps`. Người dùng xác nhận 6 cell kiểm tra import/JIT/module trả kết quả như kỳ vọng. Sau đó import, tìm scenario và tạo environment thành công. Không đồng nghĩa mọi dependency tương thích hoặc mọi policy chạy được. Local nên dùng venv sạch và dependency đúng thay vì mặc định sao chép workaround Kaggle.

## 3. Dữ liệu và đường dẫn

Kaggle:

```python
from pathlib import Path
COMPETITION_ROOT = Path('/kaggle/input/competitions/neurips-2026-smart-buildings')
SMART_BUILDINGS_ROOT = COMPETITION_ROOT / 'smart_buildings'
CONFIG_PATH = SMART_BUILDINGS_ROOT / 'training_scenarios' / BUILDING / WEATHER / 'config.gin'
```

Phải khai báo `COMPETITION_ROOT`, `SMART_BUILDINGS_ROOT`, `BUILDING`, `WEATHER` trước `CONFIG_PATH`.

Các đường dẫn đã biết: `smart_buildings/training_scenarios/`, `smart_buildings/weather/csv/` (denver.csv, atlanta.csv, phoenix.csv), `training_set.yaml`, `run_environment.py`, `evaluate.py`, các utility `observation_normalizer.py`, `environment_utils.py`, `config_generator.py`. Đối chiếu vị trí thực tế trong repo/dataset, không giả định clone repo chứa đủ tài nguyên competition.

### Lỗi floor plan và REPO_ROOT

```text
No such file or directory: 'smart_buildings/training_scenarios/building_train_1/atlanta_2/floor_plan.npy'
In call to configurable 'FloorPlanBasedBuilding' ...
NameError: name 'REPO_ROOT' is not defined
```

Dòng gây NameError: `absolute_path = Path(REPO_ROOT) / relative_path`.

Nguyên nhân khả dĩ: gin chứa đường dẫn tương đối nhưng cwd không phải root chứa thư mục smart_buildings; hoặc thiếu tài nguyên. Chưa xác nhận fix cuối cùng. Kiểm tra:

```python
import os
from pathlib import Path
relative_path = Path('smart_buildings/training_scenarios/building_train_1/atlanta_2/floor_plan.npy')
print(Path.cwd())
print(CONFIG_PATH.resolve(), CONFIG_PATH.is_file())
print((COMPETITION_ROOT / relative_path).is_file())
```

Local: dùng tham số `--data-root` trỏ tới thư mục chứa `smart_buildings`, `--repo-root` cho source nếu cần; hai root có thể khác nhau. Kiểm tra toàn bộ path trong gin; chọn cwd phù hợp hoặc resolve path theo đúng API starter kit. Không sửa file input gốc; không hardcode `/kaggle/input`. Nếu đổi cwd, dùng try/finally để phục hồi và tránh xung đột import.

Kaggle từng báo private dataset dù UI hiện input và người dùng được share notebook. Chưa xác định nguyên nhân; quyền notebook không nhất thiết cấp quyền dataset. Local cần tải dữ liệu hợp lệ bằng tài khoản được phép. Không commit dataset/credential vào Git.

## 4. Kết quả baseline PID và kiểm tra dữ liệu

### Dataset đầu tiên

- `pid_training_data` / dataframe: shape `(864, 504)`.
- 864 dòng tương đương 3 ngày nếu mỗi ngày đủ 288 timestep, nhưng không chứng minh dữ liệu liên tục.
- Ngày 1 nhiệt độ phòng giảm liên tục, không thấy điều chỉnh rõ.
- Đầu ngày 2 dao động mỗi 5 phút, có lần khoảng 9°C/timestep; nửa sau giảm đều.
- AHU bật/tắt liên tục ở đoạn biến động mạnh.
- Hai ngày đầu đủ dữ liệu; ngày 3 có 72 timestep, sau đó nhảy tới ngày 6 có 216 timestep (576 + 72 + 216 = 864).
- Hai đường biểu diễn đối chiếu sau đó dao động tương tự; người dùng xác nhận hiện tượng có trong dữ liệu gốc, không chỉ do plotting.

Không kết luận chắc PID là nguyên nhân duy nhất: cần kiểm tra timestamp decode, reset, lịch mô phỏng, đơn vị nhiệt độ, normalization, thứ tự observation/action, vật lý simulator và short-cycling. Giả thuyết PID thiếu hysteresis/min ON-OFF hoặc gain quá mạnh cần thí nghiệm đối chứng.

### Kiểm tra bắt buộc

- Tách `episode_id`, `step`, timestamp thật, next timestamp; không ghép qua reset hoặc scenario.
- Kiểm tra duplicate, missing, monotonic step và timestamp; không tự lấp ngày thiếu.
- `simulation_day = step // 288 + 1` chỉ là ngày theo số bước, không thay timestamp lịch.
- Nếu decode timestamp từ số thực, kiểm tra schema và dùng round/rint khi thích hợp; không mặc định cast int.
- Kiểm tra `next_obs[t]` so với `obs[t+1]` trong cùng episode và timestep hợp lệ.
- Tính P50/P95/max |ΔT|, số lần AHU chuyển trạng thái/giờ, tỷ lệ bước bất thường, energy/comfort theo giờ hoạt động. Chỉ dùng nhiệt độ đã decode đúng đơn vị.

## 5. Observation, action và metadata

Kết quả environment ngày 30/11: observation shape `(352,)`, 92 continuous actions trong [-1, 1], 5 discrete actions. Đây là shape của scenario đã chạy, không hardcode cho mọi building. Discrete cardinality và dtype cần lấy từ action spec.

Metadata keys đã in:

```text
n_discrete_action, n_continuous_action, temp_indices, pressure_indices,
water_indices, recirculation_indices, zone_action_indices, zone_temp_indices,
observation_field_names, floor_plan, zone_map, ahu_zone_assignments,
num_floors, morning_start_hour, evening_start_hour, comfort_temp_window,
eco_temp_window, time_zone, holidays, observation_normalization_metadata,
action_normalization_metadata
```

AHU mapping ví dụ: `ahu_1` -> room_1..room_10; `ahu_2` -> room_11..room_20. Phải lấy mapping metadata cho từng building, không suy rộng. Mapping VAV đã từng được cung cấp nhưng chi tiết không còn đầy đủ trong ngữ cảnh truy xuất.

Constant actions trong dataset 864 dòng: `continuous_2`, `continuous_5`, `continuous_8`, `continuous_11`. Variable actions được in một phần: `continuous_0,1,3,4,6,7,9,10,12,13,14,15,16,17,18,19,20,21,22,23,...`. Không coi constant trên một dataset là constant toàn bộ scenario; không tự gán ý nghĩa actuator theo index.

### Lỗi lưu metadata

`TypeError: Object of type ndarray is not JSON serializable` tại `json.dump`.

Đề xuất code (chưa chạy trên metadata thật):

```python
import json
import numpy as np
from pathlib import Path
from datetime import date, datetime

def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f'Unsupported metadata type: {type(obj).__name__}')

with open('metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, default=json_default, ensure_ascii=False, indent=2)
```

Kiểm tra thêm timezone, holidays, tuple keys và kiểu custom; default handler không xử lý key không hợp lệ. JSON dùng cho inspection; nếu cần khôi phục ndarray/dtype để policy chạy, dùng schema rõ ràng hoặc NPZ cho arrays. Không dùng `default=str` để che lỗi. Lưu metadata theo scenario và normalization version.

## 6. Kết quả mô hình Random Forest

Dataset `(864,504)`; 173 training features. Kết quả validation đã báo:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 0.612824 | 0.684520 | -0.535096 |
| Random Forest | 0.148647 | 0.177968 | 0.896235 |

RF giảm MAE khoảng 75.7%, RMSE khoảng 74.0% so với persistence trên tập validation đã báo. Chưa có code split, target chính xác, hyperparameters, seed và đơn vị metric đầy đủ; cần phục hồi từ notebook. Đây là kết quả dự đoán offline, không phải competition score hoặc bằng chứng policy điều khiển tốt hơn PID. Không dùng random split theo row nếu có temporal leakage. Kiểm tra feature chứa next observation, reward tương lai hoặc action không có tại inference. Nếu target là next temperature, dùng mô hình dynamics; nếu target là action, đây mới là imitation learning. Xác minh trước khi triển khai.

## 7. PID Plus và sinh trajectory

Ngày 30/11: người dùng xác nhận đã tạo environment, sinh dữ liệu bằng `pid` và `pid_water`. P95 |ΔT| được báo chênh không lớn, khoảng 0.1–0.6°C (không có bảng chi tiết từng scenario/zone; không diễn giải thành mức cải thiện chắc chắn).

Registry từng được đề xuất: `pid`, `pid_worst`, `pid_econ`, `pid_prop`, `pid_water`, `pid_full_plus`. Chỉ xác nhận chạy `pid` và `pid_water`; kiểm tra class thực tế, constructor, inheritance, đặc biệt PID Water có kế thừa proportional hay không. Không coi tên registry là tên class chính thức.

### Phần code người dùng đã gửi (trích đoạn, không phải hàm hoàn chỉnh)

```python
def generate_trajectory(config_path, policy_name, n_steps=2016, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    config_path = Path(config_path)
    env, metadata, action_spec = create_environment(config_path)
    policy = POLICIES[policy_name](metadata, action_spec)
    obs, info = env.reset()
    policy.reset()
    field_names = metadata['observation_field_names']
    zone_indices = metadata['zone_temp_indices']
    building = config_path.parent.parent.name
    weather = config_path.parent.name
    episode_id = f'{building}_{weather}_{policy_name}_{seed}'
    records = []
    start_time = time.time()
    for step in tqdm(range(n_steps), desc=policy_name):
        current_obs = np.asarray(obs).copy()
        action = policy.get_action(current_obs.copy())
        continuous = np.asarray(action['continuous_action'], dtype=np.float32).copy()
        # Phần sau không có đầy đủ trong lịch sử truy xuất.
```

### Rủi ro cần Codex xử lý

- `create_environment`, `POLICIES`, imports, constructor và `policy.reset()` phải đối chiếu API thật.
- `env.reset()` / `env.step()` có thể khác signature; xác minh trước khi unpack.
- Seed Python/NumPy không bảo đảm simulator được seed; kiểm tra reset(seed=...) hoặc API tương ứng.
- `episode_id` có thể trùng khi chạy lại cùng seed; thêm run ID hoặc kiểm soát overwrite.
- `2016` là 7 ngày theo 288 bước/ngày, không bảo đảm 7 ngày lịch liên tục.
- Validate shape, finite, dtype, bounds, discrete cardinality trước step; log lỗi, không clip âm thầm.
- Copy cả obs, action, next_obs nếu simulator tái sử dụng buffer. Ghi action thực sự gửi vào env.
- Ghi reward, terminated/truncated, info cần thiết; dừng đúng terminal; đóng env trong finally nếu API hỗ trợ.
- Không ghép transition qua episode boundary. Giữ cả timestamp thật và `valid_timestep`, `is_consecutive`.
- Lưu Parquet nếu có pyarrow; CSV chỉ dùng inspection hoặc schema phẳng. Không giả định Parquet đã được tạo thành công.

Schema đề xuất: run_id, episode_id, building, weather, policy_name, seed, step, timestamp, next_timestamp, valid_timestep, is_consecutive, operation_mode, obs, continuous_action, discrete_action, reward, next_obs, terminated, truncated, metrics/info. Có thể dùng cột phẳng `obs_*`, `continuous_*`, `discrete_*`, `next_obs_*`; lưu manifest mapping và schema version. Không ép shape khác building vào một schema thiếu mapping.

## 8. Hướng xây dựng policy mới

Ưu tiên theo thời gian bài tập: baseline PID tái lập -> rule-based PID ổn định -> policy học máy nếu có đủ dữ liệu và kết quả closed-loop.

1. Đọc source baseline và action spec, normalization, schedule, reward, submission contract.
2. Đánh giá PID và PID Water trên cùng scenario, seed, horizon; thêm baseline khác nếu có thật trong repo.
3. Tạo policy cải tiến dựa trên PID: hysteresis, minimum ON/OFF duration, rate limit, gain tuning, lịch comfort/eco. Các tham số phải configurable, tính theo timestep thật. Chỉ áp dụng đúng actuator; không phá safety/comfort constraints hoặc ép AHU bật khi không cần.
4. Thu trajectory đa building/weather/seed và nhiều policy; giữ nguyên data raw, đánh dấu anomaly. Không xóa tất cả dao động chỉ vì chúng bất thường.
5. Nếu imitation learning: học action từ teacher tốt, classifier cho discrete, regressor cho continuous; giữ bounds và mapping. Không học PID lỗi một cách mù quáng. Nếu RF là dynamics model, có thể dùng để hỗ trợ chọn action nhưng cần đánh giá sai số rollout và OOD.
6. Đánh giá closed-loop bằng simulator; ưu tiên competition score chính thức, energy, comfort, switch rate, |ΔT| và failure rate. Không thay metric chính thức bằng MAE offline. Tách validation theo episode/building/weather; không tune trên test.

## 9. Cấu trúc file đề xuất cho Codex

Không ghi đè starter kit trước khi đọc repo. Tên dưới đây là đề xuất, điều chỉnh theo cấu trúc thật:

```text
scripts/
  inspect_environment.py
  generate_trajectories.py
  inspect_trajectories.py
  train_model.py
  evaluate_policies.py
src/
  environment_adapter.py
  trajectory.py
  features.py
  policies/
    registry.py
    stable_pid.py
    learned_policy.py
configs/
  local.example.yaml
tests/
  test_action_validation.py
  test_trajectory.py
  test_policy.py
results/
  experiments.csv
notebooks/
  # notebook chỉ gọi module dùng chung
```

CLI đề xuất (chưa tồn tại): `python -m scripts.generate_trajectories --data-root PATH --building building_train_1 --weather atlanta_2 --policy pid --steps 288 --seed 42`. Tạo CLI help, không yêu cầu chỉnh path trong source. Kiểm tra các lệnh starter kit từng được đề xuất: `python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1`; evaluate với `--steps 288` nếu CLI thực tế hỗ trợ. Không ghi nhận là đã chạy thành công các lệnh cụ thể này.

## 10. Checklist thực thi cho Codex

- [ ] Inspect repo, git status, branch, Python version, pyproject, baseline files, README, config gin, dataset paths; báo cáo thiếu file.
- [ ] Tạo venv Python 3.12; chạy pip check và import/JIT smoke test; lưu log.
- [ ] Kiểm tra floor_plan.npy và các dependency path của config trước env init.
- [ ] Reset env, in observation/action spec, metadata keys; so với kết quả 352/92/5 nhưng không hardcode.
- [ ] Chạy PID 10 bước, rồi 288 bước, sau đó 864/2016 nếu ổn; kiểm tra reset/terminal và trajectory integrity.
- [ ] Chạy PID Water cùng điều kiện, tái lập bảng P95 và switch rate; xuất metrics và plots.
- [ ] Lưu metadata và trajectory, đọc lại kiểm tra dtype, shape, count, schema; thử JSON round-trip phù hợp.
- [ ] Phục hồi RF experiment nếu có notebook; kiểm tra leakage, target, split, metrics.
- [ ] Viết stable PID và test action bounds, reset, hysteresis, min duration, schedule; chạy closed-loop đối chứng.
- [ ] Chỉ triển khai learned policy sau khi có teacher/target rõ và validation phù hợp.
- [ ] Ghi commit hash, config, seed, versions, scenario, horizon, metrics, runtime, traceback vào results; không commit data lớn hoặc secret.
- [ ] Kiểm tra interface submission/evaluation chính thức, chạy smoke test cuối.

## 11. Git và phối hợp nhóm

Phát triển trên branch riêng (ví dụ `feature/policy`), PR vào repo nhóm/`develop`, không PR upstream. Lệnh `gh repo set-default tmkhue/INT3405E2_KCN.git` từng lỗi `does not correspond to any git remotes`; dùng tên không có `.git` nếu remote khớp, kiểm tra `git remote -v`, `gh auth status`, `gh repo set-default tmkhue/INT3405E2_KCN`. Không mặc định đổi default branch sẽ chặn PR upstream. Kiểm tra base/head rõ ràng. Không tự push/merge hoặc đổi remote nếu chưa được phép.

## 12. Thông tin còn thiếu / không được bịa

- Toàn bộ notebook `.ipynb` có saved outputs, source `generate_trajectory` bản cuối, code RF, bảng PID Plus chi tiết.
- Traceback đầy đủ của pip, danh sách 6 cell smoke test, phiên bản numpy thực tế, kết quả fix floor plan.
- Path repo/dataset trên Windows, commit hiện tại, dependency lock, tên class baseline và API chính xác.
- Reward/score chính thức, kết quả energy/comfort, policy ranking, số trajectory thực tế đã lưu.
- Không có bằng chứng policy mới đã chạy local hoặc đã vượt PID. Không tự điền số liệu thiếu.

## 13. Prompt giao việc cho Codex

> Đọc file này cùng toàn bộ repo hiện tại. Phân biệt kết quả đã xác nhận với đề xuất chưa test. Trước hết kiểm tra Python 3.12, dependencies, data root, gin paths và API starter kit; tái lập PID/PID Water bằng smoke test. Sau đó xây dựng module Python chạy local để sinh trajectory, kiểm tra dữ liệu, lưu metadata, đánh giá và phát triển stable PID policy. Giữ compatibility với interface chính thức; không hardcode shape/mapping/path Kaggle; không sửa source upstream không cần thiết. Nếu thiếu dataset/notebook hoặc gặp lỗi, báo rõ blocker và traceback, không tạo kết quả giả. Chạy test tăng dần, ghi lệnh và kết quả thực tế. Chỉ train learned policy sau khi xác minh target và split. Cuối cùng cung cấp danh sách file đã sửa, hướng dẫn chạy Git Bash, bảng baseline vs policy mới và những vấn đề chưa giải quyết.
