# TripMind

单目的地的个性化旅行规划：历史偏好排序 → 景点候选 → 景点、餐饮、酒店与直达往返交通联合排程 → 路线与实时信息补充 → Gradio 页面。总预算按全部人数核算，住宿按房间数和晚数核算。

当前已训练并部署 Qwen2.5-0.5B-Instruct 的 rank-8 LoRA 偏好排序模型，约 440 万可训练参数。模型给候选类别打分，时间、费用及营业时间约束由规划器处理。结果与适用范围见 [docs/RESULTS.md](docs/RESULTS.md)。

## 服务器直接运行

服务器：`lsx@10.130.138.34`，项目：`/home/lsx/code/TripMind`。

```bash
cd /home/lsx/code/TripMind
source /home/lsx/miniconda3/etc/profile.d/conda.sh
conda activate tripmind

# 前台启动；当前 GPU 被其他任务占用时使用 CPU
python -m scripts.run --device cpu --port 7861
```

已有 `.venv`、原始数据、处理结果、基座和训练权重，不需要重新安装、下载或训练。Python 入口会自动切换到项目 `.venv`，其 PyTorch 为 2.9.1+cu128；不会修改其他 conda 环境。

后台运行与管理：

```bash
python -m scripts.run --background --device cpu --port 7861
python -m scripts.run --status
tail -f logs/app.log
python -m scripts.run --stop

# GPU 空闲后可停止再切换；不要与 CPU 服务重复占用端口
python -m scripts.run --background --device cuda:1 --port 7861
```

页面只监听服务器回环地址。在本机另开终端：

```bash
ssh -N -L 7861:127.0.0.1:7861 lsx@10.130.138.34
```

本机浏览器打开 `http://127.0.0.1:7861`。页面选择完整规划，填写目的地、出发地、人数、房间数、天数及总预算；历史可填写已知景点名或类别。支持直达列车/航班和可选返程，尚不支持多目的地及中转班次搜索。

## 配置与验证

密钥保存在 `configs/config.local.yaml`（已忽略，不提交）；配置优先级：环境变量 > 本地 YAML > 默认 YAML。保留现有 DashScope、ORS 和代理配置。偏好模型默认路径为 `models/preference`。

```bash
# 离线验证：单元测试、数据指纹/用户隔离、模型加载、历史敏感性、20 个完整行程和页面 HTTP 接口
python -m evaluation.check --device cpu

# 额外验证训练断点恢复；只训练微型夹具，不覆盖线上模型
python -m evaluation.check --device cpu --resume-test

# 额外调用已配置的 Qwen 和 ORS API，有少量 API 消耗
python -m evaluation.check --device cpu --live
```

报告在 `reports/checks/summary.json`，各步骤日志在同目录。

## 从原始数据重建

现有服务器无需重复此段。新部署或缺文件时：

```bash
cd /home/lsx/code/TripMind
conda activate tripmind
bash scripts/setup.sh
python -m scripts.download_data --source all --languages zh en
python -m scripts.download_model
python -m scripts.build_data --languages zh en
python -m training.prepare_data
```

下载包含 ChinaTravel、ChinaTravel-Sandbox、中英文 Wikivoyage、GenUP NYC/TKY/CA。HTTP 和 HF 下载有进度条。原始数据在 `data/raw/`；旅行数据在 `data/processed/production/`，构建验证成功后原子切换 `current.json`；偏好数据在 `data/processed/preference/`。默认偏好准备命令校验已有数据；不存在时按照 `configs/preference_split.json` 固定样本从原始数据重建，绝不覆盖已有划分。

`download_model` 只下载公开基座，不会下载本项目训练出来的 LoRA。新机器须迁移 `models/preference/`，或按下面流程训练、评估并部署自己的权重。

## 训练、评估、部署

训练步骤见 [training/README.md](training/README.md)。下面使用新实验目录，线上模型保持在固定位置。

```bash
# 先确认 GPU 有足够空闲显存；训练有 tqdm，周期保存 recovery-0/recovery-1
nvidia-smi
python -m training.prepare_data
python -m training.train --device cuda:1 --output models/runs/preference-new

# 验证集选模型后，再对固定测试集做一次同队列比较
python -m evaluation.evaluate --checkpoint models/runs/preference-new/best \
  --split validation --device cuda:1 --output reports/evaluations/preference-new/validation.json
python -m evaluation.evaluate --checkpoint models/runs/preference-new/best \
  --baseline models/preference --split test --device cuda:1 \
  --selection reports/evaluations/preference-new/validation.json \
  --output reports/evaluations/preference-new/test.json

# 仅在比较达标后部署；把上一模型保存在项目外，再重启页面
python -m scripts.activate --checkpoint models/runs/preference-new/best \
  --evidence reports/evaluations/preference-new/test.json --restart --device cpu --port 7861
```

训练目录非空时拒绝覆盖。中断后选择 `progress.json` 显示步数较大的完整恢复点（训练状态文件须存在），并保持其余训练参数不变：

```bash
python -m training.train --device cuda:1 --output models/runs/preference-new \
  --resume-from models/runs/preference-new/recovery-0
```

完整 epoch 的 `last/` 也可恢复。评估默认用验证集；新候选打开测试集前必须提供匹配的验证报告。部署门槛为相对当前模型的 nDCG 提升至少 0.005，且分来源、按用户配对 bootstrap 的 95% 区间下界大于 0。重复使用同一测试集属于复现，不能当作新的独立泛化证据；继续调参只看验证集。

## 维护目录

| 位置 | 用途 |
| --- | --- |
| `app.py`, `styles/`, `assets/` | 页面 |
| `tripmind/` | 排序、联合规划、路线、数据处理及服务 |
| `scripts/` | 环境、下载、构建、启动、部署 |
| `training/` | 固定样本准备与 LoRA 训练 |
| `evaluation/`, `tests/` | 统一评估、链路验证与回归测试 |
| `models/base/`, `models/preference/`, `models/runs/` | 基座、当前模型、新训练结果 |
| `reports/reference/`, `reports/checks/` | 已有实验依据、当前验证报告 |
| `logs/`, `run/`, `.venv/` | 服务日志、PID/临时状态、运行环境 |

旧脚本、旧权重和旧实验数据在服务器项目外归档；详情见 `docs/MAINTENANCE.md`。不再维护带 v2/v3 等版本后缀的执行入口。

票价、餐厅、酒店和班次来自静态快照，实时 API 不能保证余房余票；本系统不执行预订。市内交通费用含估算。类别模型不能区分同一类别内不同景点，具体景点还结合距离、标签、价格与可达性排序。

## 实验报告与训练消融

本次报告实验使用独立目录，不替换线上模型。三组为完整输入、训练/验证/测试全程去历史、全程去画像；每轮1152个上下文、3轮、seed=42，数据划分和其余配置保持一致。

```bash
# 查看现有实验状态、训练进度
cat reports/experiments/controlled/status.json
tail -f reports/experiments/controlled/full-train.log

# 训练完成后可重新生成评估与图表；已有评估缓存会复用
python -m evaluation.report_experiments
```

输出在 `reports/experiments/controlled/`：`REPORT.md`、`protocol.json`、`results.csv`、`training_curves.csv`、`batch_training_curves.csv`、每组完整结果和 `figures/*.png/pdf`。已有同名协议时训练调度器拒绝覆盖；保存的训练参数可在新输出目录复现。用户bootstrap区间不替代多随机种子实验。固定测试此前已使用，本次结果属于复现。

## 20候选与Top-K指标

原实验为1正例+4负例，其旧ndcg对应NDCG@5。完整Top-K指标见 `reports/experiments/controlled/METRICS.md`。

新版本为1正例+19个不同可读类别的采样负例，保留相同上下文和用户划分，并另建嵌套5候选对照；结果见 `reports/experiments/wider_candidates/REPORT.md`。这些模型仍按4负例训练，20候选结果是扩展评估，不能称为19负例训练实验。

```bash
python -m training.build_wider_candidates
python -m evaluation.wider_candidates

# 单独研究19负例训练时，使用新实验输出；需要重新训练，开销更大
python -m training.train --data-root data/processed/preference_20_candidates \
  --output models/runs/preference-19neg --device cuda:1
```

正式测试报告提供采样HR@1/3/5/10、NDCG@1/3/5/10、MRR@5。单正例下NDCG@1=HR@1；20候选中HR@5已不再恒为1。训练期间legacy sampled_ndcg按完整候选列表计算，5候选对应@5、20候选对应@20，并在验证输出中记录cutoff；它的保守并列规则与正式报告的并列位置期望不同。


### Interactive itinerary map

The Gradio workspace now includes a Leaflet 1.9.4 map beside the itinerary, day filters, numbered attraction markers, known restaurant/hotel/station coordinates, and clickable marker details. It uses OpenStreetMap tiles with attribution (no additional key; the browser must reach the Leaflet CDN and OSM tile service). Missing/approximate coordinates are not plotted. Intercity travel is not drawn as local road geometry. The existing recommendation and planning endpoints retain their four outputs.

```bash
python app.py
# Optional: request ORS Directions geometry for selected grounded legs only
TRIPMIND_MAP_DIRECTIONS=1 python app.py
```

By default the map uses the existing itinerary coordinates and dashed schematic lines. If Directions is enabled, at most 12 additional route requests per generated itinerary can use the existing ORS provider/key. Solid lines indicate available road geometry; unavailable geometry falls back to clearly marked schematic lines. The visualization does not replace the planner's distance, duration or cost calculations. OSM tile/network failures must not block the text itinerary. See https://operations.osmfoundation.org/policies/tiles/ for the public tile service policy.

```bash
python -m unittest tests.test_map_view tests.test_trip_report
python evaluation/check_ui.py
```
