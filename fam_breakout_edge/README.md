# FAM 断裂轻量级预测模型（工控机部署版）

本目录包含两条完整的训练/推理路径，可按需选择：

| 路径 | 模型 | 输入来源 | 特点 |
|------|------|----------|------|
| **Path A（原版）** | 随机森林 | CSV 文件轮询 | 轻量、无 GPU 依赖、快速部署 |
| **Path B（新版）** | TCN 时序卷积网络 | InfluxDB 实时查询 | 时序感知、直接接时序库 |

---

## Path A — 随机森林 + CSV 轮询（原版）

### A-1. 所需文件

- `pipeline_common.py`：训练/推理共用特征逻辑
- `train_fam_breakout_model.py`：训练脚本
- `run_fam_breakout_inference.py`：在线推理脚本
- `start_train.bat` / `start_inference.bat`：Windows 启动脚本
- `config_inference.json`：在线推理配置
- `sample_process_live.csv`：在线输入格式示例

### A-2. 训练

```powershell
python train_fam_breakout_model.py --input ../20260106_merged_labeled_data.csv --out-dir ./artifacts
```

或双击 `start_train.bat`。

训练输出：
- `artifacts/fam_breakout_model.joblib`（模型包）
- `artifacts/feature_importance.csv`（特征重要度）

### A-3. 在线推理

编辑 `config_inference.json`，修改：
- `input`：实时过程 CSV 路径（例如 `C:/FAM_AI/process_live.csv`）
- `model`：模型包路径
- `output`：输出风险结果路径

```powershell
python run_fam_breakout_inference.py --config ./config_inference.json
```

或双击 `start_inference.bat`。

---

## Path B — TCN + InfluxDB（新版）

### B-0. 预测目标说明

TCN 模型的输出含义：**给定过去 N 秒的传感器序列，当前时刻起的未来 30 秒内是否会发生断裂？**

- 标签构造：若当前时刻 *t* 之后 30 秒内存在 `FAM_Breakout = 1`，则训练标签为 1，否则为 0。
- 默认配置：lookback 60 秒 / horizon 30 秒 / resample 1 秒。

### B-1. 所需文件

- `sequence_pipeline.py`：时序重采样、标签构造、滑动窗口、标准化工具
- `tcn_model.py`：TCN 模型定义（因果膨胀卷积 + 残差连接）
- `train_fam_breakout_tcn.py`：TCN 训练脚本
- `run_fam_breakout_inference_influxdb.py`：InfluxDB 实时推理脚本
- `start_train_tcn.bat` / `start_inference_influxdb.bat`：Windows 启动脚本
- `config_inference_influxdb.json`：InfluxDB 推理配置

### B-2. 安装依赖

```powershell
pip install -r requirements.txt
```

新增依赖：`torch>=2.0`、`influxdb-client>=1.36`。

### B-3. 训练

训练输入 CSV 要求包含 `time` 和 `FAM_Breakout` 列，其余列均视为过程特征。

```powershell
python train_fam_breakout_tcn.py ^
    --input ../20260106_merged_labeled_data.csv ^
    --out-dir ./artifacts ^
    --lookback-sec 60 ^
    --horizon-sec 30 ^
    --resample-sec 1 ^
    --epochs 30
```

常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lookback-sec` | 60 | 输入序列长度（秒） |
| `--horizon-sec` | 30 | 提前预测时间（秒） |
| `--resample-sec` | 1 | 重采样间隔（秒） |
| `--channels` | `32,64` | TCN 各层通道数 |
| `--kernel-size` | 3 | 卷积核大小 |
| `--dropout` | 0.2 | Dropout 比例 |
| `--epochs` | 30 | 训练轮数 |
| `--device` | `cpu` | `cpu` 或 `cuda` |

或双击 `start_train_tcn.bat`。

训练输出：
- `artifacts/fam_breakout_tcn.pt`（模型包，含权重、预处理参数、特征列、阈值）
- `artifacts/tcn_validation_metrics.json`（ROC AUC、PR AUC、F2 等验证指标）

### B-4. InfluxDB 在线推理

#### 配置文件 `config_inference_influxdb.json`

```json
{
  "model": "./artifacts/fam_breakout_tcn.pt",
  "output": "./artifacts/fam_breakout_influxdb_predictions.csv",
  "poll_sec": 2,
  "threshold": null,
  "influxdb": {
    "url": "http://127.0.0.1:8086",
    "token": "YOUR_INFLUXDB_TOKEN",
    "org": "YOUR_ORG",
    "bucket": "YOUR_BUCKET",
    "measurement": "process_live",
    "tag_filters": {}
  },
  "query_fields": ["FAMCaliper", "LineSpeed", "..."]
}
```

配置字段说明：

| 字段 | 说明 |
|------|------|
| `model` | 训练产出的 `.pt` 模型包路径 |
| `output` | 预测结果追加写入的 CSV 路径 |
| `poll_sec` | 轮询间隔（秒） |
| `threshold` | 报警阈值（`null` 则使用训练时 F2-optimal 阈值） |
| `influxdb.url` | InfluxDB 地址 |
| `influxdb.token` | API Token |
| `influxdb.org` | 组织名 |
| `influxdb.bucket` | Bucket 名称 |
| `influxdb.measurement` | 测量名称 |
| `influxdb.tag_filters` | 可选 tag 过滤（`{"machine": "FAM1"}` 等） |
| `query_fields` | 需要从 InfluxDB 查询的字段名列表 |

#### 启动推理

编辑 `config_inference_influxdb.json` 填入实际 InfluxDB 连接信息，然后：

```powershell
python run_fam_breakout_inference_influxdb.py --config ./config_inference_influxdb.json
```

或双击 `start_inference_influxdb.bat`。

#### 输出 CSV 字段

| 字段 | 说明 |
|------|------|
| `time` | 推理时刻（UTC ISO 8601） |
| `risk_score` | 断裂风险概率（0–1） |
| `alarm` | 报警位（`risk_score >= threshold` 时为 1） |

---

## 数据列要求

训练 CSV 和 InfluxDB 字段均应包含以下传感器列：

```
FAMCaliper, FAMRoll1_DancerPosition, FAMRoll2_DancerPosition, LineSpeed,
Lower_1stRoll_WebTension, Omega_1stRoll_WebTension, SpindleRoll1_Diameter,
SpindleRoll1_Speed, SpindleRoll1_Torque, SpindleRoll2_Diameter,
SpindleRoll2_Speed, SpindleRoll2_Torque, UNW_FAM_BumpRoll_ActualVelocity,
UNW_FAM_FIFE_Position, UNW_FAM_OmegaDancer_Position, UNW_FAM_OmegaMotor_Torque,
Upper_1stRoll_WebTension
```

---

## 上线建议（两条路径通用）

- 首版先做**旁路报警** 1–2 周，不直接联锁停机。
- 先关注召回率（尽量少漏报），再逐步优化误报率。
- 每周/双周用新增标签数据重训一次模型（两条路径均支持）。
- TCN 路径：若部署到无 GPU 工控机，`--device cpu` 即可，推理延迟通常在毫秒级。
