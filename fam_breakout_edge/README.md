# FAM 断裂轻量级预测模型（工控机部署版）

## 1. 你需要拷贝到工控机的完整文件
请整体复制 `fam_breakout_edge` 文件夹，包含：

- `pipeline_common.py`：训练/推理共用特征逻辑
- `train_fam_breakout_model.py`：训练脚本
- `run_fam_breakout_inference.py`：在线推理脚本
- `start_train.bat`：训练启动脚本（Windows）
- `start_inference.bat`：在线推理启动脚本（Windows）
- `config_inference.json`：在线推理配置文件
- `sample_process_live.csv`：在线输入格式示例
- `requirements.txt`：Python依赖列表

## 2. 训练（在开发机或工控机）
如果你的 Python 环境已可用，直接运行：

```powershell
python train_fam_breakout_model.py --input ../20260106_merged_labeled_data.csv --out-dir ./artifacts
```

或双击：

```text
start_train.bat
```

训练输出：
- `artifacts/fam_breakout_model.joblib`（部署模型包）
- `artifacts/feature_importance.csv`（特征重要度）

## 3. 在线推理（工控机）
### 3.1 先修改配置
编辑 `config_inference.json`，重点改：
- `input`：实时过程 CSV 路径（例如 `C:/FAM_AI/process_live.csv`）
- `model`：模型包路径
- `output`：输出风险结果路径

### 3.2 启动
```text
start_inference.bat
```

或命令行：

```powershell
python run_fam_breakout_inference.py --config ./config_inference.json
```

## 4. 在线输入CSV要求
`input` CSV 至少要包含以下列（和样例一致）：

`time,FAMCaliper,FAMRoll1_DancerPosition,FAMRoll2_DancerPosition,LineSpeed,Lower_1stRoll_WebTension,Omega_1stRoll_WebTension,SpindleRoll1_Diameter,SpindleRoll1_Speed,SpindleRoll1_Torque,SpindleRoll2_Diameter,SpindleRoll2_Speed,SpindleRoll2_Torque,UNW_FAM_BumpRoll_ActualVelocity,UNW_FAM_FIFE_Position,UNW_FAM_OmegaDancer_Position,UNW_FAM_OmegaMotor_Torque,Upper_1stRoll_WebTension`

## 5. 输出结果说明
推理脚本会持续追加写入 `output` CSV，字段：
- `time`
- `risk_score`：断裂风险概率（0-1）
- `alarm`：报警位（`risk_score >= threshold` 时为 1）

## 6. 上线建议（MVP）
- 首版先做“旁路报警”1-2周，不直接联锁停机。
- 先关注召回率（尽量少漏报），再逐步优化误报率。
- 每周/双周用新增标签数据重训一次模型。
