# 偏好排序模型训练

唯一训练入口为 `python -m training.train`，准备入口为 `python -m training.prepare_data`。完整命令见项目根目录 README。

数据为原始 GenUP 的真实下一 POI 监督，提示只保留用户属性、历史类别序列及候选类别，不包含目标标签或原始 POI ID。NYC、TKY、CA 按用户隔离；当前固定数据为训练 4,500、验证 900、测试 2,103 条上下文，测试含 400 位用户。每条上下文有一个真实正例及四个采样负例。

默认配置位于 `configs/config.yaml` 的 `training.preference`：基座 Qwen2.5-0.5B-Instruct，LoRA rank 8，学习率 5e-5，batch 8，梯度累积 2，最多 3 轮，最大长度 512，历史截取 1,000 字符；profile dropout 0.25，history dropout 0.1，开启梯度检查点，并关闭 cuDNN SDP。按验证集 sampled nDCG 选 best，有早停。当前部署模型来自第 2 轮。

每个来源每轮最多采样 1,500 个训练上下文、128 个验证上下文。训练和验证有 tqdm。每 250 个优化器步交替写 `recovery-0/`、`recovery-1/`，完整 epoch 写 `last/`，验证最优写 `best/`。恢复点含优化器、调度器、随机状态、epoch 内批次位置与累计损失；中断时尚未写完整的目录不能使用。恢复前后需保持数据和训练参数一致。

训练输出默认是 `models/runs/<时间戳>/`，不覆盖 `models/preference/`；指定的非空输出必须使用 `--resume-from`。模型评估采用来源等权、用户宏平均及按来源分层的配对用户 bootstrap，不能把候选对当作独立用户样本。

固定数据保留已有实验采样口径：负例按照上游类别 ID 排除正类，少量不同类别 ID 具有相同可读名称，提示可能相同，评估会按平分名次处理。不能因此声称模型能区分相同类别名称的 POI。数据重建会严格匹配原始数据指纹，不会悄悄改变已有测试集；进一步改善采样应另建开发实验和独立测试队列。
