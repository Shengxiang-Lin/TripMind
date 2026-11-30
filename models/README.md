# 模型目录

- `base/qwen2.5-0.5b-instruct/`：公开预训练基座，下载入口 `python -m scripts.download_model`。
- `preference/`：唯一已部署的 LoRA、评分头、tokenizer 和元数据。训练不会写入此目录。
- `runs/<实验名>/`：新训练的 best、last 和交替恢复点。

权重均被 git 忽略。当前效果依据保存在 `reports/reference/`。部署经过同队列配对评估后使用 `python -m scripts.activate`；根目录 README 有完整命令。
