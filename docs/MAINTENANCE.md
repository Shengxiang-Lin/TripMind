# 2026-12-01 整理说明

当前维护流程为下载、旅行数据构建、固定偏好数据准备、LoRA 训练、统一评估、模型部署和 Gradio 启动。唯一已部署模型目录是 `models/preference/`。详细命令以根目录 README 为准。

规范入口：`scripts.run`、`scripts.download_data`、`scripts.download_model`、`scripts.build_data`、`scripts.activate`、`training.prepare_data`、`training.train`、`evaluation.evaluate`、`evaluation.check`。测试集中到 `tests/`；旧实验脚本不再留在执行目录。

原文件备份与归档均保存在服务器项目外：

- 整理前源码与当前权重备份：`/home/lsx/TripMind-backups/TripMind-personalization-v3-20261201-002551.tar.gz`。
- 本次归档：`/home/lsx/TripMind-archive/cleanup-20261201-003457/`。
- `source/`：55 个经过保留代码导入依赖检查、逐文件复制并校验 SHA256 后移出的旧文件，包含旧 SFT 路线、多版本训练/评估入口和未部署残差分支。
- `artifacts/`：旧 checkpoints、work、非活动的处理结果和未使用的 Stravl 等实验产物。当前原始旅行数据、GenUP、生产数据、图片与已部署权重均保留在项目中。

新运行环境 `.venv/` 从已验证的 cu128 环境建立，不修改共享 conda 环境。旧环境归档后，已验证新环境导入和模型加载，导入路径不依赖 `work/`。

保留 `tripmind/planner.py` 的仅景点规划选项及其被联合规划引用的时间辅助函数；它仍有实际调用，未当作冗余文件删除。保留项目自带的小型 POI/知识数据作为离线夹具。

整理时修复了联合规划未在返回酒店/车站之前预留景点结束后 15 分钟、用餐后 10 分钟缓冲的问题，并补充回归用例。已有模型的 LoRA 和评分头张量没有改变，身份校验见 `reports/reference/model_identity.json`。

当前验证报告位于 `reports/checks/`，可用根目录命令重新运行。历史效果依据在 `reports/reference/`，旧版本名字与旧路径仅保留在原始证据中，不作为执行入口。
