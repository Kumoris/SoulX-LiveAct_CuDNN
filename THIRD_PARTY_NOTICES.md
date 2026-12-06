# 来源与许可说明

本项目为 [Soul-AILab/SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct) 的研究工程精简交付，原项目基础提交为 `ac8579b907756f228e975922a5159765c93c6a34`，后续工作区优化按 [source-snapshot.json](source-snapshot.json) 的逐文件 SHA 记录。基础提交不能单独代表未提交优化的身份。

原项目所带代码、模型和素材分别沿用各自来源的许可条件。本交付没有为上游代码或权重重新授予许可，也没有将权重、私人输入和外部环境打包。模型来源和冻结文件身份见 [model-manifest.json](deployment/model-manifest.json)。

## LightX2V

`vendor/LightX2V` 来自 [ModelTC/LightX2V](https://github.com/ModelTC/LightX2V)，固定提交 `4ff8267e7ca09a30dace323f3c024529de7d4a30`，Apache-2.0 许可完整保留在 [LICENSE](vendor/LightX2V/LICENSE)。

原样保留：
- `lightx2v/models/video_encoders/hf/wan/vae.py`
- `lightx2v/utils/envs.py`
- `lightx2v/utils/utils.py`

便携封装仅将包入口设为空，并提供 CUDA 专用的 `lightx2v_platform/base/global_var.py`（AI_DEVICE/PLATFORM 均为 cuda），避免加载本任务不使用的整套平台插件与推理流水线。VAE 计算文件、权重加载函数与环境配置函数未改动；此子集仅供本仓库的 CUDA VAE 路径使用。

## v2 便携修改

- 新增单环境安装、本地输入、模型一次校验及本机对照命令。
- 推理中 SoX 从 PATH 查找，不再绑定集群虚拟环境路径。
- 对照 worker 移除 Slurm 作业号要求与集群实验入口引用；保留状态/数值校验与进程清理。
- FFmpeg 暂存允许常见本地 Linux 文件系统，继续拒绝共享存储，保留文件与依赖一致性检查。
- CPU 测试的历史私有音频替换为确定性生成的 PCM 信号。
- 未发布旧网页、语音问答、集群账户配置与实验历史大文件；后续失败候选不进入默认配置。

## v3 短语音推理

SoX 窗口等待、RGB 复用、分片发布后的 CPU 编码及 FFN 学生来自服务器上的 LiveAct 工程实现。便携入口使用包内 worker、用户输入及模型清单。历史实验和本次验证分别记录在 [VALIDATION.md](VALIDATION.md)。
