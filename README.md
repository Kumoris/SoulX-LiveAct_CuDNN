# SoulX-LiveAct CuDNN · v2

面向接手开发者的精简部署与性能复现版本。重点是 **五项不改权重、不改三步采样的工程优化**：像素布局、首步精确复用、100 ms 音频交接、第二次 DiT 后收取输出，以及 FFmpeg 本地运行库。

提供同一常驻双卡 worker 内的 **B0 → B5 总体对照**与 **五项逐一关闭的消融对照**。保留模型、音频、KV/RNG、collective 顺序、两槽输出上限与张量生命周期约束。默认配置不包含第一次 DiT 后收取、after-audio、剪枝或其他后续实验候选。

## 五项改进与已验证收益

以下是原项目各次实验的历史结果，**不是本次整理重新测得，也不能相加为总体收益**。完整机制、统计口径与源码位置见 [五项优化](docs/OPTIMIZATIONS.md)，可读数值记录见 [历史结果](evidence/optimization-results.json)。

| 优化 | 历史实测效果 | 适用范围与代价 |
|---|---|---|
| **O1 · 优化像素数据排列** | 像素处理均值 **113.34 → 48.44 ms**；首片中位延迟约 **−44 ms**；输出字节一致 | BF16 阶段提前形成编码器需要的连续布局。采用配置同时限制滤镜线程；不能据此声称模型吞吐提升 |
| **O2 · 复用首块第一次去噪结果** | 相较仅优化像素处理，首片中位延迟进一步 **−176 ms** | 参考图、提示词、初始噪声、权重等完全匹配且暖态命中；恢复输出与 KV；每卡约 **+6.26 GiB** 常驻显存 |
| **O3 · 缩短音频交接间隔** | PCM → SoX 从 **200 → 100 ms**；首个完整 **32 帧块** CPU 完成平均提前 **90 ms**，**8/8** 对受益 | 保留有状态 SoX 与原窗口/前瞻；首个 21 帧分片和稳态 FPS 尚未证明改善 |
| **O4 · 调整输出收取时机** | 下一块**第二次 DiT 后**收取上一块；首次片间隔平均 **−367 / −338 ms**，**16/16** 对受益 | 首片与整体耗时未可靠改善；仍需约 **2.4 s** 额外起播缓冲 |
| **O5 · FFmpeg 及依赖暂存本地** | 编码相关等待平均 **−85–86 ms**；首片平均提前 **103–137 ms** | 相同二进制/依赖字节与编码参数；仅在分片路径验证。源运行库已在本地时可能没有收益 |

统一 B0/B5 实验另测得组合暖态首片配对平均提前约 **337/330 ms**，但整体吞吐、完整终态耗时未证明改善。视频标记 20 FPS 不代表实时生成达标。

## 1. 部署条件

- Linux x86_64，CPython **3.10**。
- 同一机器 **2 × H100 80GB 或 2 × H200**，每卡至少 75 GiB 可见显存；当前入口有硬件校验。
- 原实验分配 16 CPU、256 GiB 主机内存。建议按此准备；最低内存未单独验证。
- NVIDIA 驱动须能运行 PyTorch 2.8.0 的 CUDA 12.8 包；NCCL 两卡通信须可用。
- PATH 中有 `sox`、`ffmpeg`、`ffprobe`、`curl`、`ldd`、`stat`。FFmpeg 需支持 libx264、AAC，且本地暂存使用动态链接版本。
- 冻结模型文件共约 51.07 GiB，另为环境和输出预留空间。权重、私人素材、运行日志、集群配置及凭据均不随仓库发布。

不需要 Slurm、原项目目录、SageAttention、独立语音问答模型或公网网关。

## 2. 安装

```bash
git clone https://github.com/Kumoris/SoulX-LiveAct_CuDNN.git
cd SoulX-LiveAct_CuDNN
git checkout v2

# 已有 Python 3.10 / FFmpeg / SoX 可跳过此行
conda create -n liveact-v2-bootstrap -c conda-forge python=3.10 ffmpeg sox curl -y
conda activate liveact-v2-bootstrap

python -m tools.bootstrap
source .venv/bin/activate
```

安装器只建立一个 `.venv`，锁定 Torch/Torchaudio/Torchvision、vLLM、Triton 和 cuDNN，执行 `pip check` 与依赖导入检查。[requirements.txt](requirements.txt) 是安装约束；新机器实际安装版本会随性能结果另存。

[必要 LightX2V VAE 源码](vendor/LightX2V)已随包提供，固定提交见 [来源说明](THIRD_PARTY_NOTICES.md)；无需克隆整个 LightX2V 或构建其其他后端。

## 3. 模型与输入

模型来自 Soul-AILab/LiveAct 与 TencentGameMate/chinese-wav2vec2-base，按 [固定文件大小及 SHA256](deployment/model-manifest.json) 核验。

```bash
# 自动下载并核验；已存在的文件不会覆盖
python -m tools.models download

# 或将已有原始完整权重放入以下目录，再执行：
python -m tools.models verify
```

```text
models/LiveAct/
models/chinese-wav2vec2-base/
```

首次完整校验后保存文件身份，后续启动复用校验结果；文件发生变化时要求重新核验，不在每轮性能测试重复读取整套权重。远端 master 文件若变化，SHA 不匹配会明确失败，不静默接受另一版本。

将自己的图片与 **10–15 秒**音频放在 `examples/reference.jpg`、`examples/audio.wav`，编辑 [examples/input.json](examples/input.json) 中的人物描述。JSON 内素材相对路径以仓库根目录为准；也可使用绝对路径。支持动作/情绪 edits，默认无编辑。

音频自动规范为 16 kHz 单声道 PCM16；不补长或裁剪。输入在两侧保持一致，正式请求按真实时钟每 100 ms 送一包，并显式发送 EOS。O3 改的是内部送入 SoX 的粒度。

## 4. 预检与对照

以下命令均从仓库根目录执行。GPU 预检验证设备、NCCL 与小规模 FP8；不加载整套模型。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m tools.run preflight
python -m unittest discover -s tests -v

# 只检查输入并生成完整运行计划，不调用 GPU
python -m tools.benchmark --input examples/input.json \
  --comparison M1 --output runs/plan-v2 --dry-run

# 先跑 1 对检查流程；仅作功能冒烟，不作统计结论
CUDA_VISIBLE_DEVICES=0,1 python -m tools.benchmark \
  --input examples/input.json --comparison M1 --pairs 1 --output runs/smoke-v2

# 总体对照：同一 worker，8 对正式请求，切换配置后独立预热
CUDA_VISIBLE_DEVICES=0,1 python -m tools.benchmark \
  --input examples/input.json --comparison M1 --output runs/m1-v2
```

每次使用新的输出目录，避免混入旧结果。程序自动加载模型一次、进行 B0/B5 正确性检查、交错运行请求、记录实际开关与暖态命中、关闭 worker 并在释放 GPU 后检查媒体。预热与状态审计不计入正式性能统计。

**B0 是内部对照，不是官方原版**：双方共用原权重、FP8 GEMM、cuDNN attention、融合算子、VAE overlap、BF16 KV、416×720、20 FPS、三步、seed 42、0.5 s 额外前瞻和 4 s 历史。B0 仅关闭 O1–O5；B5 全开。

`tools.run video` 可执行单次文件生成检查，但不会验证常驻缓存收益，五项验证请使用 `tools.benchmark`。

## 5. 分别验证五项优化

每项默认 4 对，比较 `B5-minus-Oi` 与 `B5`，只关闭表中因素。这是统一条件消融，不是重演每个历史实验的基线；预期数值应以本机结果为准。

```bash
for factor in O1 O2 O3 O4 O5; do
  CUDA_VISIBLE_DEVICES=0,1 python -m tools.benchmark \
    --input examples/input.json --comparison "M2-$factor" \
    --output "runs/ablation-$factor"
done
```

| 对照 | 主要查看指标 |
|---|---|
| M2-O1 | `pixel_preparation_seconds`、首片；O1 开关包含原已采用的滤镜线程限制 |
| M2-O2 | `first_readable_seconds`、每 rank `replay.hits`、显存 |
| M2-O3 | `first_full_cpu_seconds`，不要用首个 21 帧片替代 |
| M2-O4 | `first_to_second_seconds`、`extra_start_buffer_seconds` |
| M2-O5 | `ffmpeg_communicate_median_seconds`、`cpu_to_readable_seconds` |

O5 默认暂存在 `/tmp`，可用 `--runtime-dir /local/ssd/tmp` 指定已有本地目录。同一套文件复制、哈希、ELF 依赖解析与版本核验后才开始测量，退出时清理 FFmpeg 临时副本。系统依赖保留系统位置，安装前缀内依赖复制到本地。要评估共享存储等待，源 FFmpeg 的安装前缀应确实位于共享存储；全部装在本地的机器主要验证正确性。

## 6. 查看结果

每次运行生成：

- `summary.md` / `summary.json`：本机延迟分布、配对改善及探索性 95% 区间、严格 CPU FPS、编码尾延迟、显存。
- `requests.csv` / `result.json`：逐请求数据、全部慢样本、区间排除原因与失败状态。
- `worker-run/worker/tasks/*/`：完整 MP4、分片、实际配置、KV/RNG 校验、逐块时钟。
- `plan.json`、`pip-freeze.txt`、`ffmpeg-runtime.json`：代码、输入、环境与 FFmpeg 身份。
- `worker-run/requests.jsonl` / `generation.log`：失败请求和异常信息。

媒体一致性检查要求所有完成请求的整片和分片字节与 B0 相同；对唯一参考媒体再做 RGB/PCM 解码、帧数与 PTS/DTS 检查。状态审计另比两张卡全部 KV/RNG。正式测量不插入诊断 CUDA 同步。

严格稳态指标排除首→次片、尾片、非完整块及任一端涉及 EOS 的区间，并同时核对两 rank。没有足够严格区间时显示证据不足；不会拿空值或 EOS 追赶冒充通过。10–15 秒短测不宣称持续实时或浏览器体验通过。

## 7. 交接范围

本次 v2 整理的验证范围见 [VALIDATION.md](VALIDATION.md)。历史 GPU 结果与本次 CPU/打包检查分开记录。原项目完整实验、语音问答和公网部署不在此精简包中；旧交付仍可通过 [v1 提交](https://github.com/Kumoris/SoulX-LiveAct_CuDNN/tree/4ef1bce9aab8f43fc707099243dfb7ac5092d048)查看。

源项目：[Soul-AILab/SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct)。代码来源与便携修改见 [source-snapshot.json](source-snapshot.json) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
