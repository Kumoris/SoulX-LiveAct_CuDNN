# v2 交付验证

日期：2026-11-04。本次是便携整理，不新增 GPU 性能实验。

- 独立导出目录执行 **64 项 CPU 测试全部通过（63 项原套件＋1 项新增启动器生命周期测试）**，包含全部七种对照配置、两 rank 收取顺序、KV/RNG 精确复用、缓存失效、取消、EOS、严格区间统计与失败配对。
- 覆盖全部有限范围内 BF16 像素值、非连续裁剪，以及实际 416×720 分片的 FFmpeg 字节一致性。
- 使用确定性生成 PCM，在真实 SoX 下比较 100/200 ms reader 的音频窗口，结果精确一致；测试无需私人音频。
- 实际复制当前 FFmpeg/依赖、核对 ldd/版本并编码对照，输出字节相同。
- 安装计划与 benchmark dry-run 通过；启动器的配置切换预热、完整配对与异常清理通过模拟 worker 验证。
- 固定版本 LightX2V VAE 子集在 CPU 环境可独立导入，无完整 LightX2V 平台插件依赖。
- 历史实测源归档对照：106 个继承 Python 文件原样一致。便携修改集中在路径、启动、校验、统计导出与测试素材；VAE、模型、首步复用和五项核心算子实现未改。

最初 CPU 检查发现测试引用私人音频，已改为生成信号后通过。原环境未安装 vLLM；完整 generate 导入还会调用 CUDA 初始化，因此不以本机 CPU 环境声称全套 FP8 运行通过。

没有重建完整新 Python 环境、重新下载或哈希 51 GiB 权重、重新执行双 H100 推理或测试浏览器。安装器中的依赖导入检查和硬件预检由接收方在目标机器运行。本次验证不替代对便携入口的首次 GPU 验收；历史性能数字的适用范围见 README 与五项优化说明。

```bash
python -m tools.bootstrap
source .venv/bin/activate
python -m tools.models verify
CUDA_VISIBLE_DEVICES=0,1 python -m tools.run preflight
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0,1 python -m tools.benchmark --comparison M1 --pairs 1 --output runs/smoke-v2
```

源身份、原样继承和便携修改见 [source-snapshot.json](source-snapshot.json)。每次新性能结果同时记录实际软件、输入与运行库身份，不能将本文件的历史通过直接标为新机器通过。
