# Compatibility · 版本与兼容性

[English overview](../README.md) · [中文首页](../README_zh.md)

The quick starts use the source revisions below. Install each project in its own checkout and virtual environment. MuJoCo and Isaac require different versions of the `mujoco` Python package.

首页示例对应下表的源码版本。每个项目使用独立的克隆目录和虚拟环境。MuJoCo 与 Isaac 对 `mujoco` Python 包的版本要求不同。

| Project / 项目 | Source / 源码 | Python and platform / 运行条件 | Workstation and inputs / 工作站与输入 |
| --- | --- | --- | --- |
| Viser | [v0.1.0](https://github.com/linker-bot/linker-sim-viser/tree/v0.1.0) | Python ≥3.11, uv, Git LFS and a browser | Six A7 Lite configurations / 六种 A7 Lite 配置 · SDK 1.4 episode (`metadata.json` + `telemetry.npz`) |
| MuJoCo | [4e435ef](https://github.com/linker-bot/linker-sim-mujoco/tree/4e435efb77f0a88f71ac820e8ce44e52b940d677) · 2.0.0 development snapshot / 开发快照 | Python 3.12, Apple Silicon macOS or Linux x86_64 / ARM64 · `mujoco==4.0.1` | One LW-v0 / 单工作站 · two AR5 arms and two O6 hands |
| Isaac | [v2.0.0](https://github.com/linker-bot/linker-sim-isaac/tree/v2.0.0) | Python 3.12, Linux x86_64 / aarch64, glibc ≥2.35, NVIDIA driver ≥580 · Isaac Lab 3.0.0, `mujoco==3.17.0` | Parallel LW-v0 environments / 并行工作站 · same AR5 and O6 models |

MuJoCo’s [v1.0.0](https://github.com/linker-bot/linker-sim-mujoco/tree/v1.0.0) documents the earlier multi-robot workspace. For the commands on the hub homepage, use the linked 2.0.0 source revision. MuJoCo v1.0.0 对应早期多机器人工作区，首页命令对应表中 2.0.0 源码快照。

## Assets and policies · 资产与策略

[Asset catalog](https://github.com/linker-bot/linker-sim-assets) · [中文资产目录](https://github.com/linker-bot/linker-sim-assets/blob/main/README.zh-CN.md) · [v1.0.0 source ZIP / 源码包](https://github.com/linker-bot/linker-sim-assets/archive/refs/tags/v1.0.0.zip)

| Used by / 使用方 | Asset or data / 资产或数据 | Version and terms / 版本与使用说明 |
| --- | --- | --- |
| Viser | `linker-robot-assets` · A7 Lite models, meshes and hand decoders / 机器人模型、网格和手部解码器 | [linker-sim-assets @ 321a1af](https://github.com/linker-bot/linker-sim-assets/tree/321a1afc4db70ec5366eafc556f03626e6e848ba) · pinned Git submodule + Git LFS |
| MuJoCo, Isaac | `linker-lw-v0` · LW-v0 workstation / 工作站 | [linker-lw-v0 · assets v1.0.0](https://github.com/linker-bot/linker-sim-assets/tree/v1.0.0) |
| MuJoCo, Isaac | YCB grasp weights and objects / 抓取权重与物体 | [ycb-grasp-0.3.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/ycb-grasp-0.3.0) · weights for non-commercial research only / 权重仅供非商业研究使用 · [manifest and object terms](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/policy-gallery/ycb-grasp/manifest.yaml) |

Project licenses / 项目代码许可 · [Viser (MIT)](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/LICENSE) · [MuJoCo (Apache-2.0)](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/LICENSE) · [Isaac (Apache-2.0)](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/LICENSE).
