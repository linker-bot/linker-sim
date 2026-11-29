# Linker Sim

[English](README.md) · 简体中文

![Linker Sim 双臂工作站与 Viser、MuJoCo、Isaac Lab 三个项目](docs/images/banner.png)

回放一次真实采集、在笔记本上操作一台工作站，或在 GPU 上开发并行任务。从你的数据和机器出发，选择对应项目。

## 快速开始

点击项目名查看安装步骤。安装完成后，在该项目的克隆目录中运行表内命令。每个项目使用独立的 Python 环境。

| 使用场景 | 项目与安装 | 第一条命令 | 预期结果 |
| --- | --- | --- | --- |
| 回放已录制的机械臂与手部动作 | [linker-sim-viser](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/README_zh.md) | `uv run linker-sim-viser replay --demo` | 打开终端输出的网址并点击 **Play**。左手在第 60 帧闭合，到第 120 帧重新张开。 |
| 在 Apple Silicon Mac 或 Linux CPU 上操作 LW-v0 | [linker-sim-mujoco](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/docs/zh-CN/README.md) | `uv run linker-sim-mujoco play` | 打开终端输出的网址并点击场景。按 `I` 或 `K`，机械臂会跟随掌心目标移动。 |
| 在 Linux + NVIDIA GPU 上运行并行环境或开发训练任务 | [linker-sim-isaac](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/docs/zh-CN/README.md) | `uv run python examples/first_sim.py` | 无显示器也可运行。完成 600 步后，策略观测形状为 `(16, 52)`。 |

## 机器人模型与下载

[资产目录](https://github.com/linker-bot/linker-sim-assets/blob/main/README.zh-CN.md)列出了 URDF、MJCF、网格及各模型的验证状态。

- **MuJoCo 和 Isaac Lab** 通过 `linker-lw-v0` 包加载 LW-v0。在自己的工具中查看整台工作站、单个机械臂或灵巧手，可[下载 v1.0.0 源码包](https://github.com/linker-bot/linker-sim-assets/archive/refs/tags/v1.0.0.zip)。
- **Viser 回放**使用 `linker-robot-assets` 在 `321a1af` 的 A7 Lite 模型和手部解码器。按 [Viser 安装说明](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/README_zh.md#快速开始)拉取固定版本的子模块，并使用 Git LFS 下载网格。

## 工作流程

```mermaid
flowchart TD
    E["SDK 1.4 录制数据"] --> V["linker-sim-viser"]
    V --> T["逐帧检查 A7 Lite 姿态"]
    W["LW-v0 · AR5 + O6"] --> M["linker-sim-mujoco"]
    W --> I["linker-sim-isaac"]
    M --> P["CPU 物理仿真与交互控制"]
    I --> G["GPU 并行环境与任务开发"]
```

独立的 Viser 回放器按时间戳重建已记录的姿态。MuJoCo 自带的 Viser 查看器显示当前物理仿真的状态。MuJoCo 和 Isaac 共用 LW-v0 工作站资产，两者都可以运行 YCB 抓取示例。示例策略权重仅供非商业研究使用。 [策略说明](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/policy-gallery/ycb-grasp/manifest.yaml).

查看各项目的架构动画 · [Viser](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/docs/images/workstation-architecture-zh.gif) · [MuJoCo](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/docs/images/workstation-architecture-zh.gif) · [Isaac](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/docs/images/workstation-architecture-zh.gif)

## 文档

- [版本、运行平台和机器人资产](docs/compatibility.md)
- [Viser 回放格式与 UMI-Dex 转换](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/docs/replay.md)
- [MuJoCo 无显示器抓取课程](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/examples/pick_up_a_box.py)
- [Isaac 无显示器示例](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/examples/first_sim.py) · [训练任务模板](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/templates/task/README.md)

## 许可证

本仓库文档采用 [Apache-2.0](LICENSE)。各项目的代码、机器人资产和策略使用条款见[兼容表](docs/compatibility.md)。
