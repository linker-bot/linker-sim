# Linker Sim

English · [简体中文](README_zh.md)

![Linker Sim dual-arm workstation with Viser, MuJoCo and Isaac Lab](docs/images/banner.png)

Replay a recording, drive a workstation on your laptop, or build a parallel task on a GPU. Choose a project for the data and hardware you have.

## Quick start

Follow the installation steps linked in the Project column. Run the first command from that project’s checkout, using its own Python environment.

| Goal | Project and installation | First command | What to look for |
| --- | --- | --- | --- |
| Inspect recorded arm and hand movements | [linker-sim-viser](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/README.md) | `uv run linker-sim-viser replay --demo` | Open the printed URL and click **Play**. The left hand closes at frame 60 and opens again by frame 120. |
| Drive LW-v0 on an Apple Silicon Mac or Linux CPU | [linker-sim-mujoco](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/README.md) | `uv run linker-sim-mujoco play` | Open the printed URL and click the scene. Press `I` or `K` to move the palm target and watch the arm follow. |
| Build parallel environments or training tasks on Linux with an NVIDIA GPU | [linker-sim-isaac](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/README.md) | `uv run python examples/first_sim.py` | Runs headless. After 600 steps, the policy observation shape is `(16, 52)`. |

## Robot models and downloads

Browse the [asset catalog](https://github.com/linker-bot/linker-sim-assets) for URDF, MJCF, meshes and verification status.

- **MuJoCo and Isaac Lab** use the `linker-lw-v0` package for LW-v0. To inspect the workstation, individual arms or hands in your own tools, [download the v1.0.0 source ZIP](https://github.com/linker-bot/linker-sim-assets/archive/refs/tags/v1.0.0.zip).
- **Viser replay** uses A7 Lite models and hand decoders from `linker-robot-assets` at `321a1af`. Follow the [Viser setup](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/README.md#quick-start) to fetch the pinned submodule and its meshes with Git LFS.

## Workflows

```mermaid
flowchart TD
    E["SDK 1.4 episode"] --> V["linker-sim-viser"]
    V --> T["Inspect A7 Lite poses on a timeline"]
    W["LW-v0 · AR5 + O6"] --> M["linker-sim-mujoco"]
    W --> I["linker-sim-isaac"]
    M --> P["CPU physics and interactive control"]
    I --> G["GPU environments and task development"]
```

The standalone Viser replay tool reconstructs recorded poses along a timeline. MuJoCo’s built-in Viser viewer displays live simulation state. MuJoCo and Isaac share the LW-v0 workstation assets and both offer a YCB grasp demo. The demo policy weights are for non-commercial research only. [Policy manifest](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/policy-gallery/ycb-grasp/manifest.yaml).

Explore each project’s architecture · [Viser](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/docs/images/workstation-architecture-en.gif) · [MuJoCo](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/docs/images/workstation-architecture-en.gif) · [Isaac](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/docs/images/workstation-architecture-en.gif)

## Documentation

- [Versions, platforms and robot assets](docs/compatibility.md)
- [Viser recording format and UMI-Dex conversion](https://github.com/linker-bot/linker-sim-viser/blob/v0.1.0/docs/replay.md)
- [MuJoCo headless grasp lesson](https://github.com/linker-bot/linker-sim-mujoco/blob/4e435efb77f0a88f71ac820e8ce44e52b940d677/examples/pick_up_a_box.py)
- [Isaac headless example](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/examples/first_sim.py) · [Task template](https://github.com/linker-bot/linker-sim-isaac/blob/v2.0.0/templates/task/README.md)

## License

This repository’s documentation uses [Apache-2.0](LICENSE). See the [compatibility guide](docs/compatibility.md) for component licenses and policy terms.
