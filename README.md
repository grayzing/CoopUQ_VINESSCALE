# CoopUQ: Robust Multi-Robot Social Navigation via Uncertainty-Aware Cooperative Forecasting

![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-b31b1b)
[![CoRL 2026](https://img.shields.io/badge/CoRL-2026-blue)](https://2026.corl.org/)
[![Website](https://img.shields.io/badge/Website-CoopUQ-orange)](https://coopuq.github.io/)
![YouTube](https://img.shields.io/badge/YouTube-Coming%20Soon-red)
[![Lab](https://img.shields.io/badge/Lab-TASL-green)](https://tasl-lab.github.io/)

[Zehao Wang](https://zehaowang983.github.io/)<sup>1</sup>, [Jianpeng Yao](https://jianpengyao.github.io/)<sup>2</sup>, [Yuping Wang](https://www.linkedin.com/in/yuping-wang-5a7178185/)<sup>3</sup>, [Yiping Li](https://camis-uga.github.io/lab/)<sup>4</sup>, [Jiaqi Li](https://songard.github.io/)<sup>5</sup>, [Zhixu Li](https://www.cs.ucr.edu/~zli538/)<sup>2</sup>, [Kanghoon Lee](https://www.linkedin.com/in/kanghoon-lee-675053204/)<sup>6</sup>, Jinfeng Wang<sup>2</sup>, [Cong Liu](https://intra.ece.ucr.edu/~cong/)<sup>2</sup>, [Zhaowei Tan](https://cs.ucr.edu/~ztan/index.html)<sup>2</sup>, [Jinkyoo Park](https://silab.kaist.ac.kr/)<sup>6</sup>, [Jiachen Li](https://jiachenli94.github.io/)<sup>1\*</sup>

<sup>1</sup>Georgia Institute of Technology &nbsp; <sup>2</sup>University of California, Riverside &nbsp; <sup>3</sup>University of Michigan &nbsp; <sup>4</sup>University of Georgia &nbsp; <sup>5</sup>New York University &nbsp; <sup>6</sup>KAIST &nbsp; <sup>\*</sup>Corresponding author

---

## Abstract

Reinforcement learning enables mobile robots to make fast and scalable navigation decisions in constrained human-shared environments. However, directly extending single-robot approaches to multi-robot settings often fails to ensure safety and efficiency, especially under occlusions and out-of-distribution (OOD) scenarios, where individual robots may overlook potential risks or make inaccurate predictions.

We propose **CoopUQ**, a multi-robot social navigation framework that bridges uncertainty-aware cooperative occupancy forecasting and robust decision making. CoopUQ predicts future occupancy grid maps (OGMs) through cross-robot spatiotemporal feature fusion and further leverages forecasts and their uncertainty to guide the policy via constrained multi-agent reinforcement learning, where the cost penalizes navigation through regions predicted to be occupied or highly uncertain.

---

## Key Features

- **Cooperative OGM forecasting** — Each robot encodes its LiDAR history into a spatiotemporal feature and shares it with neighboring robots, so that forecasts cover regions a single robot cannot see.
- **Cross-robot spatiotemporal fusion** — Neighboring features are aligned to the ego frame and fused by cross-agent spatial attention and multi-head self-attention.
- **Stochastic forecasting with uncertainty** — A VAE decodes the future OGMs non-autoregressively; multiple samples give the predicted OGMs and their uncertainty maps.
- **Constrained multi-agent RL** — A shared MAPPO-Lagrangian policy is constrained by a cost that penalizes entering regions predicted to be occupied or highly uncertain.
- **5G network co-simulation (optional)** — Cross-robot feature sharing can run over a simulated 5G NR link (ns-3 5G-LENA with Sionna RT ray-traced channels in the same geometry as the Unity scene) instead of an ideal exchange, so latency, loss and stale features affect the forecasts. See [Network Co-Simulation](#network-co-simulation).

---

## Method Overview

<p align="center">
  <img src="assets/images/arch.png" alt="CoopUQ Architecture" width="95%"/>
</p>

Each robot converts its LiDAR history into past OGMs and shares the encoded spatiotemporal feature with the other robots. The fused feature is decoded by a VAE into future OGMs and an uncertainty map, which the constrained multi-agent policy uses both as observation and to define its cost.

---

## Simulation Environments

<p align="center">
  <img src="assets/videos/simulation.gif" alt="CoopUQ in the Unity3D simulator" width="100%"/>
</p>

`simulator/` is a Unity3D project that builds scenes from a text description, with any
layout and any number of robots and pedestrians; see [simulator/README.md](simulator/README.md).

### Visualization

Visualize navigation trajectories from above:

```bash
bash onpolicy/scripts/visualize.sh iid iid.mp4      # iid, ood, ood_faster or ood_denser
```

<p align="center">
  <img src="assets/videos/simulation/iid_n3.gif" alt="In-distribution, 3 robots" width="32%"/>
  <img src="assets/videos/simulation/iid_n5.gif" alt="In-distribution, 5 robots" width="32%"/>
  <img src="assets/videos/simulation/iid_n10.gif" alt="In-distribution, 10 robots" width="32%"/>
</p>
<p align="center">
  <img src="assets/videos/simulation/unseen_n3.gif" alt="Unseen layout, 3 robots" width="32%"/>
  <img src="assets/videos/simulation/unseen_n5.gif" alt="Unseen layout, 5 robots" width="32%"/>
  <img src="assets/videos/simulation/unseen_n10.gif" alt="Unseen layout, 10 robots" width="32%"/>
</p>
<p align="center">
  <img src="assets/videos/simulation/rushing_n3.gif" alt="Rushing pedestrians, 3 robots" width="32%"/>
  <img src="assets/videos/simulation/rushing_n5.gif" alt="Rushing pedestrians, 5 robots" width="32%"/>
  <img src="assets/videos/simulation/rushing_n10.gif" alt="Rushing pedestrians, 10 robots" width="32%"/>
</p>
<p align="center">
  <img src="assets/videos/simulation/denser_n3.gif" alt="Denser crowd, 3 robots" width="32%"/>
  <img src="assets/videos/simulation/denser_n5.gif" alt="Denser crowd, 5 robots" width="32%"/>
  <img src="assets/videos/simulation/denser_n10.gif" alt="Denser crowd, 10 robots" width="32%"/>
</p>

<p align="center">
  <img src="assets/images/legend.png" alt="Legend: robot, recent positions, robot's goal, goal reached, pedestrian, social zone (0.6 m)" width="80%"/>
</p>

---

## Environment Setup

- [Directory Structure](#directory-structure)
- [Installation](#installation)
- [Evaluation](#evaluation)
- [Training](#training)
- [Network Co-Simulation](#network-co-simulation)
- [Common Issues](#common-issues)

---

## Directory Structure

```
CoopUQ/
├── predictor/                  # Cooperative OGM forecaster
│   ├── scripts/                #   Model arch
│   └── checkpoints/            #   Checkpoint
├── onpolicy/                   # Constrained multi-agent RL
│   ├── algorithms/             #   MAPPO-Lagrangian and networks
│   ├── runner/                 #   Rollout, cost computation, evaluation loop
│   ├── envs/                   #   Unity3D simulator interface
│   ├── utils/                  #   Buffers, value normalization, LiDAR-to-OGM
│   ├── scripts/
│   │   ├── eval/               #   eval_unity.py, summarize_eval.py
│   │   ├── train/              #   train_unity.py (training entry point)
│   │   ├── eval.sh             #   Evaluation on the four settings
│   │   └── visualize.sh        #   Top-down trajectory videos
│   ├── config.py               #   All arguments, including the --comm_* flags
│   └── checkpoints/            #   Checkpoint
├── cosim/                      # Network co-simulation (Unity <-> ns-3 5G-LENA + Sionna RT)
│   ├── comm.py                 #   Comm models (perfect / ns3 / fixed / trace), deadlines, ages, logs
│   ├── fusion.py               #   Cooperative forecast with per-link message age
│   ├── ns3_bridge.py           #   Lockstep TCP bridge, one ns-3 process per rollout thread
│   ├── geometry.py, frames.py, materials.py
│   │                           #   Unity geometry, Unity <-> Sionna frame transform, ITU materials
│   ├── export_scene.py         #   Unity build -> Sionna RT scene (Mitsuba XML + PLY)
│   ├── validate_scene.py       #   Checks an exported scene against the Unity geometry
│   ├── ns3/coopuq-nr-cosim.cc  #   ns-3 5G-LENA + Sionna RT scenario
│   ├── scenes/                 #   Exported radio scenes, one per layout
│   └── install_ns3.sh          #   No-root installer of ns-3.49, 5G-LENA v5.3, sionna-rt 1.2.0
├── docs/
│   ├── cosim.md                # Full co-simulation guide: install, export, timing, limits
│   ├── ood_trials.md           # OOD results: perfect / fixed 150 ms / ns-3 n78, 3 trials
│   └── figures/ood_trials/     #   Plots and per-trial CSV for that page
├── simulator/                  # Unity3D project that generates simulation scenes
├── unity_envs/                 # Unity3D simulator builds (downloaded separately)
```

---

## Installation

### 1. Create the Conda Environment

```bash
conda create -n coopuq python=3.10
conda activate coopuq
```

### 2. Install the Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

The code was tested with Python 3.10, PyTorch 2.6, NumPy 1.23, Gym 0.26 and `mlagents-envs` 1.2.

### 3. Set Up the Simulator

Download the Unity3D builds from [Hugging Face](https://huggingface.co/datasets/tasl-lab/CoopUQ-unity-envs)
and unpack them in the repository root (see [unity_envs/README.md](unity_envs/README.md) for the builds):

```bash
pip install -U huggingface_hub
hf download tasl-lab/CoopUQ-unity-envs CoopUQ_unity_envs.tar.gz --repo-type dataset --local-dir .
tar -xzf CoopUQ_unity_envs.tar.gz      # extracts into unity_envs/
chmod +x unity_envs/*.x86_64
```

### 4. Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import onpolicy, predictor, mlagents_envs; print('CoopUQ OK')"
```

The network co-simulation needs a separate install; see [Network Co-Simulation](#network-co-simulation).

---

## Evaluation

Evaluate on all four settings:

```bash
bash onpolicy/scripts/eval.sh
```

Evaluate selected settings, or change the seed, the number of evaluation rounds and the simulator port:

```bash
bash onpolicy/scripts/eval.sh iid ood_denser
SEED=2 EPISODES=24 BASE_PORT=19006 bash onpolicy/scripts/eval.sh
```

Pass further arguments to `eval_unity.py` with `EXTRA`, for example a communication model:

```bash
EXTRA='--comm_model fixed --comm_latency_ms 50 --comm_loss 0.1' bash onpolicy/scripts/eval.sh iid
```

Print the summary of finished evaluations again:

```bash
python onpolicy/scripts/eval/summarize_eval.py
```

---

## Training

`onpolicy/scripts/train/train_unity.py` takes the same arguments as `eval_unity.py`, plus the
training ones (`--num_env_steps`, `--n_rollout_threads`, `--episode_length`, ...). A full command,
fine-tuning under recorded 5G latencies, is in [docs/cosim.md](docs/cosim.md#5-running).

---

## Network Co-Simulation

By default (`--comm_model perfect`) every robot receives every peer's feature of the same step,
with no latency or loss. The `cosim/` package replaces that exchange with a communication model:

| `--comm_model` | What it simulates | Use for |
|---|---|---|
| `perfect` (default) | Ideal exchange; the original code path | Reproducing the paper |
| `ns3` | ns-3 5G-LENA NR (robots are UEs of one gNB, an edge relay forwards each message to the peers), channels ray-traced by Sionna RT in the Unity scene's geometry | Evaluation, recording traces |
| `fixed` | Constant latency (`--comm_latency_ms`) and loss probability (`--comm_loss`) | Ablations |
| `trace` | Resamples latencies recorded by `ns3` runs (`--comm_trace`) | Training |

For ego robot *j*, the runner fuses the newest feature of each peer *i* that arrived within
`--comm_deadline_ms` (default 150 ms) and is at most `--comm_max_age` steps old (default 2);
stale features are warped with the pose the peer had when it encoded them. With
`--comm_model fixed --comm_latency_ms 0` the result is bit-identical to `perfect`.

**Install** (no root; ns-3 3.49, 5G-LENA v5.3, sionna-rt 1.2.0 in its own Python 3.12 venv):

```bash
bash cosim/install_ns3.sh            # installs into ../ns3-cosim-deps/
source ../ns3-cosim-deps/env.sh      # sets NS3_DIR, COOPUQ_SIONNA_PY, DRJIT_LIBLLVM_PATH
```

**Radio scenes.** Scenes for all released builds are in `cosim/scenes/`. They are exported from
the Unity builds themselves, and re-exported at start-up if a build's geometry hash changed. To
export and check them by hand:

```bash
python -m cosim.export_scene --all-released --all-configs
python -m cosim.validate_scene [layout ...] [--sionna]
```

**Run:**

```bash
source ../ns3-cosim-deps/env.sh
EXTRA='--comm_model ns3 --comm_payload feature_fp16 --comm_log_dir results/comm/iid_ns3' \
    bash onpolicy/scripts/eval.sh iid
```

Network parameters go to the ns-3 scenario with `--comm_ns3_args` (e.g.
`--comm_ns3_args="--bandwidth=40e6 --numerology=2"`). Per-run summaries, per-step age matrices and
latency traces are written to `--comm_log_dir`.

**Cost.** Live ns-3 with Sionna RT on a CPU takes roughly 0.7–2.6 s of wall time per 0.2 s
simulation step, so use `ns3` for evaluation and `trace` or `fixed` for training. Pedestrian and
robot blockage, inter-cell interference and payload quantization error are not modelled.

See [docs/cosim.md](docs/cosim.md) for the full guide: topology, defaults, timing, payload sizes,
measured results and limitations.

---

## Common Issues

**The simulator does not start / `UnityTimeOutException`**
- Make sure the builds are executable (`chmod +x unity_envs/*.x86_64`) and that `UnityPlayer.so` is in `unity_envs/`.
- A previous run may still hold the port; use another one with `BASE_PORT=<port>`.

**`evaluation failed`**
- The full log of each setting is in `results/log_<setting>_seed_<seed>.log`.

**`numpy` errors on import**
- The code requires `numpy<2.0`; reinstall with `pip install "numpy<2.0"`.

**`--comm_model`: invalid choice**
- `cosim/` could not be imported, so only `perfect` is available. Run from the repository root or install with `pip install -e .`.

**ns-3 / Sionna errors with `--comm_model ns3`**
- Run `source ../ns3-cosim-deps/env.sh` first. The ns-3 log of each thread is in `<comm_log_dir>/<tag>/ns3_rank*.log`.
- Sionna RT conflicts with the ML-Agents `numpy` pin, which is why it lives in its own venv; do not install it into the `coopuq` environment.

---

## Acknowledgements

We sincerely thank the researchers and developers for [MAPPO](https://github.com/marlbenchmark/on-policy), [MACPO / MAPPO-Lagrangian](https://github.com/chauncygu/Multi-Agent-Constrained-Policy-Optimisation), [SOGMP](https://github.com/TempleRAIL/SOGMP), and [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents), [ns-3](https://www.nsnam.org/), [5G-LENA](https://5g-lena.cttc.es/), and [Sionna RT](https://github.com/NVlabs/sionna-rt) for their amazing work.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2026coopuq,
  title     = {CoopUQ: Robust Multi-Robot Social Navigation via
               Uncertainty-Aware Cooperative Forecasting},
  author    = {Wang, Zehao and Yao, Jianpeng and Wang, Yuping and
               Li, Yiping and Li, Jiaqi and Li, Zhixu and Lee, Kanghoon and
               Wang, Jinfeng and Liu, Cong and Tan, Zhaowei and
               Park, Jinkyoo and Li, Jiachen},
  booktitle = {10th Conference on Robot Learning (CoRL)},
  year      = {2026}
}
```

<p align="center">
  <a href="https://tasl-lab.github.io/">
    <img src="assets/images/tasl.svg" alt="TASL Lab" height="28"/>
  </a>
  &nbsp;&nbsp;
  <a href="https://tasl-lab.github.io/">More Works from TASL</a>
</p>
