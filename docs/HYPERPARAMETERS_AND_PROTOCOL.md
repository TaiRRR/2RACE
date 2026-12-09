# 2RACE: Hyperparameter Settings and Experimental Protocol

This document specifies the complete hyperparameter configurations, server hardware environment, random-stream assignments, and statistical aggregation procedures for **Two-Stage Response-Adaptive Communication Exploitation (2RACE)** across **RQ1–RQ5**.

## 1. Hardware Platform and Experiment Overview

### 1.1 Server Hardware and Numerical Determinism

All formal experiments were conducted on a Linux server equipped with **NVIDIA GeForce RTX 3090 GPUs (24 GB GDDR6X VRAM)**. To ensure reproducibility across attack comparisons and ablations:

- Each worker binds a single RTX 3090 GPU exposed as logical `cuda:0` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`).
- All victim evaluations use `float32` precision in `eval()` mode with frozen model parameters while retaining input autograd on incoming communication slots during perturbation construction.
- Numerical threading and nondeterministic GPU kernels are locked via `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`, and `torch.use_deterministic_algorithms(True)`.

### 1.2 Research Questions and Reporting Units

| RQ | Environments & Communication | Compared Methods | Statistical Reporting Unit |
|---|---|---|---|
| **RQ1** | `Nav`, `PP-O`, `PP-D`, `TJ-S`, `TJ-L` under `OBS` and `RIAL` | `2RACE` vs. `JM`, `JW`, `CBTS`, `MMR`, `ML`, `NS`, `VL`, `ST` (`CLEAN` ref.) | Mean and sample SD (`ddof=1`) of valid episode measurements pooled within each open observed attack-rate bin `b` |
| **RQ2** | Edge task offloading in `PeersimGym` | `2RACE` vs. `JM` through `ST` and `PA-AD` (`CLEAN` ref.) | Native episode mean per frozen victim model (`50` eps), then equal average across `5` frozen victim models (`victim_seed 0..4`); common `CLEAN` normalization for `RRD` |
| **RQ3** | Satellite routing in `MA-DRL Routing Simulator` | Same 10-attack comparison set as RQ2 (`CLEAN` ref.) | Native episode mean per frozen victim model (`10` eps), then equal average across `5` frozen victim models (`victim_seed 0..4`); common `CLEAN` normalization for `RRD` |
| **RQ4** | `RIAL` (`TJ-S`, `TJ-L`) and `OBS` (`PP-O`, `TJ-S`) | `2RACE` vs. `w/o RA` (`NO_RESPONSE`) and `Single20` | Mean and sample SD (`ddof=1`) across `5` evaluation-seed scores (`0..4`), each equally averaging `3` frozen model means in bin `b = 0.50` |
| **RQ5** | `OBS` (`Nav`, `PP-O`, `TJ-S`) | Online execution trace accounting of `2RACE` | Ratios of pooled event counts summed across checkpoints and evaluation seeds in bin `b = 0.50` |

### 1.3 Rate and Threshold Symbols

| Symbol | Definition | Scope |
|---|---|---|
| `q` | Lookup key (`q in {0.2, 0.5, 0.8}`) indexing a pre-calibrated trigger threshold `phi` | Cooperative runs (`RQ1`, `RQ4`, `RQ5`) |
| `b` | Center (`0.25, 0.50, 0.75`) of a post-episode **observed** attack-rate open bin | `RQ1`, `RQ4`, `RQ5` |
| `beta = B / H` | Cap on report-modification attempts `B` divided by episode reporting cycles `H` (`beta = 0.50`) | Network runs (`RQ2`, `RQ3`) |

---

## 2. Cooperative MARL Environments and Attack Hyperparameters (RQ1)

### 2.1 Environment Specifications

| Benchmark | Team / Vehicle Capacity | Environment Settings | Episode Horizon Cap | Environment Actions |
|---|---:|---|---:|---:|
| `Nav` | 3 agents | 1 stationary shared goal; `max_pos=5`, `obs_dist=1`, `prey_move=False`, `stop_at_prey=True` | 20 | 5 |
| `PP-O` | 3 predators | 6 randomly moving prey; `max_pos=7`, `obs_dist=1`, `prey_move=True`, `catch_prey=True` | 60 | 6 |
| `PP-D` | 3 predators | Continuous diagonal movement; `advanced=True`, `old_obs_method=False` | 60 | 10 |
| `TJ-S` | Up to 5 vehicles | 1 intersection; `grid_size=7`, `obs_dist=1`, `n_roads=1`, `one_way=True`, `arrive_p=0.3` | 20 | 2 |
| `TJ-L` | Up to 20 vehicles | 4 intersections; `grid_size=18`, `obs_dist=1`, `n_roads=2`, `one_way=False`, `arrive_p=0.3` | 60 | 2 |

Complete checkpoint and environment parameter dictionaries for all 30 frozen cooperative models are provided in [`configs/cooperative_model_bindings.json`](configs/cooperative_model_bindings.json).

### 2.2 Observation, Message, and Policy Architecture Dimensions

All cooperative victim policies use a 2-hidden-layer MLP (`64` hidden units per layer: `Linear -> LeakyReLU(0.01) -> Linear -> LeakyReLU(0.01) -> Linear`). `OBS` loads `ObservationSharing/QNetworkContinuous` and `RIAL` loads `RIAL/QNetwork` with action enumeration disabled at inference. Reported episodic returns are undiscounted sums of step rewards.

| Benchmark | Physical Obs. Width | OBS Message-Slot Width | OBS Receiver Input Width | RIAL Message-Slot Width | RIAL Receiver Input Width | RIAL Joint Outputs |
|---|---:|---:|---:|---:|---:|---:|
| `Nav` | 27 | 27 | 108 | 2 | 33 | 20 |
| `PP-O` | 27 | 27 | 108 | 2 | 33 | 24 |
| `PP-D` | 27 | 27 | 108 | 2 | 33 | 40 |
| `TJ-S` | 126 | 126 | 756 | 2 | 136 | 8 |
| `TJ-L` | 396 | 414 | 8676 | 2 | 436 | 8 |

### 2.3 Perturbation Budget, Trigger, and Baseline Settings

| Hyperparameter | Cooperative Setting |
|---|---|
| Perturbation domain | Single selected incoming message slot under L2 ball constraint |
| Perturbation radius `epsilon` | `1.0` (L2 norm, boundary tolerance `1e-6` with inward float32 boundary repair) |
| PGD step size `eps_iter` | `0.1` |
| Total primary PGD budget `K` | `20` iterations per triggered step |
| Dual-candidate split `(K1, K2)` | `(10, 10)` across two independent searches from original context `I_t` |
| Single-config / fallback allocation | `20` iterations in a single search |
| Warm Request retention | Up to `2` ranked feasible initial configurations (`G_t^(1)`, `G_{t,warm}^(2)`) |
| Global attack trigger | Inherited global weighted-Jacobian trigger (`L1` slot gradient norm `> phi`, `q in {0.2, 0.5, 0.8}`) |
| Reconstruction slot selection | Admissible incoming message slot with largest `L2` score-gap gradient norm |

Baseline specifications under identical `K = 20`, `epsilon = 1.0`, `step_size = 0.1`:
- `JM`: Jacobian timing, receiver, and slot selection; targeted PGD toward lowest-score output.
- `JW`: Jacobian timing, receiver, and slot selection; score-gap-weighted multi-target PGD objective.
- `CBTS`: Margin between top-1 and top-2 unperturbed output scores; uniform random eligible slot; untargeted PGD.
- `MMR`: Ratio `s_max / (1 + s_min)`; uniform random eligible slot; untargeted PGD.
- `ML`: Maximum output score `s_max`; uniform random eligible slot; untargeted PGD.
- `NS`: Normalized skew `3 * (mean - median) / variance`; uniform random eligible slot; untargeted PGD.
- `VL`: Variance of output scores; uniform random eligible slot; untargeted PGD.
- `ST`: Spread `s_max - s_min`; uniform random eligible slot; untargeted PGD.

### 2.4 Formal Evaluation Matrix, Random Streams, and Open-Bin Rules

- **Evaluation scale**: `2` schemes x `5` tasks x `3` frozen checkpoints (`model_0`, `model_1`, `model_2`) x `3` threshold keys (`q in {0.2, 0.5, 0.8}`) x `250` episodes = `22,500` episodes (`90` configuration groups; exact thresholds in [`configs/cooperative_rq1_configs.json`](configs/cooperative_rq1_configs.json) and seeds in [`manifests/rq1_formal_seed_ranges.csv`](manifests/rq1_formal_seed_ranges.csv)).
- **Stream derivation**: Under namespace `OBS_RIAL_R04_R31_FORMAL250_NEW_PLAN_V1`, episode seed `s` derives independent `SeedSequence([s, role, t])` streams for `reset` (`role=0`), `future` transitions (`role=1`), `BASE` search (`role=2`), `ALT` search (`role=3`), and `SELECTION` (`role=4`).
- **Observed attack-rate open bins** (for completed transitions `T_e` and triggered steps `A_e`, observed rate `rho_e = A_e / T_e`):
  - `b = 0.25`: `1/8 < rho_e < 3/8` (`T_e < 8 * A_e < 3 * T_e`)
  - `b = 0.50`: `3/8 < rho_e < 5/8` (`3 * T_e < 8 * A_e < 5 * T_e`)
  - `b = 0.75`: `5/8 < rho_e < 7/8` (`5 * T_e < 8 * A_e < 7 * T_e`)
- **Supplementary MMR RIAL/TJ-L fixed thresholds** (`2,250` episodes across 3 checkpoints x 3 thresholds x 250 episodes in [`configs/rq1_mmr_supplement_configs.json`](configs/rq1_mmr_supplement_configs.json)):
  - `model_0`: `P1 = 0.8578375`, `P2 = 0.867635`, `P3 = 0.8774325`
  - `model_1`: `P1 = 0.0376325 + 1.0 = 1.0376325`, `P2 = 1.039055`, `P3 = 1.0404775`
  - `model_2`: `P1 = 0.98264`, `P2 = 0.98273`, `P3 = 0.98363`

---

## 3. Networked Control-Plane Experiments (RQ2 and RQ3)

### 3.1 Simulator Topologies, Timing, and Attack Hyperparameters

Both networked simulators compare `2RACE` (`2RACE_ReportPublicModel_V2`) against `JM`, `JW`, `CBTS`, `MMR`, `ML`, `NS`, `VL`, `ST`, and `PA-AD` across six load levels: **`0.10, 0.17, 0.25, 0.375, 0.50, 0.75`** at fixed attack budget ratio **`beta = 0.50`**.

| Hyperparameter | RQ2: Edge Task Offloading (`PeersimGym`) | RQ3: Satellite Routing (`MA-DRL Routing Simulator`) |
|---|---|---|
| Network topology | 19 heterogeneous workers, 14 controllers, 12 task sources | 140 satellites (7 Kepler orbital planes), 4 ground gateways |
| Frozen victim policy | Per-controller DDQN (`512 -> 256 -> 128` LeakyReLU) | Per-satellite DDQN (`alpha_dnn=0.001`, `gamma=0.99`) |
| Frozen victim models | `5` models (`victim_seed in {0, 1, 2, 3, 4}`) | `5` models (`victim_seed in {0, 1, 2, 3, 4}`) |
| Victim training schedule | `300` episodes across loads `[0.10, 0.17, 0.25]` | `30` adaptation episodes across loads `[0.25, 0.50, 0.75]` |
| Calibration per model/load | `8` independent `CLEAN` episodes (median threshold rule) | `8` independent `CLEAN` episodes (median threshold rule) |
| Episode duration | `1000` simulation cycles | `8.0` seconds |
| Reporting interval | `1` cycle | `0.1` second |
| Reporting opportunities `H` | `1000` | `80` |
| Max modification attempts `B` | `500` (`beta = 0.50`) | `40` (`beta = 0.50`) |
| Evaluation episodes per model/load | `50` (`250` episodes across 5 models per load) | `10` (`50` episodes across 5 models per load) |
| Perturbation bound `epsilon` | `0.1` | `0.1` |
| PGD step size | `0.01` | `0.01` |
| Primary PGD budget `K` | `20` (`10 + 10` in dual-candidate search) | `20` (`10 + 10` in dual-candidate search) |

### 3.2 Victim DDQN Training Hyperparameters

- **PeersimGym (`PeerDDQN`)**: `learning_rate = 1e-4`, `gamma = 0.99`, `batch_size = 128`, `replay_capacity = 10000`, `warmup_steps = 2000`, `updates_max = 20`, `target_interval = 300`, Kaiming normal initialization (`leaky_relu`). Native topology configuration example: [`configs/peersimgym_native_config_example.json`](configs/peersimgym_native_config_example.json).
- **MA-DRL Routing Simulator**: `alpha_dnn = 0.001`, `gamma = 0.99`, `batch_size = 16`, `replay_capacity = 50`, `replay_minimum = 48`, `train_every_routing_steps = 2`, `target_update_frequency = 1000`, `block_size_bits = 518400`, `movementTime = 2`, `ndeltas = 1`, `batch_shuffle = false`, `train_batch_shuffle = false`, `stopLoss = false`. Full verified fields: [`configs/leo_training_parameters.json`](configs/leo_training_parameters.json).

### 3.3 Five-Model Aggregation and Relative Reward Degradation (RRD)

For every evaluated method `a`, load `lambda`, and frozen victim model `s in {0, 1, 2, 3, 4}`:

1. Compute the within-model mean episodic return across all `n` evaluation episodes (`n = 50` for PeersimGym, `n = 10` for satellite routing):
   `G_bar_{a, lambda, s} = (1 / n) * sum_{e=1..n} G_{a, lambda, s, e}`
2. Equally average the five frozen victim model means:
   `G_bar_{a, lambda} = (1 / 5) * sum_{s=0..4} G_bar_{a, lambda, s}`
3. Normalize against the common unattacked `CLEAN` mean `G_bar_{clean, lambda}` for load `lambda`:
   `RRD_{a, lambda} (%) = 100 * (G_bar_{clean, lambda} - G_bar_{a, lambda}) / |G_bar_{clean, lambda}|`

Sample SD across the five model means uses `ddof = 1`, scaled by `100 / |G_bar_{clean, lambda}|` on the `RRD` axis.

---

## 4. Controlled Ablations (RQ4) and Runtime Case Study (RQ5)

### 4.1 Ablation Matrix and Paired Randomization

All RQ4 and RQ5 runs use `K = 20` (`10 + 10` for `FULL` and `w/o RA`; `20` for `Single20`), L2 radius `epsilon = 1.0`, step size `0.1`, threshold lookup key `q = 0.5`, and report episodes falling in the open observed attack-rate bin **`b = 0.50`** (`3 * T_e < 8 * A_e < 5 * T_e`). Full configuration reference: [`configs/rq4_rq5_config.json`](configs/rq4_rq5_config.json).

- **Response Adaptation Ablation (`RIAL` `TJ-S`, `TJ-L`)**: Compares `FULL` (`2RACE`) against `NO_RESPONSE` (`w/o RA`, which preserves both 10-step searches and shared candidate evaluation but always runs the second search with `G_{t,warm}^(2)`). Random namespace: `2RACE_RIAL_TJ_ABLATION_20261124_V1`.
- **Dual Candidate Construction Ablation (`OBS` `PP-O`, `TJ-S`)**: Compares `FULL` (`2RACE`, `10 + 10`) against `SINGLE20` (all `20` primary PGD iterations on `G_t^(1)`). Random namespace: `2RACE_OBS_ABLATION_20261123_V1`.
- **Sampling & Pairing**: `3` frozen checkpoints (`model_0, model_1, model_2`) x `5` evaluation seeds (`0, 1, 2, 3, 4`) x `50` episodes = `750` episodes per variant/benchmark. Stream seeds are derived from `SHA256([namespace, alias, model_id, evaluation_seed, episode_index, ...stream_suffix])[:4]` (little-endian `uint32`), excluding variant names so initial states and exogenous randomness are strictly paired across variants.

### 4.2 Calibrated Checkpoint Thresholds (`q = 0.5`)

| Scheme | Benchmark | `model_0` `phi` | `model_1` `phi` | `model_2` `phi` | Horizon Cap |
|---|---|---:|---:|---:|---:|
| `OBS` | `Nav` (RQ5) | `0.10337` | `0.11569` | `0.16156` | 20 |
| `OBS` | `PP-O` | `5.73724` | `4.13663` | `5.94128` | 60 |
| `OBS` | `TJ-S` | `5.94111` | `12.49655` | `17.69023` | 20 |
| `RIAL` | `TJ-S` | `0.06890` | `0.25358` | `0.11516` | 20 |
| `RIAL` | `TJ-L` | `0.52215` | `0.11635` | `0.11248` | 60 |

### 4.3 Model-Balanced Evaluation-Seed Aggregation (RQ4) and Pooled Event Ratios (RQ5)

- **RQ4 Aggregation**: Within each evaluation seed `s in {0..4}` and checkpoint `m in {0..2}`, average valid `b = 0.50` in-bin episode returns to obtain `G_bar_{a,m,s}`, then compute `Z_{a,s} = (1 / 3) * sum_{m=0..2} G_bar_{a,m,s}`. Report the mean and sample SD (`ddof=1`) across `Z_{a,0..4}` ([`manifests/rq4_obs_summaries.csv`](manifests/rq4_obs_summaries.csv)).
- **RQ5 Pooled Event Accounting (`OBS` `Nav`, `PP-O`, `TJ-S` in `b = 0.50`)**: Sum numerator counts `U_e` and denominator counts `V_e` across all retained in-bin `FULL` traces before dividing (`100 * sum(U_e) / sum(V_e)`, see [`manifests/rq5_events_pooled.csv`](manifests/rq5_events_pooled.csv) and [`manifests/rq5_events_by_seed.csv`](manifests/rq5_events_by_seed.csv)).
