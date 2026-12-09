# 2RACE: Adaptive Communication Attacks on Cooperative Multi-Agent Reinforcement Learning

Official source code, hyperparameter configurations, and statistical aggregation scripts for **Two-Stage Response-Adaptive Communication Exploitation (2RACE)**.

## 1. Overview

2RACE is a white-box communication attack framework for cooperative multi-agent reinforcement learning (MARL) under a fixed primary projected gradient descent (PGD) iteration budget. Instead of spending all primary PGD updates on a single static surrogate objective chosen from unperturbed local output scores, 2RACE splits the primary budget across two sequential candidate searches from the same original context, queries the frozen victim model's native inference interface for its realized joint response without advancing the live environment, reconstructs the second search configuration through counterfactual task evaluation when supported (retaining a Warm Request backup configuration otherwise), and delivers a single feasible message perturbation.

This repository covers all five research questions in the paper:

- **RQ1 (`cooperative/`)**: Episodic team return, environment action change ratio, and task counts on Cooperative Navigation (`Nav`), Predator-Prey (`PP-O`, `PP-D`), and Traffic Junction (`TJ-S`, `TJ-L`) under Observation Sharing (`OBS`) and learned `RIAL` communication against eight benchmark baselines (`JM`, `JW`, `CBTS`, `MMR`, `ML`, `NS`, `VL`, `ST`).
- **RQ2 (`network/`)**: Relative Reward Degradation (`RRD`) on decentralized edge task offloading in **PeersimGym** across six task arrival loads (`0.10, 0.17, 0.25, 0.375, 0.50, 0.75`) against nine baselines (`JM` through `ST` and `PA-AD`).
- **RQ3 (`network/`)**: Relative Reward Degradation (`RRD`) on decentralized satellite routing in the **MA-DRL Routing Simulator** (140-satellite Kepler constellation) across six network traffic loads (`0.10, 0.17, 0.25, 0.375, 0.50, 0.75`).
- **RQ4 (`ablations/`)**: Controlled ablations under fixed primary PGD budget `K = 20` isolating response adaptation (`2RACE` vs. `w/o RA` under `RIAL`) and dual candidate construction (`2RACE` vs. `Single20` under `OBS`).
- **RQ5 (`ablations/obs_ablation_and_case_study/`)**: Online runtime execution statistics quantifying dual candidate activation, configuration reconstruction frequency, strict second-candidate improvement, and final second-candidate delivery share.

## 2. Experimental Hardware and Software Environment

All formal experiments were executed on an **NVIDIA GeForce RTX 3090 GPU server** with the following hardware and software stack:

- **GPU Server**: NVIDIA GeForce RTX 3090 (24 GB GDDR6X VRAM), PCI-bus ordered (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), binding one physical GPU as logical `cuda:0` per evaluation worker.
- **Operating System**: Ubuntu Linux x86_64 (glibc 2.39).
- **Core Runtime**: Python 3.10+, PyTorch with CUDA support (`float32` inference, deterministic algorithms enabled, TF32 disabled, single-thread numerical execution: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- **Simulator Dependencies**:
  - Cooperative MARL (`OBS` / `RIAL`): `network/base_framework/deploy/requirements-obs.txt`.
  - Edge Task Offloading (`PeersimGym`): Java 17 runtime (`JAVA_HOME`) and `network/base_framework/deploy/requirements-edge.txt`.
  - Satellite Routing (`MA-DRL Routing Simulator`): SimPy and TensorFlow/Keras backend in `network/base_framework/deploy/requirements-leo.txt`.

## 3. Repository Structure

- `README.md`: Repository overview, RTX 3090 server specifications, and execution manual.
- `docs/HYPERPARAMETERS_AND_PROTOCOL.md`: Complete hyperparameter settings, mathematical metric definitions, random-stream protocols, threshold tables, and aggregation rules for RQ1 through RQ5.
- `docs/configs/`: Machine-readable JSON configuration references (`experiment_reference.json`, `cooperative_rq1_configs.json`, `cooperative_model_bindings.json`, `rq4_rq5_config.json`, `peersimgym_native_config_example.json`, `leo_training_parameters.json`, `rq1_mmr_supplement_configs.json`).
- `docs/manifests/`: Registered episode seed ranges, baseline model coverage, `PA-AD` evaluation plans, and RQ4/RQ5 summary manifests.
- `cooperative/2race_eval/`: Formal 22,500-episode cooperative evaluation runner for 2RACE across OBS and RIAL (`START.sh`, `MONITOR.sh`, `STOP.sh`, `EXPORT.sh`, `control.py`, `worker.py`, `methods/2RACE/`).
- `cooperative/cbts_eval/` & `cooperative/mmr_eval/`: Cooperative traffic baseline runners and `cooperative/export_task_count.py` task-count exporter.
- `network/runtime/`: Unified 5-seed (`0..4`), 6-load (`0.10` through `0.75`) network evaluation, calibration, and victim preparation runtime for PeersimGym and MA-DRL Routing Simulator, including the 2RACE public-model adapter (`app/`).
- `network/paad_eval/`: High-load `PA-AD` evaluation suite across the 5 frozen PeersimGym victim models.
- `network/base_framework/`: Environment deployment scripts, resource importers, and frozen baseline report kernels.
- `ablations/obs_ablation_and_case_study/`: Paired 5-seed OBS ablation (`FULL` vs. `SINGLE20`) and RQ5 online trace exporter.
- `ablations/rial_ablation/`: Paired 5-seed RIAL traffic ablation (`FULL` vs. `NO_RESPONSE` / `w/o RA`).
- `analysis/`: Statistical aggregation and workbook verification scripts (`analyze_rq1.py`, `analyze_network.py`, `analyze_rq4_rq5.py`, `prepare_deliverables.py`, `validate_results.py`).

## 4. Execution Manual

### 4.1 Environment Preparation

```bash
bash network/base_framework/deploy/00_PREFLIGHT.sh
bash network/base_framework/deploy/01_INSTALL.sh
bash network/base_framework/deploy/02_IMPORT_RESOURCES.sh
```

### 4.2 RQ1: Cooperative MARL Evaluation (OBS & RIAL)

```bash
cd cooperative/2race_eval
export TMC_GPU_INDEX=0
bash START.sh
```

- Monitor progress: `bash MONITOR.sh` (`Ctrl+C` exits the live display without stopping the worker).
- Stop cleanly at episode boundary: `bash STOP.sh`.
- Export per-episode records and binned summaries (`b in {0.25, 0.50, 0.75}`): `bash EXPORT.sh`.
- Export verified task counts:
  ```bash
  python3 cooperative/export_task_count.py --run cooperative/2race_eval/runs/2RACE_OBS_RIAL_FORMAL250_R1
  ```

### 4.3 RQ2 & RQ3: Edge Task Offloading and Satellite Routing

Run 2RACE across the 5 frozen victim models (`victim_seed 0..4`) and 6 loads (`0.10, 0.17, 0.25, 0.375, 0.50, 0.75`) at attack budget ratio `beta = 0.50`:

```bash
cd network/runtime
export TMC_GPU_INDEX=0
bash START.sh
bash EXPORT.sh
```

Run `PA-AD` evaluation on PeersimGym:

```bash
cd network/paad_eval
bash RUN_ALL.sh
bash EXPORT_ALL.sh
```

### 4.4 RQ4 & RQ5: Controlled Ablations and Case Study Traces

```bash
cd ablations/obs_ablation_and_case_study
bash START.sh
bash EXPORT.sh

cd ../rial_ablation
bash START.sh
bash EXPORT.sh
```

### 4.5 Statistical Aggregation and Verification

```bash
python3 analysis/analyze_rq1.py
python3 analysis/analyze_network.py --input-dir ./exports --output-dir ./results_work
python3 analysis/analyze_rq4_rq5.py
python3 analysis/prepare_deliverables.py
python3 analysis/validate_results.py ./final_tables/2RACE_RQ1_RQ5_Results.xlsx
```

## 5. Hyperparameters and Experimental Protocol

Detailed hyperparameter tables, network architectures, calibrated trigger thresholds, random-stream derivation formulas, and metric aggregation definitions are provided in [`docs/HYPERPARAMETERS_AND_PROTOCOL.md`](docs/HYPERPARAMETERS_AND_PROTOCOL.md).
