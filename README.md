# CT-ESF

**Continuous-Time Event-State Modeling for Online Irregular Multivariate Time-Series Forecasting**

CT-ESF forecasts multivariate time series from irregular, partially observed events. At each observation, a continuous-time observer updates a latent state and its covariance. A Mamba2 memory encodes the event history. For each future query, the model propagates the observer state to the requested time and combines it with the history and an age-aware baseline. The online evaluator releases labels to the learner when they become available.

The model class is `EventFlowModel`. Experiment scripts use `EventFlow` as the method name. 

## Installation

Use Linux or WSL2 with an NVIDIA GPU and a CUDA-capable driver. The short ETT run below was checked with Python 3.9.25, PyTorch 2.5.1 (CUDA 12.1), `mamba-ssm` 2.2.4 and `causal-conv1d` 1.4.0. Run the project commands from the repository root.

```bash
conda create -n ct-esf python=3.9.25 pip -y
conda activate ct-esf
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 pandas==2.3.3 einops==0.8.2 tqdm==4.67.3 matplotlib==3.9.4
python -m pip install packaging ninja wheel setuptools transformers==4.57.6
python -m pip install --no-build-isolation causal-conv1d==1.4.0
python -m pip install --no-build-isolation mamba-ssm==2.2.4
```

If pip needs to compile a CUDA extension, install a compatible CUDA toolkit with `nvcc` and a C++ compiler. [PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/#v251) · [Mamba installation](https://github.com/state-spaces/mamba/tree/v2.2.4)

## Data

Download the datasets you plan to use. 

| Dataset | Expected location under the repository root | Source and citation |
| --- | --- | --- |
| ETT | `data/raw/ETDataset/ETT-small/ETTh1.csv` and `ETTh2.csv` in the same directory. The evaluator also accepts `ETTm1.csv` and `ETTm2.csv`. | Zhou et al., *Informer* (2021). [ETDataset](https://github.com/zhouhaoyi/ETDataset) · [CC BY-ND 4.0](https://github.com/zhouhaoyi/ETDataset/blob/main/LICENSE) |
| PhysioNet Challenge 2012, v1.0.0 | Place `set-a.tar.gz`, `set-b.tar.gz` and `set-c.tar.gz` in `data/raw/physionet/files/challenge-2012/1.0.0/`. The loader reads the archives directly. | Silva et al., *Predicting In-Hospital Mortality of Patients in ICU* (2012). [PhysioNet data and citation](https://physionet.org/content/challenge-2012/1.0.0/) · [ODC-By 1.0](https://physionet.org/content/challenge-2012/view-license/1.0.0/) |
| HumanActivity | Extract `ConfLongDemo_JSI.txt` to `data/raw/activity/ConfLongDemo_JSI.txt`. | Vidulin et al., *Localization Data for Person Activity* (2010). [UCI dataset, citation and CC BY 4.0 license](https://archive.ics.uci.edu/dataset/196/localization) |

## run on ETTh1

```bash
python experiments/eval_ett_online_continual_eventflow.py \
  --dataset ETTh1 --csv-path data/raw/ETDataset/ETT-small/ETTh1.csv \
  --online-modes static --keep-probs 0.8 --memory-backend mamba2 \
  --num-seeds 1 --epochs 1 --train-steps 1 --batch-size 4 \
  --max-rows 512 --history-span-hours 12 --pred-len 3 --max-test-timepoints 16 \
  --device cuda --no-progress --save-results outputs/tables/ett_smoke.csv
```

## Reproduce the forecasting experiments

| Experiment | Command | Protocol |
| --- | --- | --- |
| ETTh1 and ETTh2 online | `bash script/run_ett_online_eventflow_paperdata.sh` | Chronological 20/5/75 split, 96-hour history, 24-step forecasts, five test retention probabilities and five seeds. |
| PhysioNet online | `bash script/run_physionet_online_eventflow_paperdata.sh` | 36 dynamic variables. State accumulates within each ICU stay. Every 10 observed events, the model forecasts up to the next three observed events. |
| HumanActivity online | `bash script/run_human_activity_online_eventflow_paperdata.sh` | 3,000 ms source training histories, 300 ms forecast windows and a 4,000 ms anchor stride. Online state accumulates within each record. |

The scripts set their own result filenames under `outputs/tables/`. Checkpoint locations are specified by `--checkpoint-dir` where applicable. 

The component ablations are in [Ablation/](Ablation/). 

## Optional comparison models

The CT-ESF runs above use the code in `src/`. For comparisons, download the reference implementations needed by the selected method into the following locations. Use the linked revision for each checkout. The `experiments/` scripts handle data preparation, training and scoring.

| Methods | Local checkout | Upstream revision |
| --- | --- | --- |
| GRU_D, CRU, GraFITi, tPatchGNN, APN | `refercode/APN/` with its `models/` and `layers/` directories | [APN · f0d6eeb](https://github.com/decisionintelligence/APN/tree/f0d6eeb7a2ee2d7c76475bf725b7ea25f98af3f4) |
| UnderCali-GRU_D, UnderCali-GraFITi, UnderCali-tPatchGNN | The APN checkout above and `refercode/Under-Cali/` with `exp/under_cali.py` | [Under-Cali · 87d2e33](https://github.com/HaonanWen/Under-Cali/tree/87d2e330dfbbcc0ec9c93e81d28e168aa0e157f6) |
| ODEStream-online (ETT) | `refercode/ODEStream/` with `NeuralODE.py`, `ODEVAE.py` and `TIL.py` | [ODEStream · 10f8570](https://github.com/FtoonAbushaqra/ODEStream/tree/10f857075fbe740a0f56392bf8449a6b26006676) |

Use the upstream dependency instructions for the selected baseline. The comparison entry points are [ETT](experiments/eval_ett_online_baselines.py), [PhysioNet](experiments/eval_physionet_p12_online_baselines.py) and [HumanActivity](experiments/eval_human_activity_online_baselines.py).
