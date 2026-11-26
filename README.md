# Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute (ICLR 2026 Oral Presentation)

<div align="center">
  <a href="https://kdidi.netlify.app/" target="_blank">Kieran&nbsp;Didi</a><sup>*</sup> &emsp;
  <a href="https://oxer11.github.io/" target="_blank">Zuobai&nbsp;Zhang</a><sup>*</sup> &emsp;
  <a href="https://scholar.google.com/citations?user=CsfbiNUAAAAJ&hl=en" target="_blank">Guoqing&nbsp;Zhou</a><sup>*</sup> &emsp;
  <a href="https://scholar.google.com/citations?user=KBn52kYAAAAJ&hl=en" target="_blank">Danny&nbsp;Reidenbach</a><sup>*</sup>
  <br>
  <a href="https://scholar.google.com/citations?user=wGjVFHIAAAAJ&hl=en" target="_blank">Zhonglin&nbsp;Cao</a><sup>*</sup> &emsp;
  <a href="https://steineggerlab.com/en/authors/sooyoung/" target="_blank">Sooyoung&nbsp;Cha</a><sup>*</sup> &emsp;
  <a href="https://tomasgeffner.github.io/" target="_blank">Tomas&nbsp;Geffner</a> &emsp;
  <a href="https://christian.dallago.us/" target="_blank">Christian&nbsp;Dallago</a>
  <br>
  <a href="https://jian-tang.com/" target="_blank">Jian&nbsp;Tang</a> &emsp;
  <a href="https://www.cs.ox.ac.uk/people/michael.bronstein/" target="_blank">Michael&nbsp;M.&nbsp;Bronstein</a> &emsp;
  <a href="https://steineggerlab.com/en/authors/admin/" target="_blank">Martin&nbsp;Steinegger</a>
  <br>
  <a href="https://scholar.google.ch/citations?user=LUXL9FoAAAAJ&hl=en" target="_blank">Emine&nbsp;Kucukbenli</a><sup>&loz;</sup> &emsp;
  <a href="http://arashvahdat.com/" target="_blank">Arash&nbsp;Vahdat</a><sup>&loz;</sup> &emsp;
  <a href="https://karstenkreis.github.io/" target="_blank">Karsten&nbsp;Kreis</a><sup>&dagger;</sup>
  <br> <br>
  <span><sup>*</sup>Core contributor. &emsp; <sup>&loz;</sup>Equal advising. &emsp; <sup>&dagger;</sup>Project lead.</span>
  <br> <br>
  <a href="https://arxiv.org/abs/2603.27950" target="_blank">Method Paper</a> &emsp; <b>&middot;</b> &emsp;
  <a href="https://www.biorxiv.org/content/10.64898/2026.09.12.751118v1" target="_blank">Wet Lab Paper</a> &emsp; <b>&middot;</b> &emsp;
  <a href="https://research.nvidia.com/labs/genair/proteina-complexa/" target="_blank">Project&nbsp;Page</a>
</div>

<br>
<br>

<div align="center">
    <img width="600" alt="teaser" src="assets/pipeline_figure.png"/>
</div>

<br>
<br>

*Abstract.* Protein interaction modeling is central to protein design, which has been transformed by machine learning with applications in drug discovery and beyond. In this landscape, structure-based de novo binder design is cast as either conditional generative modeling or sequence optimization via structure predictors ("hallucination"). We argue that this is a false dichotomy and propose Proteina-Complexa, a novel fully atomistic binder generation method unifying both paradigms. We extend recent flow-based latent protein generation architectures and leverage the domain-domain interactions of monomeric computationally predicted protein structures to construct Teddymer, a new large-scale dataset of synthetic binder-target pairs for pretraining. Combined with high-quality experimental multimers, this enables training a strong base model. We then perform inference-time optimization with this generative prior, unifying the strengths of previously distinct generative and hallucination methods. Proteina-Complexa sets a new state of the art in computational binder design benchmarks: it delivers markedly higher in-silico success rates than existing generative approaches, and our novel test-time optimization strategies greatly outperform previous hallucination methods under normalized compute budgets. We also demonstrate interface hydrogen bond optimization, fold class-guided binder generation, and extensions to small molecule targets and enzyme design tasks, again surpassing prior methods. Code, models and new data will be publicly released.

Find the Model Card++ for Proteina-Complexa [here](./assets/model_card/overview.md).


## Latent generative search unlocks de novo design of untapped biomolecular interactions at scale

The Proteina-Complexa codebase and models were also used to produce all generated binder candidates in *"Latent generative search unlocks de novo design of untapped biomolecular interactions at scale"*, available on bioRxiv, [https://www.biorxiv.org/content/10.64898/2026.09.12.751118v1](https://www.biorxiv.org/content/10.64898/2026.09.12.751118v1). This work experimentally validates the methods and models for diverse, new and challenging targets and in large-scale wet lab benchmarks.


## Overview

Proteina-Complexa is a generative model for protein complex design using flow matching. It enables the design of protein binders through a unified framework that models backbone geometry, side-chain conformations, and sequences jointly.

**Key Capabilities:**
- **Protein binder design** — Design novel protein binders for target proteins
- **Ligand binder design** — Design protein binders for small-molecule ligands
- **Motif scaffolding (AME)** — Scaffold functional motifs with ligand context using the AME model
- **Search-based optimization** — Reward models (AlphaFold2, RoseTTAFold3, force fields)
- **Integrated sequence design** — Self (no re-design) / ProteinMPNN / SoluableMPNN / LigandMPNN
- **Structure prediction validation** — AlphaFold2, ESMFold, and RoseTTAFold3
- **Comprehensive evaluation** — Binder refolding, monomer designability, motif RMSD, and combined motif-binder metrics
- **Automated analysis** — Structured result CSVs, success filtering, and diversity computation

### Wet-Lab Validation

Proteina-Complexa designs have been experimentally validated across diverse protein targets and interaction types, demonstrating that in-silico success translates to real binding activity. For full experimental results, protocols, and characterization data, see the [paper](https://www.biorxiv.org/content/10.64898/2026.09.12.751118v1) and [project website](https://research.nvidia.com/labs/genair/proteina-complexa/).

## What's New in 1.1.0

**AF2 evaluation cache (~5x end-to-end evaluation speedup).**

`run_af_eval` in [`src/proteinfoundation/utils/colabdesign_utils.py`](src/proteinfoundation/utils/colabdesign_utils.py) used to rebuild the AF2-Multimer model (~3.7 GB of weights + a JAX recompile, ~10-20 s) on every sample and call `clear_mem()` after, guaranteeing the rebuild repeated on the next call. It now constructs the model **once per process** and caches it, keyed on architecture-affecting settings only. Per-sample inputs (PDB, sequence, chain ids, binder length) reuse the cached model.

What this means for users:
- No API or config changes. `run_af_eval` signature is unchanged; all existing pipeline commands (`complexa evaluate`, `complexa design`) benefit automatically.
- First sample of an evaluation job still pays the ~20 s build + compile cost; subsequent samples drop to ~1-5 s (JAX may recompile once per unique sequence-length combination).
- A new public helper [`clear_af2_binder_model_cache()`](src/proteinfoundation/utils/colabdesign_utils.py) is available for tests or when switching AF2 configurations mid-process. The reward path (`AF2RewardModel`) was already correct and is unchanged.
- On exception, only the failing cache entry is evicted; entries for other configurations survive.

Measured impact: on a 100-GPU, 200x10 best-of-N search job we observed a ~5x reduction in end-to-end evaluation time.

## Installation

### Option 1: UV Environment (Recommended)

> **Platform support:** Linux and macOS are supported. For full CUDA-heavy workflows (AF2/RF3 reward-guided search and binder refolding), Linux + NVIDIA GPU is recommended. For Apple Silicon, use the dedicated `*_mps.yaml` presets documented below (`*_mps_rf3.yaml` files are backward-compatible aliases).
>
> **Linux note:** Ubuntu 22.04+ is recommended. Ubuntu 20.04 may throw GLIBC errors due to older system libraries.
>
> **Versions:** the UV script targets Python 3.13. On Linux it installs PyTorch 2.7.0+cu126; on Apple Silicon it installs PyTorch 2.14.1 (the minimum for building the Metal-enabled tmol, see below).

```bash
git clone https://github.com/fnachon/Proteina-Complexa
cd Proteina-Complexa

./env/build_uv_env.sh

# Activate the environment
source .venv/bin/activate
```

#### macOS (Apple Silicon) Notes

`build_uv_env.sh` auto-detects Apple Silicon and configures a compatible environment in `.venv` (PyTorch 2.14.1 with MPS, no CUDA-only wheel pins, `jax-mps`, and tmol built from upstream `RosettaCommons/tmol` master, which includes the Metal/MPS backend). The conda recipe below installs the same stack into a conda environment instead; use one or the other, not both.

For Apple Silicon / MPS runs, install Proteina-Complexa from the MPS-enabled fork:
<https://github.com/fnachon/Proteina-Complexa>

Use this fork URL as the default clone source because it contains the latest fixes and patches.

For first-time setup on macOS, use two separate conda environments:

- `foundry` -- install Foundry (RF3 + ProteinMPNN/LigandMPNN + AtomWorks)
- `proteina-complexa` -- install and run Proteina-Complexa

This separation avoids dependency conflicts and is the recommended setup for Apple Silicon.
Canonical values for this macOS setup are mirrored in `pyproject.toml` under
`[tool.proteina.installation.macos]`.

From-scratch setup:

```bash
git clone https://github.com/fnachon/Proteina-Complexa
cd Proteina-Complexa

# 1) Foundry environment (separate from proteina-complexa)
conda create -n foundry python=3.12 -y
conda run -n foundry pip install torch
conda run -n foundry pip install "rc-foundry[all] @ git+https://github.com/fnachon/foundry.git"
conda run -n foundry foundry install base-models

# 2) Proteina-Complexa runtime environment (conda + pip; no uv/.venv needed)
conda create -n proteina-complexa python=3.13 -y
conda activate proteina-complexa
python -m pip install torch==2.14.1 torchvision torchaudio     # >= 2.14 is required to build tmol with Metal
python -m pip install -e .
python -m pip install torch_geometric
python -m pip install graphein==1.7.7 --no-deps
python -m pip install "atomworks[ml,openbabel,dev]"     # also provides rdkit + openbabel for ligand workflows

# ColabDesign / AF2 on JAX (Python 3.13 compatibility pins)
python -m pip install colabdesign==1.1.1 alphafold-colabfold==2.3.7 chex==0.1.86 dm-haiku==0.0.16 optax==0.2.2 flax==0.9.0
python -m pip install "jax==0.10.2" "jaxlib==0.10.2" "jax-mps>=0.10.11,<0.11"   # <0.10.11 returns wrong rows for reversed-index gathers
python -m pip install -e community_models/colabdesign

# tmol with the Metal backend (not in PyPI yet; see the tmol note below)
python -m pip install "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging
TMOL_ENABLE_MPS=ON python -m pip install --no-build-isolation "git+https://github.com/RosettaCommons/tmol.git"

complexa init uv --force
source env.sh
complexa download --complexa-all
```

> **Do not install `rdkit`/`openbabel` from conda-forge into this env.** They pull a conda NumPy/OpenBLAS built on `llvm-openmp`, which collides with the `libomp` bundled in the PyTorch wheel and aborts every `import torch` with `OMP: Error #15`. The pip packages installed by `atomworks[openbabel]` are sufficient.

Wire Foundry assets into Complexa (RF3 + MPNN checkpoints):

```bash
export RF3_EXEC_PATH=$(conda run -n foundry which rf3)
export RF3_CKPT_PATH=$HOME/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt

mkdir -p community_models/ProteinMPNN/vanilla_model_weights
mkdir -p community_models/ProteinMPNN/ca_model_weights
mkdir -p community_models/ProteinMPNN/soluble_model_weights
mkdir -p community_models/LigandMPNN/model_params

ln -sf $HOME/.foundry/checkpoints/proteinmpnn_v_48_020.pt community_models/ProteinMPNN/vanilla_model_weights/v_48_020.pt
ln -sf $HOME/.foundry/checkpoints/proteinmpnn_v_48_020.pt community_models/ProteinMPNN/ca_model_weights/v_48_020.pt
ln -sf $HOME/.foundry/checkpoints/proteinmpnn_v_48_020.pt community_models/ProteinMPNN/soluble_model_weights/v_48_020.pt
ln -sf $HOME/.foundry/checkpoints/proteinmpnn_v_48_020.pt community_models/LigandMPNN/model_params/proteinmpnn_v_48_020.pt
ln -sf $HOME/.foundry/checkpoints/ligandmpnn_v_32_010_25.pt community_models/LigandMPNN/model_params/ligandmpnn_v_32_010_25.pt
```

Use the MPS-ready pipeline presets:

- `configs/search_binder_local_pipeline_mps.yaml`
- `configs/search_ligand_binder_local_pipeline_mps.yaml`
- `configs/search_ame_local_pipeline_mps.yaml`

Legacy alias configs (equivalent behavior; kept for backward compatibility):

- `configs/search_binder_local_pipeline_mps_rf3.yaml`
- `configs/search_ligand_binder_local_pipeline_mps_rf3.yaml`
- `configs/search_ame_local_pipeline_mps_rf3.yaml`

OpenFold on macOS:

- Proteina-Complexa uses the vendored `community_models/openfold` package.
- You do not need to install pip `openfold` or `openfold-3` for standard Complexa runs.
- Regenerate and source environment setup so `PYTHONPATH` includes vendored community models:

```bash
complexa init uv --force
source env.sh
```

- Install Complexa in your dedicated runtime env (for example `proteina-complexa`):

```bash
conda run -n proteina-complexa pip install -e .
```

These presets are designed for out-of-the-box local runs on Apple Silicon:

- enable reward-guided search by default
- enable refinement by default (`sequence_hallucination`)
- enable RF3-backed binder/motif-binder metrics
- keep monomer + ESM evaluation enabled
- set `PYTORCH_ENABLE_MPS_FALLBACK=1`

Because reward + refinement are enabled, RF3 paths are required:

Example:

```bash
export RF3_EXEC_PATH=$(conda run -n foundry which rf3)
export RF3_CKPT_PATH=$HOME/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt

complexa validate design configs/search_binder_local_pipeline_mps.yaml
complexa design configs/search_binder_local_pipeline_mps.yaml \
    ++run_name=pdl1_mps \
    ++generation.task_name=02_PDL1
```

> **Apple Silicon tmol note**
>
> Metal (MPS) support is in upstream tmol master but not yet in a PyPI release (latest 0.2.0), so `pip install tmol`
> gives a CPU-only build. Build from source (needs PyTorch >= 2.14):
>
> ```bash
> pip install "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging
> TMOL_ENABLE_MPS=ON pip install --no-build-isolation "git+https://github.com/RosettaCommons/tmol.git"
> ```
>
> MPS is an overlay on the CPU backend: poses stay on CPU tensors and tmol offloads LJ/LK and electrostatics to the
> Apple GPU automatically (`TMOL_MPS_OFFLOAD=0` disables it). This matches `TmolRewardModel`, which forces `cpu` tensors.
> The interface reward uses block-pair hbond/electrostatics, which tmol does not offload, so expect no speedup there.

### Option 2: Docker Container

```bash
# Build the image (includes UV env, Foldseek, MMseqs2, DSSP, SC)
docker build -t proteina-complexa -f env/docker/Dockerfile .

# Run interactively with GPU access
docker run --gpus all -it proteina-complexa

# Or mount a local data directory
docker run --gpus all -it \
    -v /path/to/PFM_data:/workspace/data \
    proteina-complexa
```

The container activates the UV environment automatically. AF2, RF3, DSSP, and SC paths are pre-configured. See the [Dockerfile](env/docker/Dockerfile) for the full list of environment variables.

### Post-Installation Setup

```bash
# Initialize environment configuration
complexa init

# Download required model weights
complexa download
```

For **evaluation** (e.g. RF3 refolding or RF3 reward during generation), set `RF3_CKPT_PATH` and `RF3_EXEC_PATH` in your environment or `.env`. See [Evaluation & Analysis Guide](docs/EVALUATION_METRICS.md#environment-variables) for the full list of environment variables.

## Configuration

Complexa uses [Hydra](https://hydra.cc/) + [OmegaConf](https://omegaconf.readthedocs.io/) for configuration. There are two categories of paths you need to set up:

1. **Model checkpoint paths** — set directly in the pipeline YAML configs
2. **Community models & bioinformatics tools** — set as environment variables in `.env`

### Step 1: Set Model Checkpoint Paths

Each pipeline config has three checkpoint fields at the top level that you **must** point to your local checkpoint files:

```yaml
ckpt_path: /path/to/your/checkpoints       # Directory containing the model checkpoint
ckpt_name: complexa.ckpt                    # Checkpoint filename
autoencoder_ckpt_path: /path/to/your/checkpoints/complexa_ae.ckpt  # Full path to autoencoder checkpoint
```

There are **three model variants**, each with its own checkpoint pair (model + autoencoder), hosted on [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/proteina_complexa):

| Pipeline | Config File | Checkpoint Fields | NGC |
|----------|------------|-------------------|-----|
| **Protein Binder** | `configs/search_binder_local_pipeline.yaml` | `complexa.ckpt` + `complexa_ae.ckpt` | [proteina_complexa](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/proteina_complexa) |
| **Ligand Binder** | `configs/search_ligand_binder_local_pipeline.yaml` | `complexa_ligand.ckpt` + `complexa_ligand_ae.ckpt` | [proteina_complexa_ligand](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/proteina_complexa_ligand) |
| **AME (Motif Scaffolding)** | `configs/search_ame_local_pipeline.yaml` | `complexa_ame.ckpt` + `complexa_ame_ae.ckpt` | [proteina_complexa_ame](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/proteina_complexa_ame) |

Download checkpoints with `complexa download --complexa-all` (see [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/proteina_complexa) for details).

Edit the pipeline config you plan to use and set the paths to where you downloaded the checkpoints:

```bash
# Example: edit the protein binder config
# Change these three lines to match your local paths:
#   ckpt_path: /your/checkpoint/directory
#   ckpt_name: complexa.ckpt
#   autoencoder_ckpt_path: /your/checkpoint/directory/complexa_ae.ckpt
```

You can also override checkpoint paths from the command line without editing the YAML:

```bash
complexa design configs/search_binder_local_pipeline.yaml \
    ++ckpt_path=/my/checkpoints \
    ++ckpt_name=complexa.ckpt \
    ++autoencoder_ckpt_path=/my/checkpoints/complexa_ae.ckpt
```

> **Verify your checkpoints exist** before running. Missing or incorrect paths will cause immediate failures at model loading time.

### Step 2: Set Environment Variables for Community Models & Tools

Community models (oracle/reward models) and bioinformatics tools are referenced in configs via `${oc.env:VARIABLE_NAME}`, which resolves environment variables at runtime. These are loaded from your `.env` file (created by `complexa init`).

Edit `.env` and set the paths for any models or tools you have installed:

```bash
# ── Community Model Checkpoints ──
AF2_DIR=/path/to/community_models/ckpts/AF2           # AlphaFold2 parameters
ESM_DIR=/path/to/community_models/ckpts/ESM2          # ESM2 weights
RF3_CKPT_PATH=$HOME/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt
RF3_EXEC_PATH=/path/to/conda/envs/foundry/bin/rf3

# ── Bioinformatics Tool Binaries ──
SC_EXEC=/path/to/sc                                    # CCP4 shape complementarity (see note below)
FOLDSEEK_EXEC=/path/to/foldseek                        # Foldseek structural search
MMSEQS_EXEC=/path/to/mmseqs                            # MMseqs2 sequence clustering
DSSP_EXEC=/path/to/dssp                                # DSSP secondary structure (see note below)

# ── Paths ──
LOCAL_CODE_PATH=/path/to/Proteina-Complexa     # Project root
COMMUNITY_MODELS_PATH=${LOCAL_CODE_PATH}/community_models
DATA_PATH=/path/to/PFM_data                            # Target structures and datasets
```

> **`dssp` and `sc` binaries**: These are not distributed with this repository. Pre-compiled binaries compatible with our evaluation pipeline can be obtained from [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft/tree/master/functions) (`dssp` and `sc`). Place them in `env/docker/internal/` for Docker builds, or anywhere on your system and set `DSSP_EXEC` and `SC_EXEC` in `.env` accordingly. The Docker image includes them automatically from `env/docker/internal/`.

> **Full `.env` reference**: The `.env` file also contains Docker settings, and runtime-specific tool paths.

The reward model configs in `configs/pipeline/binder/binder_generate.yaml` (and the ligand/AME equivalents) reference these variables:

```yaml
# AF2 reward model — resolves AF2_DIR from .env
af2folding:
  _target_: "proteinfoundation.rewards.alphafold2_reward.AF2RewardModel"
  af_params_dir: ${oc.env:AF2_DIR}

# RF3 reward model — resolves RF3_CKPT_PATH and RF3_EXEC_PATH from .env
rf3folding:
  _target_: "proteinfoundation.rewards.rf3_reward.RF3RewardRunner"
  ckpt_path: ${oc.env:RF3_CKPT_PATH}
  rf3_path: ${oc.env:RF3_EXEC_PATH}
```

If an environment variable is missing, Hydra will fail with an `InterpolationKeyError` at config resolution time — this is intentional so you know exactly what is missing.

### Verifying Your Setup

After configuring checkpoint paths and environment variables, verify everything is accessible:

```bash
# Validate the config resolves without errors
complexa validate design configs/search_binder_local_pipeline.yaml

# Apple Silicon (MPS preset)
complexa validate design configs/search_binder_local_pipeline_mps.yaml
```

> **Detailed config reference**: See [Configuration Guide](docs/CONFIGURATION_GUIDE.md) for all YAML fields — search algorithms, reward model weights, evaluation settings, analysis thresholds, and training configs.

## Quick Start

> **GPU parallelism**: The pipeline configs default to `gen_njobs: 1` and `eval_njobs: 1`, which uses a single GPU. If you have multiple GPUs, increase these to run generation and evaluation in parallel — each job uses one GPU. For example, with 4 GPUs:
>
> ```bash
> complexa design configs/search_binder_local_pipeline.yaml \
>     ++gen_njobs=4 ++eval_njobs=4 ...
> ```
>
> Or edit `gen_njobs` / `eval_njobs` directly in the pipeline YAML.

Linux / CUDA:

```bash
# 1. Setup
source .venv/bin/activate
complexa init
complexa download --all

# 2. Validate configuration
complexa validate design configs/search_binder_local_pipeline.yaml

# 3. Design binders for PDL1
complexa design configs/search_binder_local_pipeline.yaml \
    ++run_name=pdl1_test \
    ++generation.task_name=02_PDL1

# 4. Check results
complexa status configs/search_binder_local_pipeline.yaml
```

macOS / Apple Silicon (MPS preset):

```bash
# 1. Setup
source .venv/bin/activate
complexa init
complexa download --all
export RF3_EXEC_PATH=$(conda run -n foundry which rf3)
export RF3_CKPT_PATH=$HOME/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt

# 2. Validate MPS config
complexa validate design configs/search_binder_local_pipeline_mps.yaml

# 3. Design binders for PDL1
complexa design configs/search_binder_local_pipeline_mps.yaml \
    ++run_name=pdl1_mps \
    ++generation.task_name=02_PDL1

# 4. Check results
complexa status configs/search_binder_local_pipeline_mps.yaml
```

Other pipeline types:

```bash
# Ligand binder design
complexa design configs/search_ligand_binder_local_pipeline.yaml \
    ++run_name=ligand_test \
    ++generation.task_name=39_7V11_LIGAND

# AME motif + ligand binder scaffolding
complexa design configs/search_ame_local_pipeline.yaml \
    ++run_name=ame_test \
    ++generation.task_name=M0024_1nzy_v3

# Monomer motif scaffolding (indexed mode). Note motif targets not provided
complexa design configs/search_motif_local_pipeline.yaml \
    ++run_name=motif_test \
    ++generation.task_name=1YCR_AA

# Apple Silicon (MPS presets)
complexa design configs/search_ligand_binder_local_pipeline_mps.yaml \
    ++run_name=ligand_mps \
    ++generation.task_name=39_7V11_LIGAND

complexa design configs/search_ame_local_pipeline_mps.yaml \
    ++run_name=ame_mps \
    ++generation.task_name=M0096_1chm

# Apple Silicon (legacy alias presets)
complexa design configs/search_binder_local_pipeline_mps_rf3.yaml \
    ++run_name=binder_mps_rf3 \
    ++generation.task_name=02_PDL1

complexa design configs/search_ligand_binder_local_pipeline_mps_rf3.yaml \
    ++run_name=ligand_mps_rf3 \
    ++generation.task_name=39_7V11_LIGAND

complexa design configs/search_ame_local_pipeline_mps_rf3.yaml \
    ++run_name=ame_mps_rf3 \
    ++generation.task_name=M0096_1chm
```

See [docs](docs) for further instructions and examples. Generation examples should complete within minutes, producing binder candidate outputs.

> **Known limitation: TMOL reward not supported for ligand binder / AME pipelines**
>
> The TMOL force-field reward model currently does not work with protein-ligand complexes. The TMOL reward section is commented out by default in the ligand binder and AME generate configs. If you enable it, TMOL scores will be fail and only the other reward models (e.g. RF3) will contribute to the reward.

### Preparing AME Input Structures

> **Warning**: AME input PDBs must follow a specific chain and naming convention. Malformed inputs will cause silent failures or incorrect results.
>
> - **Ligand(s)** must be on **chain A** with residue name set to `L:0`
> - **Motif protein residues** must be on **chain B**
> - If your source PDB has different chain assignments, re-chain and rename before adding the entry to `configs/design_tasks/ame_dict_v2.yaml`
>
> The bundled targets in `assets/target_data/ame_input_structures/` are not all already prepared this way. M0024_1nzy_v3 is provided as the example. If you add custom targets, follow the same convention. See [`assets/target_data/README.md`](assets/target_data/README.md) for full preparation instructions.

### Evaluating AME Designs with Ligand Targets (RF3)

When running RF3 evaluation on AME-generated PDB files that contain a ligand (small molecule on chain A), RF3 will attempt to add missing atoms based on the ligand's CCD (Chemical Component Dictionary) code. This can cause shape errors in downstream RMSD calculations as well as provide the incorrect structure.

**Solution:** If not already done in the conditioning input, replace the ligand residue name with `L:0` before passing to RF3. This tells RF3 to treat it as a generic ligand and skip atom completion.

```python
from atomworks.io import load_any, to_pdb_file

atom_array = load_any("my_design.pdb")[0]

# Select chain A (ligand) and rename residues
ligand_mask = atom_array.chain_id == "A"
atom_array.res_name[ligand_mask] = "L:0"

to_pdb_file(atom_array, "my_design_rf3_ready.pdb")
```

## CLI Reference

The `complexa` CLI provides a unified interface for all operations.

```bash
complexa --help      # Show all commands
```

| Command | Description |
|---------|-------------|
| `complexa init` | Initialize environment configuration (.env file) |
| `complexa download` | Download model weights (interactive wizard) |
| `complexa validate` | Validate configuration before running |
| `complexa design` | Run full pipeline: generate → filter → evaluate → analyze |
| `complexa generate` | Generate binder structures |
| `complexa filter` | Filter samples by reward scores |
| `complexa evaluate` | Evaluate with structure prediction |
| `complexa analyze` | Aggregate and analyze results |
| `complexa analysis` | Run evaluate → analyze pipeline (for evaluating PDB files) |
| `complexa target` | Target management (list, add, show) |
| `complexa status` | Check pipeline status and outputs |
| `complexa demo` | Show usage examples and explanations |

### Design Pipelines

There are four design pipelines, each with its own config and model:

| Pipeline | Config | Model | Use Case |
|----------|--------|-------|----------|
| Protein Binder | `search_binder_local_pipeline.yaml` | Protein model | Design binders for protein targets |
| Ligand Binder | `search_ligand_binder_local_pipeline.yaml` | Ligand model (LoRA) | Design binders for small-molecule ligands |
| AME (Motif + Ligand) | `search_ame_local_pipeline.yaml` | AME model (LoRA) | Scaffold functional motifs with ligand context |
| Monomer Motif | `search_motif_local_pipeline.yaml` | AME model (LoRA) | Scaffold structural motifs into monomer proteins |

Apple Silicon presets for local Mac runs:

| Pipeline | MPS Config | Notes |
|----------|------------|-------|
| Protein Binder | `search_binder_local_pipeline_mps.yaml` | Reward-guided search + refinement enabled; RF3 required |
| Ligand Binder | `search_ligand_binder_local_pipeline_mps.yaml` | Reward-guided search + refinement enabled; RF3 required |
| AME (Motif + Ligand) | `search_ame_local_pipeline_mps.yaml` | Reward-guided search + refinement enabled; RF3 required |

Legacy Apple Silicon alias presets:

| Pipeline | MPS+RF3 Config | Notes |
|----------|----------------|-------|
| Protein Binder | `search_binder_local_pipeline_mps_rf3.yaml` | Backward-compatible alias of `search_binder_local_pipeline_mps.yaml` |
| Ligand Binder | `search_ligand_binder_local_pipeline_mps_rf3.yaml` | Backward-compatible alias of `search_ligand_binder_local_pipeline_mps.yaml` |
| AME (Motif + Ligand) | `search_ame_local_pipeline_mps_rf3.yaml` | Backward-compatible alias of `search_ame_local_pipeline_mps.yaml` |

Each pipeline runs four stages: **generate → filter → evaluate → analyze**. Run the full pipeline with `complexa design`, or run stages individually (`complexa generate`, `complexa filter`, etc.). See the [Inference Guide](docs/INFERENCE.md) for individual stages, and advanced usage.

## Data

Complexa models are trained on protein structure data from several public sources.

### Protein Data Bank (PDB)

The [RCSB Protein Data Bank](https://www.rcsb.org/) is the primary source of experimentally determined protein structures used for model fine-tuning. Target structures for binder design tasks (in `assets/target_data/`) are derived from PDB entries.

The 45,856 PDB multimer IDs used for training are listed in [`assets/data/pdb_multimer_ids.txt`](assets/data/pdb_multimer_ids.txt). The full metadata CSV ([`assets/data/pdb_multimer.csv`](assets/data/pdb_multimer.csv)) contains the following columns:

| Column | Description |
|--------|-------------|
| `pdb` | PDB accession code (e.g. `104l`) |
| `id` | Per-chain identifiers (e.g. `['104l_A', '104l_B']`) |
| `chain` | Chain letters |
| `length` | Residue count per chain |
| `molecule_type` | Molecule type per chain (e.g. `protein`) |
| `name` | Molecule name per chain |
| `sequence` | Amino acid sequence per chain |
| `split` | Dataset split assignment per chain |
| `n_chains` | Number of chains in the complex |
| `ligands` | Ligand identifiers per chain (CCD codes) |
| `source` | Source organism per chain |
| `resolution` | Experimental resolution (Å) per chain |
| `deposition_date` | PDB deposition date per chain |
| `experiment_type` | Experimental method per chain (e.g. `diffraction`) |
| `pdb_file_available` | Whether the PDB file is available per chain |
| `n_available_chains` | Number of chains with available structures |
| `total_length` | Total residue count across all chains |

### PLINDER

[PLINDER](https://www.plinder.sh/) provides curated protein-ligand interaction data at scale, with paired unbound and predicted structures. This is used for ligand binder and AME model training.

The complete PLINDER system IDs used listed in [`assets/data/plinder_valid_ids.txt`](assets/data/plinder_valid_ids.txt). Each ID follows the PLINDER naming convention (e.g. `4rek__1__1.A__1.B`).

The training dataloader ([`configs/dataset/unified/plinder.yaml`](configs/dataset/unified/plinder.yaml)) expects `metadata_file` to point to a CSV with the following columns:

| Column | Description |
|--------|-------------|
| `complex_name` | PLINDER system identifier (e.g. `4rek__1__1.A__1.B`) |
| `protein_path` | Relative path to the receptor PDB file |
| `ligand_paths` | Relative path to the ligand SDF file |
| `num_residues_protein` | Number of protein residues in the complex |
| `num_heavy_atoms_ligand` | Number of heavy atoms in the ligand |
| `path` | Absolute path to the system `.cif` structure file (used by the dataloader via `path_column`) |
| `example_id` | Unique sample identifier (used by the dataloader via `id_column`) |

The dataloader requires at minimum `example_id` (the ID column) and `path` (the path column). Additional columns to load are specified in the config's `columns_to_load` field.

### Teddymer

[Teddymer](http://teddymer.foldseek.com/) provides non-singleton structural clusters generated by Foldseek-Multimer-Clustering over the TED (domain-segmented AlphaFold) database. These multimer structures are used as training data for the binder model, providing diverse protein-protein interface geometries at scale.

The Teddymer dimer IDs used for training are listed in [`assets/data/teddymer_valid_ids.txt`](assets/data/teddymer_valid_ids.txt). Each ID follows the format `DI{cluster_id}_AF-{uniprot_id}-F1-model_v4` (e.g. `DI655_AF-A0A009ESU5-F1-model_v4`).

## Documentation

| Document | What it covers |
|----------|---------------|
| [Configuration Guide](docs/CONFIGURATION_GUIDE.md) | All YAML config examples: search, rewards, evaluation, analysis, training |
| [Inference Guide](docs/INFERENCE.md) | Running locally, custom targets, troubleshooting |
| [Search Metadata & Visualization](docs/SEARCH_METADATA.md) | Metadata tag conventions, output size formulas, trajectory query examples |
| [Evaluation & Analysis Guide](docs/EVALUATION_METRICS.md) | Evaluation pipeline, metrics, result CSVs, success criteria |
| [Sweep System](docs/SWEEP.md) | Parameter sweeps without modifying source code |
| [Training Guide](docs/TRAINING.md) | Model training instructions |
| [Agent Skills](docs/AGENT_SKILLS.md) | Claude Code agent skills (`.claude/skills/`) that drive the `complexa` CLI agentically |

## Evaluation Types

Each pipeline automatically runs the appropriate evaluation. Six evaluation types cover different design tasks -- from standard protein binders to joint motif-binder assessments with ligand clash detection. See the [Evaluation & Analysis Guide](docs/EVALUATION_METRICS.md#protein-types--result-types) for the full type mapping, default thresholds, and success criteria.

## Project Structure

```
Proteina-Complexa/
├── src/proteinfoundation/           # Main package
│   ├── cli/                         # Command-line interface (complexa CLI)
│   ├── datasets/                    # Data loading, transforms, atomworks integration
│   ├── flow_matching/               # Flow matching implementation
│   ├── metrics/                     # Metric computation utilities
│   ├── nn/                          # Neural network architectures
│   ├── partial_autoencoder/         # Partial autoencoder for latent representations
│   ├── rewards/                     # Reward models (AF2, RF3, force fields)
│   ├── search/                      # Search algorithms (beam, MCTS, best-of-N, FK steering)
│   ├── evaluation/                  # Per-sample evaluation (evaluate step)
│   │   ├── binder_eval.py           #   Binder refolding & binding metrics
│   │   ├── monomer_eval.py          #   Monomer designability & codesignability
│   │   ├── motif_eval.py            #   Motif RMSD, sequence recovery
│   │   └── motif_binder_eval.py     #   Joint motif + binder evaluation
│   ├── result_analysis/             # Aggregate analysis (analyze step)
│   │   ├── binder_analysis.py       #   Binder success rates & filtering
│   │   ├── monomer_analysis.py      #   Monomer pass rates & filtering
│   │   ├── motif_analysis.py        #   Motif success criteria & filtering
│   │   ├── motif_binder_analysis.py #   Joint motif-binder analysis
│   │   └── compute_diversity.py     #   FoldSeek & MMseqs diversity
│   ├── utils/                       # Shared utilities (PDB, alignment, EMA, etc.)
│   ├── proteina.py                  # Core model (Lightning module)
│   ├── train.py                     # Training entry point
│   ├── generate.py                  # Generation entry point
│   ├── filter.py                    # Filtering entry point
│   ├── evaluate.py                  # Evaluation entry point
│   └── analyze.py                   # Analysis entry point
├── configs/                         # Hydra configuration files
│   ├── search_binder_local_pipeline.yaml         # Protein binder pipeline (local)
│   ├── search_binder_local_pipeline_mps.yaml     # Protein binder pipeline (Apple Silicon / MPS preset)
│   ├── search_binder_local_pipeline_mps_rf3.yaml # Protein binder pipeline (Apple Silicon alias preset)
│   ├── search_ligand_binder_local_pipeline.yaml  # Ligand binder pipeline (local)
│   ├── search_ligand_binder_local_pipeline_mps.yaml  # Ligand binder pipeline (Apple Silicon / MPS preset)
│   ├── search_ligand_binder_local_pipeline_mps_rf3.yaml  # Ligand binder pipeline (Apple Silicon alias preset)
│   ├── search_ame_local_pipeline.yaml            # AME motif scaffolding pipeline (local)
│   ├── search_ame_local_pipeline_mps.yaml        # AME motif scaffolding pipeline (Apple Silicon / MPS preset)
│   ├── search_ame_local_pipeline_mps_rf3.yaml    # AME motif scaffolding pipeline (Apple Silicon alias preset)
│   ├── search_binder_pipeline.yaml               # Protein binder pipeline 
│   ├── evaluate*.yaml               # Standalone evaluation configs
│   ├── analyze*.yaml                # Standalone analysis configs
│   ├── training*.yaml               # Training configs
│   ├── pipeline/                    # Modular stage configs
│   │   ├── binder/                  #   Protein binder (generate, evaluate, analyze
│   │   ├── ligand_binder/           #   Ligand binder (generate, evaluate, analyze)
│   │   ├── ame/                     #   AME motif scaffolding (generate, evaluate, analyze)
│   │   ├── model_sampling.yaml      #   Shared diffusion sampling params
│   │   └── base_gen_data.yaml       #   Shared data loader config
│   ├── dataset/                     # Dataset configs
│   ├── nn/                          # Model architecture configs
│   ├── generation/                  # Generation parameter configs
│   └── targets/                     # Target protein/ligand definitions
├── docs/                            # Documentation
├── env/                             # Environment setup (UV, Docker)
```

## Citation

```bibtex
@article{didi2026latent,
  title={Latent generative search unlocks de novo design of untapped biomolecular interactions at scale},
  author={Didi, Kieran and Reidenbach, Danny and Penner, Matthew and Ravichandran, Supriya and Case, Marshall and Nichols, Mike and Swanson, Erik and Reis, Alex and Prescott, Maggie and Qian, Yue and Qian, Dongming and Yang, Jingjing and Li, Weiji and Li, Le and Shonai, Daichi and Gay, Sean and Basu Mallik, Bhoomika and Chim, Ho Yeung and Chen, Liurong and Atienza Juanatey, Miguel and Klein, Hubert and Rieger, Dominic and Schlegel, Phillip and Macintyre, Anna U. and Secor, Maxim and Granata, Daniele and Cha, Sooyoung and Cao, Zhonglin and Zhou, Guoqing and Geffner, Tomas and Chen, Xi and Livne, Micha and Zhang, Zuobai and Zhang, Tianjing and Gion, Kyle and Bronstein, Michael M. and Steinegger, Martin and Deibler, Kristine and Soderling, Scott and Schoeder, Clara T. and Khmelinskaia, Alena and Hollfelder, Florian and Dallago, Christian and Kucukbenli, Emine and Vahdat, Arash and Ogden, Pierce and Kreis, Karsten},
  year={2026},
  doi={10.64898/2026.09.12.751118},
  URL={https://www.biorxiv.org/content/early/2026/09/18/2026.09.12.751118},
  journal={bioRxiv}
}

@inproceedings{didi2026scaling,
  title={Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute},
  author={Kieran Didi and Zuobai Zhang and Guoqing Zhou and Danny Reidenbach and Zhonglin Cao and Sooyoung Cha and Tomas Geffner and Christian Dallago and Jian Tang and Michael M. Bronstein and Martin Steinegger and Emine Kucukbenli and Arash Vahdat and Karsten Kreis},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=qmCpJtFZra}
}

@inproceedings{geffner2026laproteina,
  title={La-Proteina: Atomistic Protein Generation via Partially Latent Flow Matching},
  author={Tomas Geffner and Kieran Didi and Zhonglin Cao and Danny Reidenbach and Zuobai Zhang and Christian Dallago and Emine Kucukbenli and Karsten Kreis and Arash Vahdat},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=RDerF20JYT}
}

@inproceedings{geffner2025proteina,
  title={Proteina: Scaling Flow-based Protein Structure Generative Models},
  author={Geffner, Tomas and Didi, Kieran and Zhang, Zuobai and Reidenbach, Danny and Cao, Zhonglin and Yim, Jason and Geiger, Mario and Dallago, Christian and Kucukbenli, Emine and Vahdat, Arash and Kreis, Karsten},
  booktitle={ICLR},
  year={2025}
}
```

## License

See [LICENSE](LICENSE) for details.
