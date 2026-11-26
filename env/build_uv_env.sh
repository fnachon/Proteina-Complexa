#!/bin/bash
set -e

# ==============================================================================
# Protein Foundation Models - Public UV Environment Installation Script
# ==============================================================================
# Public release variant: installs all Python dependencies (--full) by default.
# Does NOT install Foldseek, MMseqs2, Foldcomp, or any NVIDIA-internal binaries.
#
# Usage: ./build_public_uv_env.sh [OPTIONS] [INSTALL_ROOT]
#
# Options:
#   --clean         Remove existing .venv and UV cache before building (fresh start)
#   --minimal       Skip optional dependencies (JAX, ColabFold, tmol)
#   --python VER    Python version: 3.11, 3.12, or 3.13 (default: 3.13)
#   --name NAME     Custom prompt name shown when venv is activated (default: complexa)
#   --root PATH     Specify installation root directory (where .venv will be created)
#   -h, --help      Show this help message
#
# Examples:
#   ./build_public_uv_env.sh                      # Full install (Python 3.13)
#   ./build_public_uv_env.sh --minimal            # Base dependencies only
#   ./build_public_uv_env.sh --python 3.12        # Legacy Python 3.12 path
#   ./build_public_uv_env.sh --python 3.11        # Full install with Python 3.11
#   ./build_public_uv_env.sh --name myenv         # Custom prompt: (myenv)
#   ./build_public_uv_env.sh --root /path/to/dir  # Create .venv in custom directory
# ==============================================================================

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INSTALL_ROOT=""
FULL_INSTALL=true
CLEAN=false
PYTHON_VERSION="3.13"
VENV_NAME="complexa"

while [[ $# -gt 0 ]]; do
    case $1 in
        --clean)
            CLEAN=true
            shift
            ;;
        --minimal)
            FULL_INSTALL=false
            shift
            ;;
        --python)
            PYTHON_VERSION="$2"
            if [[ "$PYTHON_VERSION" != "3.11" && "$PYTHON_VERSION" != "3.12" && "$PYTHON_VERSION" != "3.13" ]]; then
                echo "Error: Python version must be 3.11, 3.12, or 3.13"
                exit 1
            fi
            shift 2
            ;;
        --name)
            VENV_NAME="$2"
            shift 2
            ;;
        --root)
            INSTALL_ROOT="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./build_public_uv_env.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --clean         Remove existing .venv and UV cache before building"
            echo "  --minimal       Skip optional dependencies (JAX, ColabFold, tmol)"
            echo "  --python VER    Python version: 3.11, 3.12, or 3.13 (default: 3.13)"
            echo "  --name NAME     Custom prompt name (default: complexa)"
            echo "  --root PATH     Specify where to create .venv (default: project dir)"
            echo "  -h, --help      Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./build_public_uv_env.sh                # Full install (Python 3.13)"
            echo "  ./build_public_uv_env.sh --minimal      # Base dependencies only"
            echo "  ./build_public_uv_env.sh --python 3.12  # Legacy Python 3.12 path"
            echo "  ./build_public_uv_env.sh --python 3.11  # Full install with Python 3.11"
            exit 0
            ;;
        -*)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
        *)
            if [[ -z "$INSTALL_ROOT" ]]; then
                INSTALL_ROOT="$1"
            else
                echo "Error: Multiple paths specified"
                exit 1
            fi
            shift
            ;;
    esac
done

if [[ -n "$INSTALL_ROOT" ]]; then
    VENV_DIR="$INSTALL_ROOT"
    mkdir -p "$VENV_DIR"
else
    VENV_DIR="$PROJECT_DIR"
fi

cd "$VENV_DIR"

export UV_CACHE_DIR="$VENV_DIR/.uv-cache"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"

if [[ "$CLEAN" == "true" ]]; then
    echo "Cleaning existing environment and cache..."
    rm -rf "$VENV_DIR/.venv"
    rm -rf "$UV_CACHE_DIR"
    uv cache clean 2>/dev/null || true
    echo "Clean complete."
fi

echo "=============================================="
echo "  Proteina-Complexa - Public Environment Builder"
echo "=============================================="
echo "Project directory: $PROJECT_DIR"
echo "Install directory: $VENV_DIR"
echo "Python version: $PYTHON_VERSION"
echo "Prompt name: $VENV_NAME"
echo "Full install: $FULL_INSTALL"
if [[ "$PYTHON_VERSION" == "3.12" ]]; then
    echo "Note: Python 3.12 is a legacy path. Python 3.13 is the default runtime target."
fi
echo ""

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
IS_APPLE_SILICON=false
if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
    IS_APPLE_SILICON=true
fi
echo "Platform: $OS_NAME/$ARCH_NAME (apple_silicon=$IS_APPLE_SILICON)"
echo ""

# ------------------------------------------------------------------------------
# 1. Check/Install UV
# ------------------------------------------------------------------------------
if ! command -v uv &> /dev/null; then
    echo "[1/8] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "[1/8] uv already installed: $(uv --version)"
fi

# ------------------------------------------------------------------------------
# 2. Create virtual environment
# ------------------------------------------------------------------------------
echo "[2/8] Creating virtual environment with Python $PYTHON_VERSION..."
uv venv --python "$PYTHON_VERSION" --prompt "$VENV_NAME" "$VENV_DIR/.venv"

source "$VENV_DIR/.venv/bin/activate"
echo "      Python: $(which python)"

# ------------------------------------------------------------------------------
# 3. Install PyTorch
# ------------------------------------------------------------------------------
if [[ "$IS_APPLE_SILICON" == "true" ]]; then
    echo "[3/8] Installing PyTorch 2.14.1 for Apple Silicon (MPS)..."
    uv pip install torch==2.14.1 torchvision torchaudio
else
    echo "[3/8] Installing PyTorch 2.7.0 with CUDA 12.6..."
    uv pip install torch==2.7.0+cu126 torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu126
fi

# ------------------------------------------------------------------------------
# 4. Install base dependencies from pyproject.toml
# ------------------------------------------------------------------------------
echo "[4/8] Installing base dependencies from pyproject.toml..."
uv pip install --index-strategy unsafe-best-match -e "$PROJECT_DIR"

# ------------------------------------------------------------------------------
# 5. Install PyTorch Geometric packages
# ------------------------------------------------------------------------------
echo "[5/8] Installing PyTorch Geometric packages..."
if [[ "$IS_APPLE_SILICON" == "true" ]]; then
    uv pip install torch_geometric || echo "Warning: torch_geometric install failed"
    echo "      -> Skipping torch_scatter/torch_sparse/torch_cluster CUDA wheels on Apple Silicon"
else
    uv pip install torch_geometric torch_scatter torch_sparse torch_cluster \
        -f https://data.pyg.org/whl/torch-2.7.0+cu126.html
fi

# ------------------------------------------------------------------------------
# 6. Install Graphein, Atomworks, and RDKit
# ------------------------------------------------------------------------------
echo "[6/8] Installing Graphein, Atomworks, and RDKit..."
echo "      -> Graphein..."
uv pip install graphein==1.7.7 --no-deps

echo "      -> Atomworks..."
uv pip install "atomworks[ml,openbabel,dev]" || echo "Warning: atomworks install failed"

echo "      -> RDKit (required for ligand workflows)..."
if ! python -c "import rdkit" >/dev/null 2>&1; then
    uv pip install rdkit || echo "Warning: rdkit install failed (try: conda install -c conda-forge rdkit in your runtime env)"
else
    echo "         RDKit already available"
fi

# ------------------------------------------------------------------------------
# 7. Install optional/full dependencies
# ------------------------------------------------------------------------------
if [ "$FULL_INSTALL" = true ]; then
    echo "[7/8] Installing full dependencies (ColabFold, JAX, tmol)..."

    if [[ "$IS_APPLE_SILICON" == "true" && "$PYTHON_VERSION" == "3.13" ]]; then
        echo "      -> ColabDesign & AlphaFold-ColabFold (Python 3.13 compatibility pins)..."
        uv pip install \
            colabdesign==1.1.1 \
            alphafold-colabfold==2.3.7 \
            chex==0.1.86 \
            dm-haiku==0.0.16 \
            optax==0.2.2 \
            flax==0.9.0
        echo "      -> JAX + jax-mps (experimental Apple Silicon backend)..."
        # jax-mps < 0.10.11 returns wrong rows for gathers with reversed indices (e.g. AF2's MSA shuffle), and
        # 0.10.11 needs jax 0.10. dm-haiku 0.0.16 works with jax 0.10.2 once ColabDesign avoids the removed
        # jnp.clip(a_min=, a_max=) keywords (patched in community_models/colabdesign).
        if ! uv pip install "jax==0.10.2" "jaxlib==0.10.2" "jax-mps>=0.10.11,<0.11"; then
            echo "Warning: jax-mps install failed; falling back to jax-metal compatibility pins."
            uv pip install jax==0.4.38 jaxlib==0.4.38 jax-metal==0.1.0
        fi
    else
        echo "      -> ColabDesign & AlphaFold-ColabFold..."
        uv pip install colabdesign==1.1.1 alphafold-colabfold==2.3.7
    fi

    echo "      -> Installing local colabdesign (community_models/colabdesign)..."
    uv pip install -e "$PROJECT_DIR/community_models/colabdesign"

    if [[ "$IS_APPLE_SILICON" == "true" ]]; then
        if [[ "$PYTHON_VERSION" == "3.13" ]]; then
            echo "      -> Apple JAX backend already installed above (jax-mps preferred; jax-metal fallback)."
        else
            echo "      -> JAX + jax-metal (experimental Apple Silicon backend)..."
            # Keep these pins in sync with docs/INFERENCE.md and pyproject metadata.
            # jax-metal 0.1.0 is compatible with jax/jaxlib 0.4.26 on the stable 3.12 path.
            uv pip install jax==0.4.26 jaxlib==0.4.26 jax-metal==0.1.0
        fi
    else
        if [[ "$PYTHON_VERSION" == "3.13" ]]; then
            echo "      -> Python 3.13 non-Apple path: installing CPU JAX pins (CUDA wheels may be unavailable)."
            uv pip install jax==0.4.38 jaxlib==0.4.38
        else
            echo "      -> JAX with CUDA..."
            uv pip install jaxlib==0.4.29+cuda12.cudnn91 \
                -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
            uv pip install "jax[cuda12]==0.4.29" \
                -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
        fi
    fi
    if [[ "$PYTHON_VERSION" != "3.13" ]]; then
        uv pip install flax==0.9.0 --no-deps
    fi

    echo "      -> Tmol..."
    if [[ "$IS_APPLE_SILICON" == "true" ]]; then
        echo "      -> Apple Silicon: building upstream tmol (RosettaCommons/tmol master, Metal/MPS backend)..."
        # MPS support is on master but not yet in a PyPI release (<= 0.2.0), so build from source.
        # Source builds need PyTorch >= 2.14 and build deps installed up front (--no-build-isolation).
        uv pip install "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging
        TMOL_ENABLE_MPS=ON uv pip install --no-build-isolation \
            "git+https://github.com/RosettaCommons/tmol.git" || echo "Warning: tmol install failed"
    else
        uv pip install "git+https://github.com/uw-ipd/tmol.git@d8a6f7f9649d36e74440bca25246ee7c467ce490" || echo "Warning: tmol install failed"
    fi
else
    echo "[7/8] Skipping optional dependencies (omit --minimal to install)"
fi

# ------------------------------------------------------------------------------
# 8. Install Foundry (Python version dependent)
# ------------------------------------------------------------------------------
if [[ "$PYTHON_VERSION" == "3.12" ]]; then
    echo "[8/8] Installing Foundry (rc-foundry)..."
    uv pip install "rc-foundry[all]"
else
    echo "[8/8] Skipping Foundry install in this env."
    echo "      -> For RF3/Foundry, keep a separate Python 3.12 env and export RF3 paths."
fi

uv pip install biotite==1.6.0
echo "Updated biotite to 1.6.0 for ligand compatibility"

# ------------------------------------------------------------------------------
# Done!
# ------------------------------------------------------------------------------
echo ""
echo "=============================================="
echo "  Installation Complete!"
echo "=============================================="
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/.venv/bin/activate"
echo ""
echo "To verify installation:"
echo "  python -c \"import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, MPS: {getattr(torch.backends, \\\"mps\\\", None) and torch.backends.mps.is_available()}')\""
echo ""
echo "Note: Foldseek and MMseqs2 are not included in the public build."
echo "Install them separately if needed:"
echo "  wget https://mmseqs.com/foldseek/foldseek-linux-gpu.tar.gz"
echo "  wget https://mmseqs.com/latest/mmseqs-linux-gpu.tar.gz"
