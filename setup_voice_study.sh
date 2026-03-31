#!/bin/bash
# =============================================================================
# 声纹学习环境一键配置脚本
# 兼容: Linux / macOS (Windows需WSL)
# 功能: 批量克隆声纹仓库 + UV+阿里镜像安装依赖
# =============================================================================

set -e  # 遇到错误立即退出（可控制的）

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

# 配置变量
CONDA_ENV="xiaozhi"
PYTHON_VERSION="3.9"
PROJECT_DIR="./voice_study"
ALI_PYPI="https://mirrors.aliyun.com/pypi/simple/"

# 仓库列表（按优先级排序）
declare -A REPOS
REPOS[vosk-api]="https://github.com/alphacep/vosk-api.git"
REPOS[ECAPA-TDNN]="https://github.com/TaoRuijie/ECAPA-TDNN.git"
REPOS[voice-pro]="https://github.com/abus-aikorea/voice-pro.git"
REPOS[TTS-WebUI]="https://github.com/rsxdalv/TTS-WebUI.git"

# =============================================================================
# 步骤1: 环境前置检查与创建
# =============================================================================

log_step "步骤1: 环境前置检查与创建"

# 1.1 检查conda
log_info "检查conda是否安装..."
if ! command -v conda &> /dev/null; then
    log_error "conda未安装，请先安装Anaconda或Miniconda"
    echo "  Linux: wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  macOS: wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh"
    exit 1
fi
CONDA_VERSION=$(conda --version)
log_success "conda已安装: $CONDA_VERSION"

# 禁用conda自动激活
log_info "禁用conda自动激活..."
conda config --set auto_activate_base false

# 1.2 检查git
log_info "检查git是否安装..."
if ! command -v git &> /dev/null; then
    log_error "git未安装，请先安装git"
    echo "  Ubuntu/Debian: sudo apt-get install git"
    echo "  macOS: brew install git"
    exit 1
fi
GIT_VERSION=$(git --version)
log_success "git已安装: $GIT_VERSION"

# 1.3 检查/安装UV
log_info "检查UV是否安装..."
if ! command -v uv &> /dev/null; then
    log_warn "UV未安装，正在通过官方脚本安装..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    
    # 添加uv到当前shell环境
    if [ -f "$HOME/.cargo/env" ]; then
        source "$HOME/.cargo/env"
    fi
    
    # 检查uv是否正确安装
    if ! command -v uv &> /dev/null; then
        # 尝试从常见路径加载
        export PATH="$HOME/.cargo/bin:$PATH"
        if ! command -v uv &> /dev/null; then
            log_error "UV安装失败，请手动安装"
            exit 1
        fi
    fi
fi
UV_VERSION=$(uv --version)
log_success "UV已安装: $UV_VERSION"

# 1.4 配置UV使用阿里镜像（永久生效）
log_info "配置UV使用阿里PyPI镜像..."
UV_CONFIG_DIR="${HOME}/.config/uv"
mkdir -p "$UV_CONFIG_DIR"
cat > "$UV_CONFIG_DIR/uv.toml" << EOF
[pip]
index-url = "${ALI_PYPI}"
trusted-host = ["mirrors.aliyun.com"]
EOF
log_success "UV已配置阿里镜像: ${ALI_PYPI}"

# 1.5 检查/创建conda环境
log_info "检查conda环境'${CONDA_ENV}'..."
if conda env list | grep -q "^${CONDA_ENV} "; then
    log_warn "conda环境 '${CONDA_ENV}' 已存在"
else
    log_info "创建conda环境 '${CONDA_ENV}' (Python ${PYTHON_VERSION})..."
    conda create -n ${CONDA_ENV} python=${PYTHON_VERSION} -y
    log_success "conda环境创建成功"
fi

# 1.6 创建项目目录
log_info "创建项目目录: ${PROJECT_DIR}"
mkdir -p ${PROJECT_DIR}
cd ${PROJECT_DIR}
PROJECT_ABS_PATH=$(pwd)
log_success "项目目录: ${PROJECT_ABS_PATH}"

# =============================================================================
# 步骤2: 批量克隆仓库
# =============================================================================

log_step "步骤2: 批量克隆仓库"

# 记录克隆结果
declare -A CLONE_STATUS

for repo_name in vosk-api ECAPA-TDNN voice-pro TTS-WebUI; do
    repo_url=${REPOS[$repo_name]}
    
    log_info "【开始克隆 ${repo_name}】"
    
    if [ -d "${repo_name}" ]; then
        log_warn "目录 ${repo_name} 已存在，跳过克隆"
        CLONE_STATUS[$repo_name]="SKIPPED"
    else
        if git clone ${repo_url} ${repo_name} --depth 1; then
            log_success "【${repo_name} 克隆成功】"
            CLONE_STATUS[$repo_name]="SUCCESS"
        else
            log_error "【${repo_name} 克隆失败】"
            CLONE_STATUS[$repo_name]="FAILED"
        fi
    fi
done

# =============================================================================
# 步骤3: 依赖安装（UV+阿里镜像）
# =============================================================================

log_step "步骤3: 使用UV+阿里镜像安装依赖"

# 激活conda环境并安装依赖
log_info "激活conda环境 '${CONDA_ENV}'..."

# 获取conda的activate脚本路径
CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ${CONDA_ENV}

log_success "conda环境 '${CONDA_ENV}' 已激活"

# 升级pip（使用UV替代，但先确保基础环境）
log_info "升级基础工具..."
uv pip install --upgrade pip setuptools wheel

# 3.1 安装 vosk-api 依赖
log_info "【UV安装 vosk-api 依赖】"
if [ -d "vosk-api" ]; then
    cd vosk-api
    if uv pip install vosk==0.3.45 librosa==0.10.1 soundfile==0.12.1 pyaudio==0.2.13; then
        log_success "【vosk-api 依赖安装完成】"
    else
        log_error "【vosk-api 依赖安装失败】"
    fi
    cd ..
fi

# 3.2 安装 ECAPA-TDNN 依赖
log_info "【UV安装 ECAPA-TDNN 依赖】"
if [ -d "ECAPA-TDNN" ]; then
    cd ECAPA-TDNN
    if uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
                      scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.2 \
                      matplotlib==3.8.2 librosa==0.10.1; then
        log_success "【ECAPA-TDNN 依赖安装完成】"
    else
        log_error "【ECAPA-TDNN 依赖安装失败】"
    fi
    cd ..
fi

# 3.3 安装 voice-pro 依赖
log_info "【UV安装 voice-pro 依赖】"
if [ -d "voice-pro" ]; then
    cd voice-pro
    if uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 \
                      ffmpeg-python==0.2.0 sounddevice==0.4.6 fairseq==0.12.2; then
        log_success "【voice-pro 依赖安装完成】"
    else
        log_error "【voice-pro 依赖安装失败】"
    fi
    cd ..
fi

# 3.4 安装 TTS-WebUI 依赖
log_info "【UV安装 TTS-WebUI 依赖】"
if [ -d "TTS-WebUI" ]; then
    cd TTS-WebUI
    # 优先安装requirements.txt，再补充特定版本
    if [ -f "requirements.txt" ]; then
        uv pip install -r requirements.txt || log_warn "部分依赖安装失败，继续..."
    fi
    # 补充安装核心依赖（固定版本）
    if uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 \
                      ffmpeg-python==0.2.0 sounddevice==0.4.6; then
        log_success "【TTS-WebUI 依赖安装完成】"
    else
        log_error "【TTS-WebUI 依赖安装失败】"
    fi
    cd ..
fi

# =============================================================================
# 步骤4: 安装完成总结
# =============================================================================

log_step "配置完成总结"

log_info "克隆状态汇总:"
for repo_name in vosk-api ECAPA-TDNN voice-pro TTS-WebUI; do
    status=${CLONE_STATUS[$repo_name]:-"UNKNOWN"}
    case $status in
        SUCCESS)
            echo -e "  ${GREEN}✓${NC} ${repo_name}: 成功"
            ;;
        FAILED)
            echo -e "  ${RED}✗${NC} ${repo_name}: 失败"
            ;;
        SKIPPED)
            echo -e "  ${YELLOW}○${NC} ${repo_name}: 已存在"
            ;;
        *)
            echo -e "  ${BLUE}?${NC} ${repo_name}: ${status}"
            ;;
    esac
done

echo ""
log_success "所有操作完成！"
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  所有仓库克隆完成！${NC}"
echo -e "${GREEN}  conda环境: ${CONDA_ENV} (Python ${PYTHON_VERSION})${NC}"
echo -e "${GREEN}  UV已配置阿里镜像: ${ALI_PYPI}${NC}"
echo -e "${GREEN}  依赖安装完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "项目目录: ${PROJECT_ABS_PATH}"
echo ""
echo "使用说明:"
echo "  1. 激活环境: conda activate ${CONDA_ENV}"
echo "  2. 进入项目: cd ${PROJECT_DIR}"
echo "  3. 各仓库目录:"
echo "     - vosk-api/    : 声纹快速验证"
echo "     - ECAPA-TDNN/  : 声纹核心算法"
echo "     - voice-pro/   : 声纹+语音克隆"
echo "     - TTS-WebUI/   : 工程化声纹实现"
echo ""
echo "UV常用命令:"
echo "  - 安装包:   uv pip install <package>"
echo "  - 卸载包:   uv pip uninstall <package>"
echo "  - 查看列表: uv pip list"
echo "  - 导出:     uv pip freeze > requirements.txt"
echo ""
