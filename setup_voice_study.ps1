# =============================================================================
# 声纹学习环境一键配置脚本 - Windows PowerShell版本
# 功能: 批量克隆声纹仓库 + UV+阿里镜像安装依赖
# =============================================================================

# 设置执行策略
$ErrorActionPreference = "Continue"

# 颜色输出函数
function Write-Info($msg) {
    Write-Host "[INFO] $msg" -ForegroundColor Blue
}

function Write-Success($msg) {
    Write-Host "[SUCCESS] $msg" -ForegroundColor Green
}

function Write-Warn($msg) {
    Write-Host "[WARN] $msg" -ForegroundColor Yellow
}

function Write-ErrorMsg($msg) {
    Write-Host "[ERROR] $msg" -ForegroundColor Red
}

function Write-Step($msg) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Blue
    Write-Host "  $msg" -ForegroundColor Blue
    Write-Host "========================================" -ForegroundColor Blue
}

# 配置变量
$CONDA_ENV = "xiaozhi"
$PYTHON_VERSION = "3.9"
$PROJECT_DIR = ".\voice_study"
$ALI_PYPI = "https://mirrors.aliyun.com/pypi/simple/"

# 仓库列表
$REPO_NAMES = @("vosk-api", "ECAPA-TDNN", "voice-pro", "TTS-WebUI")
$REPO_URLS = @{
    "vosk-api" = "https://github.com/alphacep/vosk-api.git"
    "ECAPA-TDNN" = "https://github.com/TaoRuijie/ECAPA-TDNN.git"
    "voice-pro" = "https://github.com/abus-aikorea/voice-pro.git"
    "TTS-WebUI" = "https://github.com/rsxdalv/TTS-WebUI.git"
}

# 克隆状态记录
$CLONE_STATUS = @{}

# =============================================================================
# 步骤1: 环境前置检查与创建
# =============================================================================

Write-Step "步骤1: 环境前置检查与创建"

# 1.1 检查conda
Write-Info "检查conda是否安装..."
$condaCmd = Get-Command conda -ErrorAction SilentlyContinue
if (-not $condaCmd) {
    Write-ErrorMsg "conda未安装，请先安装Anaconda或Miniconda"
    Write-Host "  下载地址: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
}
$CONDA_VERSION = (conda --version)
Write-Success "conda已安装: $CONDA_VERSION"

# 禁用conda自动激活
Write-Info "禁用conda自动激活..."
conda config --set auto_activate_base false | Out-Null

# 1.2 检查git
Write-Info "检查git是否安装..."
$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd) {
    Write-ErrorMsg "git未安装，请先安装git"
    Write-Host "  下载地址: https://git-scm.com/download/win"
    exit 1
}
$GIT_VERSION = (git --version)
Write-Success "git已安装: $GIT_VERSION"

# 1.3 检查/安装UV
Write-Info "检查UV是否安装..."
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Warn "UV未安装，正在通过官方脚本安装..."
    
    try {
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "User") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "Machine")
        
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if (-not $uvCmd) {
            $uvPath = "$env:USERPROFILE\.cargo\bin"
            if (Test-Path "$uvPath\uv.exe") {
                $env:Path += ";$uvPath"
            } else {
                Write-ErrorMsg "UV安装失败，请手动安装"
                exit 1
            }
        }
    } catch {
        Write-ErrorMsg "UV安装失败: $_"
        exit 1
    }
}
$UV_VERSION = (uv --version)
Write-Success "UV已安装: $UV_VERSION"

# 1.4 配置UV使用阿里镜像
Write-Info "配置UV使用阿里PyPI镜像..."
$UV_CONFIG_DIR = "$env:USERPROFILE\.config\uv"
New-Item -ItemType Directory -Force -Path $UV_CONFIG_DIR | Out-Null
$uvConfigContent = @"
[pip]
index-url = "$ALI_PYPI"
trusted-host = ["mirrors.aliyun.com"]
"@
Set-Content -Path "$UV_CONFIG_DIR\uv.toml" -Value $uvConfigContent -Encoding UTF8
Write-Success "UV已配置阿里镜像: $ALI_PYPI"

# 1.5 检查/创建conda环境
Write-Info "检查conda环境'$CONDA_ENV'..."
$envList = conda env list
$envExists = $envList | Select-String "^$CONDA_ENV "
if ($envExists) {
    Write-Warn "conda环境 '$CONDA_ENV' 已存在"
} else {
    Write-Info "创建conda环境 '$CONDA_ENV' (Python $PYTHON_VERSION)..."
    conda create -n $CONDA_ENV python=$PYTHON_VERSION -y
    if ($LASTEXITCODE -ne 0) {
        Write-ErrorMsg "conda环境创建失败"
        exit 1
    }
    Write-Success "conda环境创建成功"
}

# 1.6 创建项目目录
Write-Info "创建项目目录: $PROJECT_DIR"
New-Item -ItemType Directory -Force -Path $PROJECT_DIR | Out-Null
Set-Location $PROJECT_DIR
$PROJECT_ABS_PATH = (Get-Location).Path
Write-Success "项目目录: $PROJECT_ABS_PATH"

# =============================================================================
# 步骤2: 批量克隆仓库
# =============================================================================

Write-Step "步骤2: 批量克隆仓库"

foreach ($repo_name in $REPO_NAMES) {
    $repo_url = $REPO_URLS[$repo_name]
    
    Write-Info "【开始克隆 $repo_name】"
    
    if (Test-Path $repo_name) {
        Write-Warn "目录 $repo_name 已存在，跳过克隆"
        $CLONE_STATUS[$repo_name] = "SKIPPED"
    } else {
        git clone $repo_url $repo_name --depth 1
        if ($LASTEXITCODE -eq 0) {
            Write-Success "【$repo_name 克隆成功】"
            $CLONE_STATUS[$repo_name] = "SUCCESS"
        } else {
            Write-ErrorMsg "【$repo_name 克隆失败】"
            $CLONE_STATUS[$repo_name] = "FAILED"
        }
    }
}

# =============================================================================
# 步骤3: 依赖安装（UV+阿里镜像）
# =============================================================================

Write-Step "步骤3: 使用UV+阿里镜像安装依赖"

Write-Info "激活conda环境 '$CONDA_ENV'..."
$condaBase = (conda info --base).Trim()
& "$condaBase\Scripts\activate.bat" $CONDA_ENV

if ($LASTEXITCODE -ne 0) {
    Write-ErrorMsg "conda环境激活失败"
    exit 1
}

Write-Success "conda环境 '$CONDA_ENV' 已激活"

Write-Info "升级基础工具..."
uv pip install --upgrade pip setuptools wheel

# 3.1 安装 vosk-api 依赖
Write-Info "【UV安装 vosk-api 依赖】"
if (Test-Path "vosk-api") {
    Set-Location vosk-api
    uv pip install vosk==0.3.45 librosa==0.10.1 soundfile==0.12.1 pyaudio==0.2.13
    if ($LASTEXITCODE -eq 0) {
        Write-Success "【vosk-api 依赖安装完成】"
    } else {
        Write-ErrorMsg "【vosk-api 依赖安装失败】"
    }
    Set-Location ..
}

# 3.2 安装 ECAPA-TDNN 依赖
Write-Info "【UV安装 ECAPA-TDNN 依赖】"
if (Test-Path "ECAPA-TDNN") {
    Set-Location ECAPA-TDNN
    uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.2 matplotlib==3.8.2 librosa==0.10.1
    if ($LASTEXITCODE -eq 0) {
        Write-Success "【ECAPA-TDNN 依赖安装完成】"
    } else {
        Write-ErrorMsg "【ECAPA-TDNN 依赖安装失败】"
    }
    Set-Location ..
}

# 3.3 安装 voice-pro 依赖
Write-Info "【UV安装 voice-pro 依赖】"
if (Test-Path "voice-pro") {
    Set-Location voice-pro
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6 fairseq==0.12.2
    if ($LASTEXITCODE -eq 0) {
        Write-Success "【voice-pro 依赖安装完成】"
    } else {
        Write-ErrorMsg "【voice-pro 依赖安装失败】"
    }
    Set-Location ..
}

# 3.4 安装 TTS-WebUI 依赖
Write-Info "【UV安装 TTS-WebUI 依赖】"
if (Test-Path "TTS-WebUI") {
    Set-Location TTS-WebUI
    if (Test-Path "requirements.txt") {
        uv pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "部分依赖安装失败，继续..."
        }
    }
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6
    if ($LASTEXITCODE -eq 0) {
        Write-Success "【TTS-WebUI 依赖安装完成】"
    } else {
        Write-ErrorMsg "【TTS-WebUI 依赖安装失败】"
    }
    Set-Location ..
}

# =============================================================================
# 步骤4: 安装完成总结
# =============================================================================

Write-Step "配置完成总结"

Write-Info "克隆状态汇总:"
foreach ($repo_name in $REPO_NAMES) {
    $status = $CLONE_STATUS[$repo_name]
    if ($status -eq "SUCCESS") {
        Write-Host "  [OK] $repo_name : 成功" -ForegroundColor Green
    } elseif ($status -eq "FAILED") {
        Write-Host "  [FAIL] $repo_name : 失败" -ForegroundColor Red
    } elseif ($status -eq "SKIPPED") {
        Write-Host "  [SKIP] $repo_name : 已存在" -ForegroundColor Yellow
    } else {
        Write-Host "  [?] $repo_name : $status" -ForegroundColor Blue
    }
}

Write-Host ""
Write-Success "所有操作完成！"
Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  所有仓库克隆完成！" -ForegroundColor Green
Write-Host "  conda环境: $CONDA_ENV (Python $PYTHON_VERSION)" -ForegroundColor Green
Write-Host "  UV已配置阿里镜像: $ALI_PYPI" -ForegroundColor Green
Write-Host "  依赖安装完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "项目目录: $PROJECT_ABS_PATH"
Write-Host ""
Write-Host "使用说明:"
Write-Host "  1. 激活环境: conda activate $CONDA_ENV"
Write-Host "  2. 进入项目: cd $PROJECT_DIR"
Write-Host "  3. 各仓库目录:"
Write-Host "     - vosk-api\    : 声纹快速验证"
Write-Host "     - ECAPA-TDNN\  : 声纹核心算法"
Write-Host "     - voice-pro\   : 声纹+语音克隆"
Write-Host "     - TTS-WebUI\   : 工程化声纹实现"
Write-Host ""
Write-Host "UV常用命令:"
Write-Host "  - 安装包:   uv pip install <package>"
Write-Host "  - 卸载包:   uv pip uninstall <package>"
Write-Host "  - 查看列表: uv pip list"
Write-Host "  - 导出:     uv pip freeze > requirements.txt"
Write-Host ""

Write-Host "按任意键继续..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
