# WSL2 + Ubuntu 安装指南（Windows）

## 方法一：自动安装（推荐）

以管理员身份打开 PowerShell，执行：

```powershell
wsl --install
```

这将自动安装：
- WSL2
- Ubuntu（默认发行版）

安装完成后重启电脑，然后设置Ubuntu用户名和密码。

## 方法二：手动安装

### 步骤1：启用WSL
以管理员身份打开 PowerShell：

```powershell
# 启用WSL
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart

# 启用虚拟机平台
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart

# 重启电脑
restart-computer
```

### 步骤2：设置WSL2为默认版本
```powershell
wsl --set-default-version 2
```

### 步骤3：安装Ubuntu
打开 Microsoft Store，搜索 "Ubuntu"，安装 Ubuntu 22.04 LTS。

或者使用命令行：
```powershell
wsl --install -d Ubuntu-22.04
```

### 步骤4：配置Ubuntu
首次启动Ubuntu，设置用户名和密码。

## 验证安装

```powershell
wsl --list --verbose
```

应显示：
```
  NAME      STATE           VERSION
* Ubuntu    Running         2
```

## 进入WSL

```powershell
wsl
```

或

```powershell
ubuntu
```

## WSL常用命令

```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装基础工具
sudo apt install git curl wget vim -y

# 退出WSL
exit

# 关闭WSL
wsl --shutdown
```

## 故障排除

### 问题1：WSL2安装失败，提示虚拟化未启用
**解决**：BIOS中启用虚拟化（Intel VT-x / AMD-V）

### 问题2：网络连接问题
**解决**：在WSL中执行：
```bash
sudo rm /etc/resolv.conf
sudo bash -c 'echo "nameserver 8.8.8.8" > /etc/resolv.conf'
```

### 问题3：磁盘空间不足
**解决**：清理WSL
```powershell
wsl --shutdown
diskpart
# 在diskpart中：
# select vdisk file="%USERPROFILE%\AppData\Local\Packages\CanonicalGroupLimited...\LocalState\ext4.vhdx"
# compact vdisk
```
