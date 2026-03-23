# 快速部署指南

## 📦 项目概况

- **项目总大小**: 63GB
- **核心代码**: ~50MB（src, scripts, configs, data）
- **缓存文件**: 63GB（outputs/cache 43GB + outputs/runs 20GB）

**部署策略**: 只传输核心代码和配置，缓存文件会在远程自动重新生成。

---

## 🚀 方法一：使用自动部署脚本（推荐）

### 1. 准备工作

确保你可以SSH到远程服务器：

```bash
# 测试SSH连接
ssh user@remote-server

# 如果需要配置SSH密钥（避免每次输入密码）
ssh-copy-id user@remote-server
```

### 2. 运行部署脚本

```bash
cd /home/zolihkmu/proposal/project

# 基本用法（部署到远程的 ~/proposal 目录）
./deploy_to_remote.sh user@remote-server

# 指定远程路径
./deploy_to_remote.sh user@remote-server /path/to/experiments
```

### 3. 脚本会自动完成

- ✓ 测试SSH连接
- ✓ 创建远程目录
- ✓ 同步项目文件（排除缓存，约50MB）
- ✓ 同步配置文件
- ✓ 设置Python环境（conda或pip）

### 4. 登录远程服务器开始实验

```bash
ssh user@remote-server
cd ~/proposal/project

# 激活环境
conda activate brighter-bd

# 运行实验
python scripts/your_experiment.py
```

---

## 🔧 方法二：手动部署

### 1. 使用rsync同步

```bash
# 从本地同步到远程（排除大文件）
rsync -avz --progress \
    --exclude='outputs/cache/' \
    --exclude='outputs/runs/' \
    --exclude='outputs/evals/' \
    --exclude='*.pyc' \
    --exclude='__pycache__/' \
    /home/zolihkmu/proposal/project/ \
    user@remote-server:~/proposal/project/
```

### 2. 在远程服务器上设置环境

```bash
ssh user@remote-server
cd ~/proposal/project

# 使用conda（推荐）
conda env create -f environment.yml
conda activate brighter-bd

# 或使用pip
pip3 install -e . --user
```

---

## 📊 当前实验状态

根据 `W1_EXPERIMENT_STATUS.md`，你正在运行的实验：

### 已完成的实验
- ✅ 原版W1配置 (RMSE_VA: 0.9338)
- ✅ 改版1 (lr2e-5, ep8) (RMSE_VA: 0.9418)
- ✅ head_linear, head_mlp_512, head_dual_mlp 快速测试
- ✅ old_w1_dual_mlp, old_w1_mlp_512 完整配置测试

### 进行中的实验
- ⏳ 改版2 (lr1e-4, ep6) - 4/6 epochs

---

## 🎯 在远程服务器上运行实验

### 1. 运行当前的W1实验

```bash
# 激活环境
conda activate brighter-bd

# 查看可用的配置
ls configs/w1_*.yml

# 运行特定配置
python scripts/run_w1_experiment.py --config configs/w1_your_config.yml
```

### 2. 监控实验进度

```bash
# 查看日志
tail -f logs/your_experiment.log

# 查看GPU使用情况
nvidia-smi

# 使用watch实时监控
watch -n 1 nvidia-smi
```

---

## ❓ 常见问题

### Q1: 如何加速传输？

如果网络较慢，可以先压缩再传输：

```bash
# 在本地压缩
cd /home/zolihkmu/proposal
tar czf project_core.tar.gz \
    --exclude='project/outputs/cache' \
    --exclude='project/outputs/runs' \
    --exclude='project/outputs/evals' \
    project/

# 传输压缩包
scp project_core.tar.gz user@remote-server:~/

# 在远程解压
ssh user@remote-server
cd ~
tar xzf project_core.tar.gz
```

### Q2: 如何同步实验结果回本地？

```bash
# 只同步结果文件（不包括缓存）
rsync -avz --progress \
    --include='*.log' \
    --include='*.json' \
    --include='*.csv' \
    --include='checkpoints/' \
    --exclude='cache/' \
    user@remote-server:~/proposal/project/outputs/ \
    /home/zolihkmu/proposal/project/outputs/
```

### Q3: 如何在多个GPU上并行运行？

```bash
# GPU 0
CUDA_VISIBLE_DEVICES=0 python scripts/experiment1.py &

# GPU 1
CUDA_VISIBLE_DEVICES=1 python scripts/experiment2.py &

# GPU 2
CUDA_VISIBLE_DEVICES=2 python scripts/experiment3.py &

# 查看所有后台任务
jobs
```

---

## 💡 性能优化建议

### 1. 使用tmux/screen保持会话

```bash
# 安装tmux
sudo apt install tmux  # Ubuntu/Debian

# 创建会话
tmux new -s experiment

# 运行实验
python scripts/your_experiment.py

# 断开会话（实验继续运行）
Ctrl+B, 然后按 D

# 重新连接
tmux attach -t experiment
```

### 2. 使用nohup后台运行

```bash
# 后台运行，输出到日志
nohup python scripts/your_experiment.py > experiment.log 2>&1 &

# 查看进程
ps aux | grep python

# 查看日志
tail -f experiment.log
```

---

## 📝 快速命令参考

```bash
# 部署到远程
./deploy_to_remote.sh user@server

# 登录远程
ssh user@server

# 激活环境
conda activate brighter-bd

# 运行实验
cd ~/proposal/project
python scripts/your_experiment.py

# 监控GPU
watch -n 1 nvidia-smi

# 查看日志
tail -f logs/*.log

# 同步结果回本地
rsync -avz user@server:~/proposal/project/outputs/ ./outputs/
```

---

**最后更新**: 2026-03-24
