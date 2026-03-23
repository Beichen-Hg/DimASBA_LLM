#!/bin/bash
# 快速部署脚本 - 部署项目到远程GPU服务器
# 使用方法: ./deploy_to_remote.sh <remote_user@remote_host> [remote_path]

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

if [ $# -lt 1 ]; then
    echo -e "${RED}错误: 需要提供远程服务器地址${NC}"
    echo "使用方法: $0 <user@host> [remote_path]"
    echo "示例: $0 user@192.168.1.100 /home/user/experiments"
    exit 1
fi

REMOTE_HOST="$1"
REMOTE_PATH="${2:-~/proposal}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo -e "${GREEN}=== 项目快速部署工具 ===${NC}"
echo "本地路径: $PROJECT_DIR"
echo "远程服务器: $REMOTE_HOST"
echo "远程路径: $REMOTE_PATH"
echo ""

echo -e "${YELLOW}[1/5] 测试SSH连接...${NC}"
if ! ssh -o ConnectTimeout=5 "$REMOTE_HOST" "echo '连接成功'" > /dev/null 2>&1; then
    echo -e "${RED}错误: 无法连接到远程服务器 $REMOTE_HOST${NC}"
    exit 1
fi
echo -e "${GREEN}✓ SSH连接正常${NC}"

echo -e "${YELLOW}[2/5] 创建远程目录...${NC}"
ssh "$REMOTE_HOST" "bash -lc 'REMOTE_PATH=\"$REMOTE_PATH\"; case \"\$REMOTE_PATH\" in ~/*) REMOTE_PATH=\"\$HOME/\${REMOTE_PATH#~/}\" ;; esac; mkdir -p \"\$REMOTE_PATH/project\"'"
echo -e "${GREEN}✓ 远程目录已创建${NC}"

echo -e "${YELLOW}[3/5] 同步项目文件（约50MB）...${NC}"
rsync -avz --progress \
    --exclude='outputs/cache/' \
    --exclude='outputs/runs/' \
    --exclude='outputs/evals/' \
    --exclude='*.pyc' \
    --exclude='__pycache__/' \
    --exclude='.pytest_cache/' \
    --exclude='*.log' \
    --exclude='.git/' \
    "$PROJECT_DIR/" "$REMOTE_HOST:$REMOTE_PATH/project/"
echo -e "${GREEN}✓ 项目文件同步完成${NC}"

echo -e "${YELLOW}[4/5] 同步配置文件...${NC}"
cd "$PROJECT_DIR/.."
rsync -avz --progress \
    --include='*.md' \
    --include='*.yml' \
    --include='*.yaml' \
    --exclude='*' \
    ./ "$REMOTE_HOST:$REMOTE_PATH/"
echo -e "${GREEN}✓ 配置文件同步完成${NC}"

echo -e "${YELLOW}[5/5] 设置远程环境...${NC}"
ssh "$REMOTE_HOST" "REMOTE_PATH='$REMOTE_PATH' bash -s" << 'ENDSSH'
set -e

case "$REMOTE_PATH" in
    ~/*)
        REMOTE_PATH="$HOME/${REMOTE_PATH#~/}"
        ;;
esac

cd "$REMOTE_PATH"
echo "检查Python环境..."
python3 --version || { echo "错误: 未找到Python3"; exit 1; }

if command -v conda &> /dev/null; then
    echo "发现Conda，准备环境..."
    ENV_NAME="brighter-bd"
    eval "$(conda shell.bash hook)"
    if conda env list | grep -q "^$ENV_NAME "; then
        echo "环境已存在，执行更新..."
        conda env update -f project/environment.yml --prune
    else
        echo "创建环境 $ENV_NAME ..."
        conda env create -f project/environment.yml
    fi
    conda activate "$ENV_NAME"
    pip install -e project
    echo "环境已就绪: conda activate $ENV_NAME"
else
    echo "未发现Conda，使用pip安装依赖..."
    pip3 install -e project --user
fi
ENDSSH

echo ""
echo -e "${GREEN}=== 部署完成！ ===${NC}"
echo ""
echo "下一步："
echo "1. 登录: ssh $REMOTE_HOST"
echo "2. 进入: cd $REMOTE_PATH/project"
echo "3. 激活: conda activate brighter-bd"
echo "4. 运行: python scripts/your_script.py"
echo ""
echo -e "${YELLOW}注意: 缓存文件未同步（63GB），会自动重新生成${NC}"
