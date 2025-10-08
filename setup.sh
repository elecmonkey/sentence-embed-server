#!/bin/bash

# Sentence Embedding API 初装脚本
# 用于自动化设置开发环境

set -e  # 遇到错误时退出

echo "🚀 开始设置 Sentence Embedding API 开发环境..."

# 检查Python版本
echo "📋 检查Python版本..."
if ! command -v python3 &> /dev/null; then
    echo "❌ 错误: 未找到python3，请先安装Python 3.8或更高版本"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✅ 找到Python版本: $PYTHON_VERSION"

# 检查Python版本是否满足要求
if python3 -c 'import sys; exit(0 if sys.version_info >= (3, 8) else 1)'; then
    echo "✅ Python版本满足要求 (>= 3.8)"
else
    echo "❌ 错误: Python版本过低，需要3.8或更高版本"
    exit 1
fi

# 创建虚拟环境
echo "🔧 创建虚拟环境..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✅ 虚拟环境创建成功"
else
    echo "✅ 虚拟环境已存在"
fi

# 激活虚拟环境
echo "🔌 激活虚拟环境..."
source venv/bin/activate

# 升级pip
echo "⬆️ 升级pip..."
pip install --upgrade pip

# 安装依赖
echo "📦 安装项目依赖..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "✅ 依赖安装完成"
else
    echo "⚠️ 未找到requirements.txt，手动安装核心依赖..."
    pip install fastapi uvicorn sentence-transformers requests
    echo "✅ 核心依赖安装完成"
fi

# 检查模型下载
echo "🤖 检查模型..."
python3 -c "
import sys
try:
    from sentence_transformers import SentenceTransformer
    print('正在下载模型...')
    model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    print('✅ 模型下载/验证完成')
except Exception as e:
    print(f'❌ 模型下载失败: {e}')
    sys.exit(1)
"

# 创建启动脚本
echo "📝 创建启动脚本..."
cat > start_server.sh << 'EOF'
#!/bin/bash
# 启动API服务器

echo "🚀 启动 Sentence Embedding API 服务器..."

# 激活虚拟环境
source venv/bin/activate

# 启动服务器
python app.py
EOF

chmod +x start_server.sh
echo "✅ 启动脚本创建完成: start_server.sh"

# 创建测试脚本
echo "📝 创建测试脚本..."
cat > run_tests.sh << 'EOF'
#!/bin/bash
# 运行API测试

echo "🧪 运行API测试..."

# 激活虚拟环境
source venv/bin/activate

# 检查服务器是否运行
if ! curl -s http://127.0.0.1:5100/health > /dev/null; then
    echo "❌ API服务器未运行，请先启动服务器:"
    echo "   ./start_server.sh"
    exit 1
fi

# 运行测试
python test.py
EOF

chmod +x run_tests.sh
echo "✅ 测试脚本创建完成: run_tests.sh"

# 创建开发环境配置文件
echo "📝 创建开发环境配置..."
cat > .env.example << 'EOF'
# API配置
API_HOST=127.0.0.1
API_PORT=5100

# 模型配置
MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
MODEL_CACHE_DIR=./models

# 日志配置
LOG_LEVEL=INFO
LOG_FILE=api.log
EOF

echo "✅ 环境配置示例文件创建完成: .env.example"

# 显示使用说明
echo ""
echo "🎉 安装完成！"
echo ""
echo "📖 使用说明:"
echo "  1. 启动API服务器:"
echo "     ./start_server.sh"
echo ""
echo "  2. 在另一个终端运行测试:"
echo "     ./run_tests.sh"
echo ""
echo "  3. 手动运行测试:"
echo "     source venv/bin/activate"
echo "     python test.py"
echo ""
echo "  4. API文档地址:"
echo "     http://127.0.0.1:5100/docs"
echo ""
echo "  5. 健康检查:"
echo "     curl http://127.0.0.1:5100/health"
echo ""
echo "✅ 环境设置完成，可以开始开发了！"