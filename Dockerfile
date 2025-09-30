# 使用一个包含 Python 和 CUDA 的基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制所有项目文件到容器中
COPY . .

# 暴露端口
EXPOSE 8000

# 容器启动时运行的命令
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
