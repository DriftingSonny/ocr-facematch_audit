# 使用Ubuntu 22.04作为基础镜像
FROM ubuntu:22.04

# 设置工作目录
WORKDIR /opt/ai_jihe2

# 创建logs目录（确保容器中存在此目录）
RUN mkdir -p /opt/ai_jihe2/logs

# 声明日志卷，便于持久化日志数据
VOLUME ["/opt/ai_jihe2/logs"]

# 安装Python 3.10和必要的系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    python3.10-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 配置pip使用腾讯云镜像源，提高Python包下载速度
RUN pip3 config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple

# 复制依赖文件
COPY requirements.txt /opt/ai_jihe2/

# 通过requirements.txt安装项目依赖
RUN pip3 install --no-cache-dir -r requirements.txt

# 复制必要的项目文件
COPY app /opt/ai_jihe2/app/
COPY services /opt/ai_jihe2/services/
COPY run.py /opt/ai_jihe2/

# 容器启动时运行run.py
CMD ["python3.10","run.py"]