import os
import logging
import datetime
import pytz
import requests
import time
from functools import wraps
from flask import request
from app.config import IMAGE_ALLOWED_EXTENSIONS, LOG_LEVEL
from fastapi import UploadFile


def allowed_image_file(filename):
    """检查文件扩展名是否允许"""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in IMAGE_ALLOWED_EXTENSIONS
    )


def load_file_content(file_input):
    """
    加载文件内容，支持URL、本地路径和上传文件
    - param file_input: 文件输入，可以是URL字符串、本地路径字符串或UploadFile对象
    - return: 文件字节数据
    """
    if isinstance(file_input, UploadFile) or hasattr(file_input, "file"):
        # 从上传文件读取
        try:
            return file_input.file.read()
        except Exception as e:
            raise Exception(f"读取上传文件失败: {str(e)}")
    elif isinstance(file_input, str) and (
        file_input.startswith("http://") or file_input.startswith("https://")
    ):
        # 从URL下载
        try:
            # 发送GET请求获取文件内容
            response = requests.get(file_input, timeout=30)
            response.raise_for_status()  # 检查请求是否成功
            # 检查下载内容是否为空
            if not response.content:
                raise Exception(f"从URL下载的内容为空: {file_input}")
            return response.content
        except requests.exceptions.RequestException as e:
            raise Exception(f"从URL下载文件失败: {str(e)}")
    elif isinstance(file_input, str):
        # 从本地文件读取
        try:
            with open(file_input, "rb") as f:
                return f.read()
        except Exception as e:
            raise Exception(f"读取本地文件失败: {str(e)}")
    else:
        raise Exception(f"无效的文件输入类型: {type(file_input)}")


def setup_logger():
    """配置日志记录功能"""
    # 创建logger
    logger = logging.getLogger("ai_jihe_server")
    logger.setLevel(LOG_LEVEL)

    # 避免重复添加处理器
    if not logger.handlers:
        # 创建文件处理器
        # 确保logs目录存在
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
        os.makedirs(log_dir, exist_ok=True)
        # 创建日志文件路径，使用北京时间
        beijing_time = datetime.datetime.now(pytz.timezone("Asia/Shanghai"))
        log_file = os.path.join(
            log_dir, f"ai_jihe_server_{beijing_time.strftime('%Y%m%d')}.log"
        )
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(LOG_LEVEL)

        # 创建格式化器，并设置为北京时间
        class CSTFormatter(logging.Formatter):
            def converter(self, timestamp):
                # 转换为北京时间（UTC+8）
                return datetime.datetime.fromtimestamp(
                    timestamp, pytz.timezone("Asia/Shanghai")
                )

            def formatTime(self, record, datefmt=None):
                dt = self.converter(record.created)
                if datefmt:
                    s = dt.strftime(datefmt)
                else:
                    s = dt.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
                    s += " CST"
                return s

        formatter = CSTFormatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)

        # 仅添加文件处理器到logger
        logger.addHandler(fh)

    return logger
