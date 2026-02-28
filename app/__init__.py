from fastapi import FastAPI
from fastapi.responses import JSONResponse
import datetime
import pytz
import os
import logging
import json
from services.facematch import FaceMatch
from services.general_ocr import GeneralOCR

# 从新模块导入
from app.utils import (
    allowed_image_file,
    load_file_content,
    setup_logger,
)

# 全局变量
logger = None
ocr_service = None
facematch_service = None


def create_app():
    """创建FastAPI应用实例"""
    global logger, ocr_service, facematch_service

    app = FastAPI(
        title="稽核服务", description="提供OCR识别、人脸匹配等稽核服务", version="1.0.0"
    )

    # 初始化日志
    logger = setup_logger()
    logger.info("=" * 70)
    logger.info("开始ai稽核服务")

    # 初始化服务实例
    ocr_service = GeneralOCR()
    facematch_service = FaceMatch()

    logger.info("=" * 70)

    # 导入并注册路由器
    from app.routes import (
        general_ocr,
        facematch,
        ocr_test,
        example,
    )

    app.include_router(general_ocr)
    app.include_router(facematch)
    app.include_router(ocr_test)
    app.include_router(example)

    return app


# 创建并导出app实例
app = create_app()
