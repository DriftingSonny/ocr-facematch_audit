from fastapi import APIRouter, Form, Response, UploadFile, File
from typing import Optional, Union
import json
import re
import os

from app import (
    logger,
    load_file_content,
    ocr_service,
    facematch_service,
)

# 创建路由器
router = APIRouter(prefix="", tags=["example"])


@router.post("/example")
def example_process(
    id_no: str = Form(...),
    id_card_info_img=Form(...),
    id_card_emblem_img=Form(...),
    scene_img=Form(...),
    response: Response = None,
):
    """example API"""
    logger.info("-" * 70)
    logger.info("开始example服务")

    try:
        # 加载文件内容
        id_card_info_bytes = load_file_content(id_card_info_img)
        id_card_emblem_bytes = load_file_content(id_card_emblem_img)
        scene_bytes = load_file_content(scene_img)

        # 人脸识别对比
        try:
            scene_result = facematch_service.match(scene_bytes, id_card_info_bytes)
            scene_result = float(scene_result)
        except Exception as e:
            logger.error(f"人脸对比异常: {type(e).__name__}: {str(e)}")
            scene_result = 0.0  # 确保变量被赋值

        # 执行OCR识别并提取身份证信息
        # 检测身份证国徽面ocr信息
        try:
            # 使用两种不同的预处理方法进行OCR识别
            result1, _ = ocr_service.process_image(id_card_emblem_bytes, type=1)
            result2, _ = ocr_service.process_image(id_card_emblem_bytes, type=2)
            # 合并两种预处理方法的OCR结果
            id_card_emblem_result = []
            if result1 and result1[0]:
                id_card_emblem_result.extend(result1[0])
            if result2 and result2[0]:
                id_card_emblem_result.extend(result2[0])
            # 如果有结果，包装成标准格式
            if id_card_emblem_result:
                id_card_emblem_result = [id_card_emblem_result]
            id_card_emblem_text = ""
            if id_card_emblem_result and id_card_emblem_result[0]:
                id_card_emblem_text = "\n".join(
                    [
                        line[1][0]
                        for line in id_card_emblem_result[0]
                        if len(line) > 1
                        and isinstance(line[1], (list, tuple))
                        and len(line[1]) > 1
                    ]
                )
        except Exception as e:
            id_card_emblem_text = ""
            logger.error(f"证件国徽面OCR识别错误: {type(e).__name__}: {str(e)}")

        # 身份证照片信息面OCR识别
        try:
            # 使用两种不同的预处理方法进行OCR识别
            result1, _ = ocr_service.process_image(id_card_info_bytes, type=1)
            result2, _ = ocr_service.process_image(id_card_info_bytes, type=2)
            # 合并两种预处理方法的OCR结果
            id_card_info_result = []
            if result1 and result1[0]:
                id_card_info_result.extend(result1[0])
            if result2 and result2[0]:
                id_card_info_result.extend(result2[0])
            # 如果有结果，包装成标准格式
            if id_card_info_result:
                id_card_info_result = [id_card_info_result]
            id_card_info_text = ""
            if id_card_info_result and id_card_info_result[0]:
                id_card_info_text = "\n".join(
                    [
                        line[1][0]
                        for line in id_card_info_result[0]
                        if len(line) > 1
                        and isinstance(line[1], (list, tuple))
                        and len(line[1]) > 1
                    ]
                )
        except Exception as e:
            id_card_info_text = ""
            logger.error(f"证件年龄信息识别错误: {type(e).__name__}: {str(e)}")

        result = {
            "id_no": id_no,
            "id_card_emblem_result": id_card_emblem_text,
            "idcard_info_result": id_card_info_text,
            "scene_result": scene_result,
        }
        # 返回结果
        logger.debug(f"example服务结果{result}")
        response.status_code = 200
        return {
            "example": {
                "result": result,
            },
        }

    except Exception as e:
        logger.error(f"example服务异常: {str(e)}")
        response.status_code = 500
        return {
            "example": {
                "error": str(e),
            },
        }
