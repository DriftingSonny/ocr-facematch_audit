from fastapi import APIRouter, Form, Response
import hashlib
from app import logger, load_file_content, ocr_service

# 创建路由器
router = APIRouter(prefix="", tags=["ocr_test"])


@router.post("/ocr_test")
def ocr_test_process(image_url: str = Form(...), response: Response = None):
    """
    ocr测试接口，从URL、本地路径或上传文件获取文件并调用OCR服务，可视化结果
    """
    try:
        # 验证参数
        if not image_url:
            response.status_code = 400
            return {"msg": "缺少必要参数: image_url"}

        # 加载文件内容
        image_bytes = load_file_content(image_url)

        # 调用OCR服务处理图片
        result, processed_image = ocr_service.process_image(image_bytes)
        # 使用URL的哈希值作为文件名，避免特殊字符导致保存失败
        url_hash = hashlib.md5(image_url.encode("utf-8")).hexdigest()
        ocr_service.visualize_ocr(result, processed_image, f"./tests/{url_hash}.jpg")

        # 提取识别文本
        ocr_text = ""
        if result and result[0]:
            ocr_text = "\n".join(
                [
                    line[1][0]
                    for line in result[0]
                    if len(line) > 1
                    and isinstance(line[1], (list, tuple))
                    and len(line[1]) > 1
                ]
            )

        # 返回结果
        response.status_code = 200
        return {
            "text": ocr_text,
        }

    except HTTPException:
        raise
    except Exception as e:
        response.status_code = 500
        return {"msg": str(e)}
