from fastapi import APIRouter, UploadFile, File, Response
from app import allowed_image_file, ocr_service

# 创建路由器
router = APIRouter(prefix="", tags=["general_ocr"])


@router.post("/general_ocr")
def ocr_process(file: UploadFile = File(...), response: Response = None):
    """OCR 识别 API"""
    try:
        # 检查文件类型
        if not allowed_image_file(file.filename):
            response.status_code = 400
            return {"msg": "不支持的文件类型，仅支持PNG、JPG、JPEG"}

        # 读取文件内容到内存
        file_content = file.file.read()

        # 调用OCR服务处理图片（内存方式）
        result, _ = ocr_service.process_image(file_content)

        if not result or not result[0]:
            response.status_code = 200
            return {"text": ""}

        # 提取识别的文字内容
        ocr_text = "\n".join(
            [
                line[1][0]
                for line in result[0]
                if len(line) > 1
                and isinstance(line[1], (list, tuple))
                and len(line[1]) > 1
            ]
        )

        response.status_code = 200
        return {"text": ocr_text}

    except Exception as e:
        response.status_code = 500
        return {"msg": str(e)}
