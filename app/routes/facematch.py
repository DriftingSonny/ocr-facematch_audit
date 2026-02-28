from fastapi import APIRouter, UploadFile, File, Response
from app import facematch_service

# 创建路由器
router = APIRouter(prefix="", tags=["facematch"])


@router.post("/facematch")
def facematch_process(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    response: Response = None,
):
    """人脸匹配 API"""
    try:
        # 读取两个文件的内容到内存
        file1_content = file1.file.read()
        file2_content = file2.file.read()

        # 调用人脸匹配服务处理图片（内存方式）
        similarity = facematch_service.match(file1_content, file2_content)

        response.status_code = 200
        return {"similarity": float(similarity)}

    except Exception as e:
        response.status_code = 500
        return {"msg": str(e)}
