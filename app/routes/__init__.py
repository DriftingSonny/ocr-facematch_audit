# 导入所有路由路由器
from app.routes.general_ocr import router as general_ocr_router
from app.routes.facematch import router as facematch_router
from app.routes.ocr_test import router as ocr_test_router
from app.routes.example import router as example_router


# 导出所有路由器
general_ocr = general_ocr_router
facematch = facematch_router
ocr_test = ocr_test_router
example = example_router
