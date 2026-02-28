from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import os

# url测试用，提供静态文件服务，同时运行会大幅增加服运行时间

# 创建 FastAPI 实例
app = FastAPI(
    title="静态文件服务",
    description="提供 assets 文件夹的静态文件访问",
    version="1.0.0",
)

# 获取 assets 目录的绝对路径
assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

# 挂载静态文件目录，路径为 /assets
app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


# 根路径
@app.get("/")
def read_root():
    return {"message": "静态文件服务运行中", "assets_path": "/assets"}


if __name__ == "__main__":
    import uvicorn

    # 在 5001 端口运行，避免与主服务冲突
    uvicorn.run("static_server:app", host="0.0.0.0", port=5001, reload=False)
