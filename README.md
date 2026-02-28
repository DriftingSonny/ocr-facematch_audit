# AI稽核服务

本项目提供较为全面的AI服务能力。

暂时不支持gpu，仅支持cpu。

程序每日新建日志需要将程序重启。

ocr模型能够在运行的时候自动下载。人脸识别模型不能自动下载，需要手动下载并放到services/models/目录下。

## 功能介绍

- 基础接口有人脸对比和ocr
- 聚合接口有示例接口及一个ocr可视化接口

## 本地调试

python版本为3.10

```bash
# 安装依赖
pip install -r requirements.txt
# 运行项目
python run.py
```

## 服务解析

向外暴露的端口为5000
上传方式：multipart/form-data
访问地址：<http://IP:5000/>

### 人脸比对

访问地址：<http://IP:5000/facematch>

post命令示例：

```bash
curl -X POST http://localhost:5000/facematch -F "file1=@路径" -F "file2=@路径"
```

返回结果：

```json
{
    <!-- 人脸比对相似度 -->
    "similarity": 0.5294784307479858
}
```

### 通用OCR

访问地址：<http://IP:5000/general_ocr>

post命令示例：

```bash
curl -X POST http://localhost:5000/general_ocr -F "file=@路径"
```

返回结果：

```json
{
    <!-- ocr识别结果 -->
    "text": "公民身份号码\n住址\n出生\n性别男\n姓名\n广州市...\nyyyy年mm月dd日\n张三\n民族汉\n44012319890101007X"
}
```

### 示例

访问地址：<http://IP:5000/example>

这个是示例服务，调用了通用OCR和facematch的接口服务来实现稽核；参数包括id_no、id_card_info_img、id_card_emblem_img、scene_img；详细结果会在日志的debug级别输出。使用路径不是上传文件，不带@。

post命令示例：

```bash
curl -X POST http://localhost:5000/example -F "id_no=xxxx" -F "id_card_info_img=网址" -F "id_card_emblem_img=路径" -F "scene_img=路径" 
```

返回结果：

```json
{
    <!-- 示例识别结果 -->
    "example": {
        "result":"识别结果"
    }
}
```

### 可视化OCR测试

访问地址：<http://IP:5000/ocr_test>

ocr测试服务，从URL获取文件并调用通用OCR服务，然后可视化结果。使用路径不是上传文件，不带@。（通常本地测试用）

post命令示例：

```bash
curl -X POST http://localhost:5000/ocr_test -F "image_url= ..."
```

返回结果：

```json
{
    <!-- 可视化OCR识别结果 -->
    "text": "公民身份号码\n住址\n出生\n性别男\n姓名\n广州市...\nyyyy年mm月dd日\n张三\n民族汉\n44012319890101007X"
}
```

## 容器化部署

```bash
# 构建镜像
docker build -t OCR_FaceMatch .
# 本地试验运行容器
docker run -p 5000:5000 -v "c:\Users\19221\Desktop\ai_audit\ai_jihe2\logs:/opt/ai_jihe2/logs" --name ai_jihe OCR_FaceMatch
# 本地保存镜像
docker save -o D://jihe_ai//docker包//OCR_FaceMatch.tar OCR_FaceMatch
# 转到服务器操作
# 服务器加载镜像
docker load -i OCR_FaceMatch.tar
# 服务器运行容器
docker run -p 5000:5000 -v "/home/zjsm/jihe_ai/logs:/opt/ai_jihe2/logs" --name OCR_FaceMatch OCR_FaceMatch
```
