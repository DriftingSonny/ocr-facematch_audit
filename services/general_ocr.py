import os

import cv2
import numpy as np
from paddleocr import PaddleOCR
from paddleocr.tools.infer.utility import draw_ocr
import logging

# 使用 main.py 中配置的同一个 logger
logger = logging.getLogger("ai_jihe_server")

import time


class GeneralOCR:
    """
    通用OCR识别类
    - def process_image : 图像处理
    - def crop_image ： 根据识别结果截取图像
    - def visualize_ocr : 可视化OCR识别结果
    """

    def __init__(self):
        # 获取当前文件所在目录的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 初始化OCR模型
        self.ocr = PaddleOCR(
            det_model_dir=os.path.join(
                current_dir, "models", "ch_PP-OCRv5_server_det"
            ),  # 服务器端检测模型（使用绝对路径）
            rec_model_dir=os.path.join(
                current_dir, "models", "ch_PP-OCRv5_server_rec"
            ),  # 服务器端识别模型（使用绝对路径）服务器端识别模型
            cls_model_dir=os.path.join(
                current_dir, "models", "ch_PP-OCRv5_server_cls"
            ),  # 服务器端分类模型（使用绝对路径）
            use_angle_cls=True,
            device="cpu",
            enable_mkldnn=False,  # 禁用MKL-DNN以避免指令集问题
            cpu_threads=1,  # 使用单线程以提高稳定性
            precision="fp32",
            show_log=False,
            det_limit_side_len=640,  # 检测框边长限制
            rec_bs=1,  # 识别批量大小
        )
        logger.info(
            "OCR模型初始化完成，使用检测模型：ch_PP-OCRv5_server_det，识别模型：ch_PP-OCRv5_server_rec，分类模型：ch_PP-OCRv5_server_cls"
        )

    def correct_image_orientation1(self, image):
        """
        ## 图像矫正与优化
        - param image: 输入图像
        - return: 矫正优化后的图像
        """
        # 转换为灰度图
        processed_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 高斯降噪（减少图像噪声干扰）
        processed_image = cv2.GaussianBlur(processed_image, (3, 3), 0)
        # 对比度调整
        processed_image = cv2.convertScaleAbs(processed_image, alpha=1.2)
        # 图像锐化处理（增强文本细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        processed_image = cv2.filter2D(processed_image, -1, kernel)
        return processed_image

    def correct_image_orientation2(self, image):
        """
        ## 图像矫正与优化
        - param image: 输入图像
        - return: 矫正优化后的图像
        """
        # 转换为灰度图
        processed_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 高斯降噪（减少图像噪声干扰）
        processed_image = cv2.GaussianBlur(processed_image, (3, 3), 0)
        # 对比度调整
        processed_image = cv2.convertScaleAbs(processed_image, alpha=1.35)
        # 图像锐化处理（增强文本细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        processed_image = cv2.filter2D(processed_image, -1, kernel)
        return processed_image

    def process_image(self, image_bytes, type=1):
        """
        ## 从字节数据处理图像（内存中处理）
        - param image_bytes: 图像字节数据
        """
        # 从内存中解码图像
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise Exception("Image decode Error: 无法解码图像")
        # 图像矫正与优化
        match type:
            case 1:
                processed_image = self.correct_image_orientation1(image)
            case 2:
                processed_image = self.correct_image_orientation2(image)
        # 执行OCR识别，传递矫正后的图像数组
        result = self.ocr.ocr(processed_image)
        # 检查结果是否为空
        if not result or not result[0]:
            logger.warning("未检测到文本")
            return None, processed_image
        # 遍历识别结果，正确处理结构
        for line in result[0]:
            # 检查line的结构
            if (
                len(line) > 1
                and isinstance(line[1], (list, tuple))
                and len(line[1]) > 1
            ):
                coordinate = line[0]
                text = line[1][0]
                score = line[1][1]
                # logger.info(f"文本: {text}，坐标: {coordinate}，置信度: {score:.4f}")
            else:
                # 如果结构不符合预期，打印原始line以供调试
                logger.warning(f"意外的结果结构: {line}")
        return result, processed_image

    def crop_image(
        self, result, processed_image, text, vertex, range, output_path=None
    ):
        """
        ## 截取识别区域为基准的矩形图像
        - param result: OCR识别结果
        - param processed_image: 处理后的图像
        - param text: 识别文本
        - param vertex: 顶点 （left_top, right_top, right_bottom, left_bottom）
        - param range[y_max, y_min, x_max, x_min] : 范围
        - param output_path: 输出路径
        """
        # 检查result是否为None
        if result is None:
            logger.warning("未检测到文本，无法截取图像")
            return None
        coordinate = None
        # 遍历识别结果，找到匹配的文本
        for line in result[0]:
            # text存在于line[1][0]中
            if text in line[1][0]:
                coordinate = line[0]
                break
        # 检查是否找到匹配的文本
        if coordinate is None:
            logger.warning(f"未找到文本: {text}")
            return None
        # 通过顶点获取坐标
        if vertex == "left_top":
            x, y = coordinate[0]
        elif vertex == "right_top":
            x, y = coordinate[1]
        elif vertex == "right_bottom":
            x, y = coordinate[2]
        elif vertex == "left_bottom":
            x, y = coordinate[3]
        # 通过范围确定截取区域 数组4个数据
        # 截取图像
        crop_img = processed_image[
            int(y + range[0]) : int(y + range[1]), int(x + range[2]) : int(x + range[3])
        ]
        # 保存图像
        if output_path:
            cv2.imwrite(output_path, crop_img)
            logger.info(f"截取图像已保存至: {output_path}")
        else:
            logger.info("未指定输出路径，跳过保存截取图像。")

    def visualize_ocr(self, result, processed_image, output_path=None):
        """
        ## 可视化OCR识别结果
        - param result: OCR识别结果
        - param processed_image: 处理后的图像
        - param output_path: 输出路径
        """
        # 检查result是否为None
        if result is None:
            logger.warning("未检测到文本，无法可视化")
            return None
        # 转换为RGB格式
        image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        # 提取文本框坐标、文本内容和置信度
        boxes = [line[0] for line in result[0]]
        texts = [
            (
                line[1][0]
                if isinstance(line[1], (list, tuple)) and len(line[1]) > 0
                else ""
            )
            for line in result[0]
        ]
        scores = [
            (
                float(line[1][1])
                if isinstance(line[1], (list, tuple)) and len(line[1]) > 1
                else 0.0
            )
            for line in result[0]
        ]
        # 保存可视化结果
        if output_path:
            output_image = draw_ocr(
                image, boxes, texts, scores, font_path="simfang.ttf"
            )
            cv2.imwrite(output_path, output_image)
            logger.info(f"可视化结果已保存至: {output_path}")
        else:
            logger.info("未指定输出路径，跳过保存可视化结果。")
