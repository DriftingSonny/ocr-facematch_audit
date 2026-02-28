import cv2
import numpy as np
import onnxruntime
import os
import logging

# 使用 main.py 中配置的同一个 logger
logger = logging.getLogger("ai_jihe_server")

from sklearn.metrics.pairwise import cosine_similarity


def l2_norm(x):
    """L2归一化"""
    output = x / np.linalg.norm(x)
    return output


def get_test_transform(image):
    """图像预处理:归一化和转置"""
    image = np.array(image).astype(np.float32) / 255.0

    # 标准化处理
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32)

    image = (image - mean) / std

    # 转置轴使其符合(CHW)格式
    image = np.transpose(image, (2, 0, 1))
    return image


def toSquare(x1, y1, x2, y2):
    """将矩形转换为正方形"""
    x_dist = abs(x2 - x1)
    y_dist = abs(y2 - y1)
    if x_dist < y_dist:
        half_diff = int((y_dist - x_dist) / 2)
        if x2 > x1:
            x2 = x2 + half_diff
            x1 = x1 - half_diff
        else:
            x1 = x1 + half_diff
            x2 = x2 - half_diff
    else:
        half_diff = int((x_dist - y_dist) / 2)
        if y2 > y1:
            y2 = y2 + half_diff
            y1 = y1 - half_diff
        else:
            y1 = y1 + half_diff
            y2 = y2 - half_diff
    return x1, y1, x2, y2


def distance2bbox(points, distance, max_shape=None):
    """距离转换为边界框"""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = np.clip(x1, 0, max_shape[1])
        y1 = np.clip(y1, 0, max_shape[0])
        x2 = np.clip(x2, 0, max_shape[1])
        y2 = np.clip(y2, 0, max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points, distance, max_shape=None):
    """距离转换为关键点"""
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        if max_shape is not None:
            px = np.clip(px, 0, max_shape[1])
            py = np.clip(py, 0, max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


class SCRFD:
    """SCRFD人脸检测模型"""

    def __init__(self, model_file=None, devices="CPU", session=None):
        self.model_file = model_file
        self.session = session
        self.taskname = "detection"
        self.batched = False
        if self.session is None:
            assert self.model_file is not None
            # 获取当前文件的绝对路径
            current_dir = os.path.dirname(os.path.abspath(__file__))
            # 构建模型文件的绝对路径 - 使用 models 目录
            self.model_file = os.path.join(current_dir, "models", model_file)
            assert os.path.exists(self.model_file), f"模型文件不存在: {self.model_file}"
            self.session = onnxruntime.InferenceSession(self.model_file, None)
        self.center_cache = {}
        self.nms_thresh = 0.4
        self._init_vars()
        self.prepare(devices)

    def _init_vars(self):
        input_cfg = self.session.get_inputs()[0]
        input_shape = input_cfg.shape
        if isinstance(input_shape[2], str):
            self.input_size = None
        else:
            self.input_size = tuple(input_shape[2:4][::-1])
        input_name = input_cfg.name
        outputs = self.session.get_outputs()
        if len(outputs[0].shape) == 3:
            self.batched = True
        output_names = []
        for o in outputs:
            output_names.append(o.name)
        self.input_name = input_name
        self.output_names = output_names
        self.use_kps = False
        self._num_anchors = 1
        if len(outputs) == 6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif len(outputs) == 9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif len(outputs) == 10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        elif len(outputs) == 15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True

    def prepare(self, devices, **kwargs):
        if devices == "CPU":
            self.session.set_providers(["CPUExecutionProvider"])
        elif devices == "CUDA":
            self.session.set_providers(["CUDAExecutionProvider"])
        nms_thresh = kwargs.get("nms_thresh", None)
        if nms_thresh is not None:
            self.nms_thresh = nms_thresh
        input_size = kwargs.get("input_size", None)
        if input_size is not None:
            if self.input_size is not None:
                print(
                    "warning: det_size is already set in scrfd model, ignore"
                )  # 忽略重复设置
            else:
                self.input_size = input_size

    def forward(self, img, thresh):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(
            img, 1.0 / 128, input_size, (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            if self.batched:
                scores = net_outs[idx][0]
                bbox_preds = net_outs[idx + fmc][0]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2][0] * stride
            else:
                scores = net_outs[idx]
                bbox_preds = net_outs[idx + fmc]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2] * stride

            height = input_height // stride
            width = input_width // stride
            K = height * width
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(
                    np.mgrid[:height, :width][::-1], axis=-1
                ).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self._num_anchors > 1:
                    anchor_centers = np.stack(
                        [anchor_centers] * self._num_anchors, axis=1
                    ).reshape((-1, 2))
                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores >= thresh)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds)
                kpss = kpss.reshape((kpss.shape[0], -1, 2))
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list

    def detect(self, img, thresh=0.5, input_size=None, max_num=0, metric="default"):
        assert input_size is not None or self.input_size is not None
        input_size = self.input_size if input_size is None else input_size

        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self.forward(det_img, thresh)

        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order, :, :]
            kpss = kpss[keep, :, :]
        else:
            kpss = None
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
            img_center = img.shape[0] // 2, img.shape[1] // 2
            offsets = np.vstack(
                [
                    (det[:, 0] + det[:, 2]) / 2 - img_center[1],
                    (det[:, 1] + det[:, 3]) / 2 - img_center[0],
                ]
            )
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
            if metric == "max":
                values = area
            else:
                values = area - offset_dist_squared * 2.0
            bindex = np.argsort(values)[::-1]
            bindex = bindex[0:max_num]
            det = det[bindex, :]
            if kpss is not None:
                kpss = kpss[bindex, :, :]
        return det, kpss

    def nms(self, dets):
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep


class IR101:
    """IR-SE-101人脸识别模型"""

    def __init__(self, model_path, devices="CPU"):
        # 获取当前文件的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 构建模型文件的绝对路径 - 使用 models 目录
        model_path = os.path.join(current_dir, "models", model_path)
        self.session = onnxruntime.InferenceSession(model_path)
        if devices == "CPU":
            self.session.set_providers(["CPUExecutionProvider"])
        elif devices == "CUDA":
            self.session.set_providers(["CUDAExecutionProvider"])

    def face_recognition(self, img):
        """提取人脸特征"""
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = get_test_transform(img)
        img = np.expand_dims(img, axis=0)
        inputs = {self.session.get_inputs()[0].name: img}
        outs = self.session.run(None, inputs)[0]
        outs = l2_norm(outs).squeeze()
        return outs


class FaceMatch:
    """人脸匹配服务类 - 使用DamoFD+IR-101"""

    def __init__(self, devices="CPU"):
        """
        初始化人脸匹配服务

        参数:
            devices: 运行设备,可选'CPU'或'CUDA'
        """
        self.devices = devices
        self.find_face = SCRFD(model_file="DamoFD_34g.onnx", devices=devices)
        self.de_face = IR101("IR_101.onnx", devices=devices)
        logger.info("人脸匹配模型初始化完成，使用检测模型：DamoFD，识别模型：IR-101")

    def match(self, img1_bytes, img2_bytes):
        """
        比较两张人脸图像的相似度(从字节数据)

        参数:
            img1_bytes: 第一张人脸图像的字节数据
            img2_bytes: 第二张人脸图像的字节数据

        返回:
            人脸相似度得分 (0-1之间)
        """
        # 从字节数据提取特征
        feature1 = self.extract_feature(img1_bytes)
        feature2 = self.extract_feature(img2_bytes)

        if feature1 is None or feature2 is None:
            raise Exception("Face not found")

        # 确保特征是numpy数组并展平为1D向量
        feature1 = np.asarray(feature1).flatten()
        feature2 = np.asarray(feature2).flatten()

        # 计算余弦相似度
        sim = np.dot(feature1, feature2)

        return sim

    def extract_feature(self, image_bytes):
        """
        从字节数据提取人脸特征

        参数:
            image_bytes: 图像的字节数据

        返回:
            人脸特征向量或None(如果未检测到人脸)
        """
        # 解码图像
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise Exception("无法从数据解码图像")

        # 获取人脸的位置
        bboxes, kpss = self.find_face.detect(img, 0.2, input_size=(640, 640))

        # 如果图片中存在人脸
        if len(bboxes) != 0:
            # 拿取置信度最高的人脸
            x1, y1, x2, y2, score = bboxes[0].astype(np.int32)
            # 将定位符修成正方形,适配后面的模型
            x1, y1, x2, y2 = toSquare(x1, y1, x2, y2)

            # 检查并约束坐标范围,确保在图像边界内
            img_height, img_width = img.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_width, x2)
            y2 = min(img_height, y2)

            # 确保裁剪区域有效
            if x2 > x1 and y2 > y1:
                # 图片裁剪
                best_face_img = img[y1:y2, x1:x2]
                # 图片缩放
                best_face_img_resize = cv2.resize(best_face_img, (112, 112))
                # 获取人脸特征
                feature = self.de_face.face_recognition(best_face_img_resize)
                return feature
            else:
                # 如果裁剪区域无效,返回None
                return None
        else:
            return None
