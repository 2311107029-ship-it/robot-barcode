"""
vision.py - Deteksi loker dengan YOLOv11.

Dua backend inferensi (dipilih lewat config.INFERENCE_BACKEND):

  "ultralytics" : library Ultralytics (butuh PyTorch). Hanya untuk OS 64-bit.
                  Memakai models/best.pt atau hasil ekspor NCNN.
  "opencv_dnn"  : OpenCV DNN + model ONNX (models/best.onnx). TANPA PyTorch,
                  sehingga bisa dipakai di Raspberry Pi OS 32-bit (armv7l).
  "auto"        : coba "ultralytics"; jika tidak terpasang -> "opencv_dnn".

Modul ini meng-import ultralytics hanya saat backend-nya dipakai, sehingga
backend OpenCV DNN dan modul lain bisa dipakai tanpa library berat itu.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

import config

log = logging.getLogger("vision")


def normalize_label(text) -> str:
    """'Loker_1', 'LOKER  1', 'loker-1' -> 'loker 1'."""
    return " ".join(re.sub(r"[_\-]+", " ", str(text)).lower().split())


@dataclass(frozen=True)
class Detection:
    label: str
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


# =============================================================================
# Fungsi bantu untuk backend OpenCV DNN (murni NumPy/OpenCV, mudah diuji)
# =============================================================================
def letterbox(frame: np.ndarray, size: int, color: int = 114) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Ubah frame menjadi persegi size x size dengan menjaga rasio (sama seperti
    preprocessing Ultralytics). Mengembalikan (gambar, rasio, (pad_kiri, pad_atas)).
    """
    import cv2

    h, w = frame.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = frame if (new_w, new_h) == (w, h) else cv2.resize(
        frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw, dh = (size - new_w) / 2.0, (size - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(color, color, color))
    return padded, ratio, (left, top)


def expected_anchor_count(size: int) -> int:
    """Jumlah prediksi YOLO untuk input persegi `size` (stride 8, 16, 32)."""
    return sum((size // stride) ** 2 for stride in (8, 16, 32))


def decode_detections(
    output: np.ndarray,
    num_classes: int,
    conf_thres: float,
    iou_thres: float,
    ratio: float,
    pad: Tuple[int, int],
    frame_w: int,
    frame_h: int,
    max_det: int,
) -> List[Tuple[float, float, float, float, float, int]]:
    """
    Terjemahkan keluaran mentah ONNX YOLOv8/YOLO11 detect menjadi daftar
    (x1, y1, x2, y2, confidence, class_id) dalam koordinat FRAME ASLI.

    Format keluaran: (1, 4+nc, N) dengan baris 0-3 = cx, cy, w, h (piksel pada
    gambar letterbox) dan baris 4.. = skor tiap class (sudah sigmoid).
    Layout (1, N, 4+nc) juga diterima.
    """
    import cv2

    preds = np.squeeze(np.asarray(output))
    rows = 4 + num_classes
    if preds.ndim != 2:
        raise ValueError(f"Bentuk keluaran model tidak dikenal: {np.asarray(output).shape}")
    if preds.shape[0] == rows:
        preds = preds.T
    elif preds.shape[1] != rows:
        raise ValueError(
            f"Bentuk keluaran {np.asarray(output).shape} tidak cocok dengan {num_classes} class "
            f"(diharapkan salah satu sisi = {rows}). Periksa ONNX_CLASS_NAMES di config.py.")

    scores = preds[:, 4:]
    class_ids = scores.argmax(axis=1)
    confs = scores[np.arange(len(scores)), class_ids]
    keep = confs >= conf_thres
    preds, class_ids, confs = preds[keep], class_ids[keep], confs[keep]
    if len(preds) == 0:
        return []

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - w / 2.0 - pad[0]) / ratio, 0, frame_w)
    y1 = np.clip((cy - h / 2.0 - pad[1]) / ratio, 0, frame_h)
    x2 = np.clip((cx + w / 2.0 - pad[0]) / ratio, 0, frame_w)
    y2 = np.clip((cy + h / 2.0 - pad[1]) / ratio, 0, frame_h)

    results = []
    for cls in np.unique(class_ids):          # NMS per class, seperti Ultralytics
        idx = np.where(class_ids == cls)[0]
        boxes = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                 for i in idx]
        kept = cv2.dnn.NMSBoxes(boxes, [float(confs[i]) for i in idx],
                                float(conf_thres), float(iou_thres))
        for k in np.array(kept).flatten():
            i = idx[int(k)]
            results.append((float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                            float(confs[i]), int(cls)))

    results.sort(key=lambda r: r[4], reverse=True)
    return results[:max_det]


# =============================================================================
# Backend 1: Ultralytics (OS 64-bit, butuh PyTorch)
# =============================================================================
class _UltralyticsBackend:
    name = "ultralytics"

    def __init__(self, model_path=None):
        model_path = self._choose_model_path(model_path)
        log.info("Memuat model YOLO (ultralytics): %s", model_path)

        from ultralytics import YOLO  # import berat; ImportError jika tidak ada PyTorch

        self._model = YOLO(str(model_path), task="detect")
        self._predict(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8))

        names = self._model.names
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        self.names = {int(k): str(v) for k, v in names.items()}

    @staticmethod
    def _choose_model_path(model_path):
        if model_path is not None:
            return model_path
        if config.PREFER_NCNN and config.NCNN_MODEL_DIR.is_dir():
            return config.NCNN_MODEL_DIR
        if config.PREFER_NCNN:
            log.warning("Folder NCNN %s tidak ditemukan, memakai best.pt (lebih lambat). "
                        "Lihat README untuk cara ekspor NCNN.", config.NCNN_MODEL_DIR)
        if not config.MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model tidak ditemukan: {config.MODEL_PATH}")
        return config.MODEL_PATH

    def _predict(self, frame):
        return self._model.predict(
            frame,
            imgsz=config.YOLO_IMGSZ,
            conf=config.YOLO_CONF,
            iou=config.YOLO_IOU,
            max_det=config.YOLO_MAX_DET,
            device=config.YOLO_DEVICE,
            verbose=False,
        )

    def infer(self, frame) -> List[Detection]:
        results = self._predict(frame)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        return [
            Detection(
                label=self.names.get(int(c), str(c)),
                class_id=int(c),
                confidence=float(p),
                x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3]),
            )
            for b, p, c in zip(xyxy, conf, cls)
        ]


# =============================================================================
# Backend 2: OpenCV DNN + ONNX (tanpa PyTorch; cocok untuk OS 32-bit)
# =============================================================================
class _OpenCvDnnBackend:
    name = "opencv_dnn"

    def __init__(self):
        import cv2

        path = config.ONNX_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(
                f"Model ONNX tidak ditemukan: {path}\n"
                "Ekspor di PC/laptop (yang bisa memasang ultralytics), lalu salin ke Pi:\n"
                f"  yolo export model=models/best.pt format=onnx imgsz={config.YOLO_IMGSZ} opset=12\n"
                "Hasilnya models/best.onnx.")
        log.info("Memuat model ONNX (OpenCV DNN %s): %s", cv2.__version__, path)

        self._cv2 = cv2
        self._net = cv2.dnn.readNetFromONNX(str(path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # ONNX hasil ekspor tidak bisa dibaca namanya oleh OpenCV -> dari config.
        self.names = dict(enumerate(str(n) for n in config.ONNX_CLASS_NAMES))
        self._checked_shape = False
        self._forward(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8))

    def _forward(self, frame):
        cv2 = self._cv2
        size = config.YOLO_IMGSZ
        padded, ratio, pad = letterbox(frame, size)
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (size, size), swapRB=True, crop=False)
        self._net.setInput(blob)
        output = self._net.forward()
        if isinstance(output, (list, tuple)):
            output = output[0]

        if not self._checked_shape:
            anchors = max(np.squeeze(output).shape)
            expected = expected_anchor_count(size)
            if anchors != expected:
                raise ValueError(
                    f"Keluaran ONNX punya {anchors} prediksi, padahal YOLO_IMGSZ={size} "
                    f"seharusnya {expected}. Ekspor ulang ONNX dengan imgsz={size} "
                    "atau samakan YOLO_IMGSZ dengan imgsz ekspor.")
            self._checked_shape = True
        return output, ratio, pad

    def infer(self, frame) -> List[Detection]:
        output, ratio, pad = self._forward(frame)
        h, w = frame.shape[:2]
        rows = decode_detections(output, len(self.names), config.YOLO_CONF, config.YOLO_IOU,
                                 ratio, pad, w, h, config.YOLO_MAX_DET)
        return [
            Detection(label=self.names.get(cls, str(cls)), class_id=cls, confidence=conf,
                      x1=x1, y1=y1, x2=x2, y2=y2)
            for (x1, y1, x2, y2, conf, cls) in rows
        ]


# =============================================================================
# Antarmuka yang dipakai bagian lain program
# =============================================================================
class Vision:
    def __init__(self, model_path=None):
        self._backend = self._create_backend(model_path)
        self.backend_name = self._backend.name
        self.names = self._backend.names
        self._name_to_id = {normalize_label(v): k for k, v in self.names.items()}
        log.info("Backend inferensi: %s | class: %s", self.backend_name, self.names)

    @staticmethod
    def _create_backend(model_path):
        choice = config.INFERENCE_BACKEND

        if choice in ("auto", "ultralytics"):
            try:
                return _UltralyticsBackend(model_path)
            except ImportError as exc:
                if choice == "ultralytics":
                    raise RuntimeError(
                        "Backend 'ultralytics' dipilih, tetapi ultralytics/PyTorch tidak bisa "
                        "dimuat (PyTorch tidak tersedia untuk OS 32-bit). Pakai "
                        "INFERENCE_BACKEND = 'opencv_dnn' atau 'auto'.") from exc
                log.warning("ultralytics/PyTorch tidak tersedia (%s) -> memakai OpenCV DNN + ONNX", exc)

        return _OpenCvDnnBackend()

    # --------------------------------------------------------------- label
    def resolve_class_id(self, label) -> int:
        key = normalize_label(label)
        if key not in self._name_to_id:
            raise ValueError(
                f"Label '{label}' tidak ada di model. Class yang tersedia: "
                f"{list(self.names.values())}. Sesuaikan LABEL_LOKER_* "
                "(dan ONNX_CLASS_NAMES) di config.py.")
        return self._name_to_id[key]

    # ------------------------------------------------------------- deteksi
    def detect(self, frame) -> List[Detection]:
        return self._backend.infer(frame)

    def find_target(self, frame, target_label) -> Optional[Detection]:
        """Deteksi dengan confidence tertinggi untuk class target (None jika tidak ada)."""
        class_id = self.resolve_class_id(target_label)
        candidates = [d for d in self.detect(frame) if d.class_id == class_id]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.confidence)
