"""
Tes backend inferensi OpenCV DNN (untuk Raspberry Pi OS 32-bit, tanpa PyTorch).

Yang diuji: letterbox, dekode keluaran YOLO -> koordinat frame asli, NMS, pemilihan
backend, dan satu tes integrasi memakai model ONNX SINTETIS (grafik kecil yang
menghasilkan keluaran berformat YOLO11) lewat cv2.dnn.

PENTING: ini TIDAK menguji model best.onnx yang sebenarnya. Kompatibilitas OpenCV di
Pi Anda dengan model YOLO11 harus diuji langsung:  python src/hardware_test.py vision

Jalankan dari root proyek:  python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("ROBOT_MOCK_GPIO", "1")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

import config
from src import vision
from src.vision import Vision, decode_detections, expected_anchor_count, letterbox

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    HAVE_ONNX = True
except ImportError:  # pragma: no cover
    HAVE_ONNX = False

try:
    import ultralytics  # noqa: F401
    HAVE_ULTRALYTICS = True
except ImportError:
    HAVE_ULTRALYTICS = False


def make_preds(boxes, nc=2, n=2100):
    """boxes: [(cx, cy, w, h, class_id, conf), ...] dalam koordinat letterbox -> array (4+nc, n)."""
    preds = np.zeros((4 + nc, n), dtype=np.float32)
    for i, (cx, cy, w, h, cls, conf) in enumerate(boxes):
        preds[0:4, i] = [cx, cy, w, h]
        preds[4 + cls, i] = conf
    return preds


def write_fake_yolo_onnx(path, preds, size=320):
    """ONNX sintetis: input (1,3,size,size) -> output tetap (1, 4+nc, N) = preds."""
    out = preds.astype(np.float32)[None]
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["m"], keepdims=1),
        helper.make_node("Reshape", ["m", "shp"], ["m3"]),
        helper.make_node("Mul", ["m3", "zero"], ["z"]),
        helper.make_node("Add", ["const_out", "z"], ["output0"]),
    ]
    inits = [
        numpy_helper.from_array(out, "const_out"),
        numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), "shp"),
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), "zero"),
    ]
    graph = helper.make_graph(
        nodes, "fake_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(out.shape))],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 7
    onnx.save(model, str(path))


class LetterboxTest(unittest.TestCase):
    def test_320x240_ke_320(self):
        img, ratio, pad = letterbox(np.zeros((240, 320, 3), np.uint8), 320)
        self.assertEqual(img.shape, (320, 320, 3))
        self.assertEqual(ratio, 1.0)
        self.assertEqual(pad, (0, 40))
        self.assertEqual(int(img[0, 0, 0]), 114)          # area padding abu-abu 114

    def test_640x480_diperkecil(self):
        img, ratio, pad = letterbox(np.zeros((480, 640, 3), np.uint8), 320)
        self.assertEqual(img.shape, (320, 320, 3))
        self.assertAlmostEqual(ratio, 0.5)
        self.assertEqual(pad, (0, 40))

    def test_anchor_count(self):
        self.assertEqual(expected_anchor_count(320), 2100)
        self.assertEqual(expected_anchor_count(640), 8400)


class DecodeTest(unittest.TestCase):
    def decode(self, preds, frame_w=320, frame_h=240, ratio=1.0, pad=(0, 40), conf=0.5, iou=0.45):
        return decode_detections(preds[None], 2, conf, iou, ratio, pad, frame_w, frame_h, 5)

    def test_koordinat_kembali_ke_frame_asli(self):
        # pusat (160,120) di letterbox, pad atas 40 -> pusat frame (160, 80)
        rows = self.decode(make_preds([(160, 120, 60, 100, 1, 0.9)]))
        self.assertEqual(len(rows), 1)
        x1, y1, x2, y2, conf, cls = rows[0]
        self.assertEqual(cls, 1)
        self.assertAlmostEqual(conf, 0.9, places=5)
        self.assertAlmostEqual(x1, 130); self.assertAlmostEqual(x2, 190)
        self.assertAlmostEqual(y1, 30);  self.assertAlmostEqual(y2, 130)

    def test_frame_640x480_dengan_rasio_setengah(self):
        # Objek di pusat frame 640x480 (320,240) -> letterbox (160, 120+40=160)
        rows = decode_detections(make_preds([(160, 160, 40, 60, 0, 0.8)])[None], 2, 0.5, 0.45,
                                 0.5, (0, 40), 640, 480, 5)
        x1, y1, x2, y2, _, cls = rows[0]
        self.assertEqual(cls, 0)
        self.assertAlmostEqual((x1 + x2) / 2, 320)
        self.assertAlmostEqual((y1 + y2) / 2, 240)

    def test_di_bawah_threshold_dibuang(self):
        self.assertEqual(self.decode(make_preds([(160, 120, 60, 100, 1, 0.3)])), [])

    def test_nms_duplikat_satu_class(self):
        rows = self.decode(make_preds([(160, 120, 60, 100, 0, 0.9), (162, 121, 60, 100, 0, 0.7)]))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][4], 0.9, places=5)

    def test_beda_class_yang_tumpang_tindih_tetap_dua(self):
        rows = self.decode(make_preds([(160, 120, 60, 100, 0, 0.9), (162, 121, 60, 100, 1, 0.8)]))
        self.assertEqual(sorted(r[5] for r in rows), [0, 1])

    def test_urut_confidence_dan_max_det(self):
        boxes = [(40 + 50 * i, 120, 30, 60, 0, 0.6 + 0.05 * i) for i in range(6)]
        rows = self.decode(make_preds(boxes))
        self.assertEqual(len(rows), 5)                    # max_det = 5
        confs = [r[4] for r in rows]
        self.assertEqual(confs, sorted(confs, reverse=True))

    def test_layout_n_by_6_diterima(self):
        preds = make_preds([(160, 120, 60, 100, 1, 0.9)]).T      # (N, 6)
        rows = decode_detections(preds[None], 2, 0.5, 0.45, 1.0, (0, 40), 320, 240, 5)
        self.assertEqual(len(rows), 1)

    def test_bentuk_salah_menimbulkan_error(self):
        with self.assertRaises(ValueError):
            decode_detections(np.zeros((1, 9, 2100), np.float32), 2, 0.5, 0.45,
                              1.0, (0, 0), 320, 240, 5)

    def test_kotak_di_clip_ke_frame(self):
        rows = self.decode(make_preds([(10, 60, 80, 80, 0, 0.9)]))
        self.assertGreaterEqual(rows[0][0], 0)


class BackendSelectionTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: getattr(config, k) for k in dir(config) if k.isupper()}

    def tearDown(self):
        for key, value in self._saved.items():
            setattr(config, key, value)

    def test_onnx_tidak_ada_pesan_jelas(self):
        config.INFERENCE_BACKEND = "opencv_dnn"
        config.ONNX_MODEL_PATH = Path("/tidak/ada/best.onnx")
        with self.assertRaises(FileNotFoundError) as ctx:
            Vision()
        self.assertIn("yolo export", str(ctx.exception))

    @unittest.skipIf(HAVE_ULTRALYTICS, "ultralytics terpasang di mesin ini")
    def test_ultralytics_eksplisit_tanpa_pytorch_error_jelas(self):
        config.INFERENCE_BACKEND = "ultralytics"
        with self.assertRaises(RuntimeError) as ctx:
            Vision()
        self.assertIn("32-bit", str(ctx.exception))

    @unittest.skipUnless(HAVE_ONNX, "paket onnx tidak terpasang")
    @unittest.skipIf(HAVE_ULTRALYTICS, "ultralytics terpasang: 'auto' akan memilihnya")
    def test_auto_fallback_ke_opencv_dnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.onnx"
            write_fake_yolo_onnx(path, make_preds([(160, 120, 60, 100, 1, 0.92)]))
            config.INFERENCE_BACKEND = "auto"
            config.ONNX_MODEL_PATH = path
            self.assertEqual(Vision().backend_name, "opencv_dnn")


@unittest.skipUnless(HAVE_ONNX, "paket onnx tidak terpasang (pip install onnx)")
class OpenCvDnnIntegrationTest(unittest.TestCase):
    """Alur penuh Vision -> cv2.dnn -> dekode, dengan ONNX sintetis."""

    def setUp(self):
        self._saved = {k: getattr(config, k) for k in dir(config) if k.isupper()}
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "best.onnx"
        config.INFERENCE_BACKEND = "opencv_dnn"
        config.ONNX_MODEL_PATH = self.path
        config.YOLO_IMGSZ = 320
        config.YOLO_CONF = 0.5
        config.ONNX_CLASS_NAMES = ["loker 1", "loker 2"]

    def tearDown(self):
        self._tmp.cleanup()
        for key, value in self._saved.items():
            setattr(config, key, value)

    def test_find_target_memilih_class_yang_benar(self):
        write_fake_yolo_onnx(self.path, make_preds([(160, 120, 60, 100, 1, 0.92)]))
        v = Vision()
        frame = np.zeros((240, 320, 3), np.uint8)

        d = v.find_target(frame, "Loker_2")               # normalisasi label
        self.assertIsNotNone(d)
        self.assertEqual(d.label, "loker 2")
        self.assertAlmostEqual(d.center_x, 160, delta=0.5)
        self.assertAlmostEqual(d.center_y, 80, delta=0.5)  # (120 - pad atas 40)
        self.assertIsNone(v.find_target(frame, "loker 1"))  # class lain tidak ada

    def test_target_di_kiri_menghasilkan_center_x_kecil(self):
        write_fake_yolo_onnx(self.path, make_preds([(50, 120, 40, 90, 0, 0.85)]))
        d = Vision().find_target(np.zeros((240, 320, 3), np.uint8), "loker 1")
        self.assertLess(d.center_x, 160 - config.CENTER_TOLERANCE_PX)

    def test_imgsz_tidak_cocok_error_jelas(self):
        write_fake_yolo_onnx(self.path, make_preds([(160, 120, 60, 100, 1, 0.92)]))  # N = 2100
        config.YOLO_IMGSZ = 416                           # seharusnya N = 3549
        with self.assertRaises(ValueError) as ctx:
            Vision()
        self.assertIn("imgsz", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
