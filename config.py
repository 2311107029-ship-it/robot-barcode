"""
config.py - Konfigurasi terpusat Robot Pencari Loker (Raspberry Pi 3, mode BCM).

Semua nilai yang mungkin perlu Anda ubah ada di file ini. Modul lain membaca
nilai-nilai ini saat program berjalan (bukan saat import), sehingga mudah
dituning tanpa menyentuh logika program.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# =============================================================================
# 1. MODEL AI (YOLOv11)
# =============================================================================
# Backend inferensi:
#   "auto"        -> pakai Ultralytics jika terpasang (OS 64-bit); kalau tidak,
#                    otomatis pakai OpenCV DNN + ONNX
#   "ultralytics" -> Ultralytics + PyTorch (best.pt / NCNN). Hanya OS 64-bit.
#   "opencv_dnn"  -> OpenCV DNN + ONNX, TANPA PyTorch. Untuk Raspberry Pi OS 32-bit.
INFERENCE_BACKEND = "auto"

# --- Backend "ultralytics" ---------------------------------------------------
# Model utama (PyTorch). File ini sudah disertakan di folder models/.
MODEL_PATH = BASE_DIR / "models" / "best.pt"

# Hasil ekspor NCNN (opsional, jauh lebih ringan untuk CPU ARM Raspberry Pi 3).
# Dibuat dengan:  yolo export model=models/best.pt format=ncnn imgsz=320
NCNN_MODEL_DIR = BASE_DIR / "models" / "best_ncnn_model"

# True  -> pakai folder NCNN jika ada, kalau tidak ada otomatis pakai best.pt
# False -> selalu pakai best.pt
PREFER_NCNN = True

# --- Backend "opencv_dnn" ----------------------------------------------------
# Hasil ekspor ONNX (dibuat di PC):
#   yolo export model=models/best.pt format=onnx imgsz=320 opset=12
ONNX_MODEL_PATH = BASE_DIR / "models" / "best.onnx"

YOLO_IMGSZ = 320          # ukuran inferensi (harus sama dengan imgsz saat ekspor NCNN/ONNX)
YOLO_CONF = 0.50          # ambang kepercayaan minimum deteksi (0.0 - 1.0)
YOLO_IOU = 0.45           # ambang IoU untuk NMS
YOLO_MAX_DET = 5          # jumlah deteksi maksimum per frame
YOLO_DEVICE = "cpu"       # Raspberry Pi 3 tidak punya GPU CUDA

# -----------------------------------------------------------------------------
# Nama label (class) hasil training. Harus SAMA dengan nama class di model.
# Model yang disertakan memiliki 2 class: "loker 1" (id 0) dan "loker 2" (id 1).
# Pencocokan tidak sensitif huruf besar/kecil, dan "_" / "-" dianggap spasi,
# jadi "Loker_1" tetap cocok dengan "loker 1".
# Jika Anda melatih ulang model dengan nama class lain, cukup ubah di sini.
# -----------------------------------------------------------------------------
LABEL_LOKER_1 = "loker 1"
LABEL_LOKER_2 = "loker 2"

# Nama class untuk backend "opencv_dnn" (OpenCV tidak bisa membaca nama class dari
# file ONNX). URUTAN = class id: id 0 = "loker 1", id 1 = "loker 2" (sesuai best.pt).
ONNX_CLASS_NAMES = [LABEL_LOKER_1, LABEL_LOKER_2]

# Menu terminal: tombol yang diketik -> label target.
LOKER_MENU = {
    "1": LABEL_LOKER_1,
    "2": LABEL_LOKER_2,
}

# =============================================================================
# 2. KAMERA (USB Webcam)
# =============================================================================
CAMERA_INDEX = 0
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240
CAMERA_FPS = 15
CAMERA_FOURCC = "MJPG"        # MJPG menghemat bandwidth USB & CPU di Pi 3. "" = default driver
CAMERA_STARTUP_TIMEOUT_S = 5.0  # batas waktu menunggu frame pertama
CAMERA_READ_TIMEOUT_S = 2.0     # batas waktu menunggu frame baru saat navigasi

# =============================================================================
# 3. PIN GPIO (mode BCM)
# =============================================================================
# Driver motor: 2 modul dual H-bridge mini (tipe MX1508 / sejenis) yang TIDAK
# punya pin ENA/ENB. Setiap motor dikendalikan oleh 2 pin IN, dan PWM diberikan
# langsung ke pin IN tersebut:
#   maju   : IN_a = PWM, IN_b = LOW
#   mundur : IN_a = LOW, IN_b = PWM
#   berhenti: keduanya LOW
# IN1/IN2 -> terminal MOTOR-A (kiri), IN3/IN4 -> terminal MOTOR-B (kanan).

# Modul 1 - depan (motor depan kiri & kanan)
FRONT_DRIVER = {
    "IN1": 5,   # motor depan kiri
    "IN2": 6,   # motor depan kiri
    "IN3": 16,  # motor depan kanan
    "IN4": 20,  # motor depan kanan
}

# Modul 2 - belakang (motor belakang kiri & kanan)
REAR_DRIVER = {
    "IN1": 17,  # motor belakang kiri
    "IN2": 27,  # motor belakang kiri
    "IN3": 22,  # motor belakang kanan
    "IN4": 23,  # motor belakang kanan
}

# Balik arah putar per motor jika kabel motor terpasang terbalik
# (True = arah dibalik). Uji dengan:  python src/hardware_test.py motors
MOTOR_INVERT = {
    "front_left": False,
    "front_right": False,
    "rear_left": False,
    "rear_right": False,
}

PWM_FREQUENCY_HZ = 1000   # PWM software RPi.GPIO pada ke-8 pin IN (yang tidak aktif duty-nya 0)

# Sensor line follower 1-channel
LINE_SENSOR_PIN = 24            # pin DO (digital output)

# Level logika saat garis TERDETEKSI:
#   1 = HIGH saat garis terdeteksi (default)
#   0 = LOW saat garis terdeteksi (sebagian modul bersifat active-low)
LINE_DETECTED_STATE = 1

# Pull resistor internal Pi untuk pin sensor: "OFF", "UP", atau "DOWN".
# Kebanyakan modul sudah punya pull-up/driver sendiri -> "OFF".
LINE_SENSOR_PULL = "OFF"

LINE_POLL_INTERVAL_S = 0.005    # interval polling thread pengaman garis (5 ms)
LINE_DEBOUNCE_SAMPLES = 1       # 1 = berhenti seketika. Naikkan (mis. 3) jika sensor noisy

# =============================================================================
# 4. KECEPATAN MOTOR (duty cycle PWM, 0 - 100)
# =============================================================================
FORWARD_SPEED = 60    # maju menghampiri loker
TURN_SPEED = 55       # berbelok / menyelaraskan posisi (putar di tempat)
SCAN_SPEED = 50       # berputar pelan saat mencari loker
BACKUP_SPEED = 45     # mundur saat robot start di atas garis (lihat bagian 5)

# =============================================================================
# 5. PARAMETER NAVIGASI (visual servoing)
# =============================================================================
# Toleransi horizontal (piksel) antara center_x objek dan tengah frame.
# Di dalam toleransi = dianggap sejajar -> robot maju.
CENTER_TOLERANCE_PX = 25

# Berbelok dilakukan per "pulsa" lalu berhenti sejenak agar frame berikutnya
# tidak blur dan inferensi lambat Pi 3 tidak membuat robot kebablasan.
# Durasi pulsa membesar sebanding dengan besarnya error posisi.
TURN_PULSE_MIN_S = 0.05
TURN_PULSE_MAX_S = 0.25

SCAN_DIRECTION = "left"   # arah putar awal saat mencari: "left" atau "right"
SCAN_PULSE_S = 0.15       # lama putar per langkah scanning

# Maju per pulsa lalu cek ulang kamera. Isi 0 untuk maju terus-menerus
# (lebih cepat, tetapi robot "buta" selama satu siklus inferensi).
FORWARD_PULSE_S = 0.5

SETTLE_TIME_S = 0.12      # jeda setelah berhenti sebelum mengambil frame baru

# Jumlah frame berturut-turut target tidak terlihat sebelum robot kembali
# ke mode scanning (selama itu robot berhenti dan melihat ulang).
TARGET_LOST_FRAMES = 3

# Batas waktu satu perintah navigasi (detik). 0 = tanpa batas (robot terus
# mencari sampai target & garis ditemukan, sesuai spesifikasi).
NAVIGATION_TIMEOUT_S = 0

# Jika robot MASIH berada di atas garis saat perintah baru diberikan (mis. baru
# saja tiba di loker sebelumnya), robot mundur dulu sampai sensor bebas garis.
START_ON_LINE_BACKUP_MAX_S = 2.0    # batas waktu mundur; jika masih di garis -> batal
START_ON_LINE_EXTRA_BACKUP_S = 0.3  # mundur sedikit lagi setelah sensor bebas

# =============================================================================
# 6. LOGGING
# =============================================================================
LOG_LEVEL = "INFO"        # "DEBUG" untuk melihat error & confidence tiap frame


def validate():
    """Periksa konfigurasi dasar. Mengembalikan daftar pesan masalah (kosong = OK)."""
    problems = []

    pins = {}
    for group_name, group in (("FRONT_DRIVER", FRONT_DRIVER), ("REAR_DRIVER", REAR_DRIVER)):
        for key in ("IN1", "IN2", "IN3", "IN4"):
            if key not in group:
                problems.append(f"{group_name} tidak memiliki pin '{key}'")
                continue
            pins.setdefault(group[key], []).append(f"{group_name}.{key}")
    pins.setdefault(LINE_SENSOR_PIN, []).append("LINE_SENSOR_PIN")

    for pin, users in pins.items():
        if len(users) > 1:
            problems.append(f"GPIO {pin} dipakai ganda: {', '.join(users)}")

    for name in ("FORWARD_SPEED", "TURN_SPEED", "SCAN_SPEED", "BACKUP_SPEED"):
        value = globals()[name]
        if not 0 <= value <= 100:
            problems.append(f"{name}={value} harus di antara 0 dan 100")

    if LINE_DETECTED_STATE not in (0, 1):
        problems.append("LINE_DETECTED_STATE harus 0 atau 1")
    if LINE_SENSOR_PULL not in ("OFF", "UP", "DOWN"):
        problems.append("LINE_SENSOR_PULL harus 'OFF', 'UP', atau 'DOWN'")
    if INFERENCE_BACKEND not in ("auto", "ultralytics", "opencv_dnn"):
        problems.append("INFERENCE_BACKEND harus 'auto', 'ultralytics', atau 'opencv_dnn'")
    if len(ONNX_CLASS_NAMES) < 1:
        problems.append("ONNX_CLASS_NAMES kosong")
    if YOLO_IMGSZ % 32 != 0:
        problems.append("YOLO_IMGSZ harus kelipatan 32")
    if SCAN_DIRECTION not in ("left", "right"):
        problems.append("SCAN_DIRECTION harus 'left' atau 'right'")
    if LINE_DEBOUNCE_SAMPLES < 1:
        problems.append("LINE_DEBOUNCE_SAMPLES minimal 1")
    if not LOKER_MENU:
        problems.append("LOKER_MENU kosong")

    return problems
