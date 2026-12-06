#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deteksi Jalur pada Video Jalan (dashcam)
========================================
Membagi jalan di depan kendaraan menjadi jalur-jalur, lalu menggambarnya dengan warna
berbeda dan menampilkan titik koordinat x,y di setiap garis.

ROI         : 40% bagian bawah frame, selebar frame. Hanya membatasi area pencarian garis.
              Garis ROI disembunyikan secara default (tampilkan dengan --tampil-roi atau tombol r).

Jumlah jalur (otomatis, atau paksa dengan --jalur 2 / --jalur 3):
  2 jalur : | jalur kiri | jalur kanan |
  3 jalur : | bahu | jalur kiri | jalur kanan |

Perbaikan dibanding versi sebelumnya:
  - Marka dicari dari kecerahan yang dinormalisasi terhadap latar sekitar, sehingga tetap
    terdeteksi di area bayangan (ambang kecerahan mutlak dihapus).
  - Warna aspal dipelajari dari jalan tepat di depan mobil. Tanah merah, rumput, dan langit
    tidak lagi dihitung sebagai jalan, sehingga bahu kanan tidak lagi menjadi "jalur kanan".
  - Jalur 3 hanya dipertimbangkan bila garis tengah berada di kiri posisi mobil. Bila garis
    tengah ada di kanan mobil, mobil berada di jalur kiri 2 jalur dan tidak ada bahu di kirinya.
  - Warna jalur hanya diletakkan di atas permukaan jalan, tidak menutupi bahu atau rumput.
  - Bahu dan jalur kanan tetap dideteksi dan dicatat di koordinat, tetapi secara default tidak
    digambar (tombol k atau --tampil-semua untuk menampilkannya).
  - Jeda: tombol p atau spasi (tekan lagi untuk lanjut).

Garis yang dilacak:
  tepi kiri    (biru)    : tepi kiri jalur kiri (2 jalur) / tepi luar bahu (3 jalur)
  garis tengah (kuning)  : pemisah jalur kiri dan jalur kanan (2 jalur) /
                           pemisah bahu dan jalur kiri (3 jalur)
  tepi kanan   (magenta) : tepi kanan jalur kanan (2 jalur) /
                           pemisah jalur kiri dan jalur kanan (3 jalur)

Pemasangan garis:
  Garis tengah dicari lebih dulu dan dipakai sebagai jangkar. Tepi kiri harus berada
  PASANGAN_MIN..PASANGAN_MAX di kiri jangkar, dan tepi kanan di kanan jangkar, sehingga
  garis dari jalur lain tidak ikut terkunci. Saat inisialisasi, garis dipilih yang paling
  dekat ke posisi perkiraan dari lebar jalur atau bahu, dan harus cukup kuat (menerus).

Warna area:
  2 jalur : hijau = jalur kiri, merah = jalur kanan
  3 jalur : kuning = bahu, hijau = jalur kiri, merah = jalur kanan
  Warna hanya diletakkan pada permukaan jalan.

Alur pemrosesan per frame:
  Frame -> ROI -> citra marka ternormalisasi -> filter marka putih/kuning (kontras dua sisi)
        -> Canny (hanya pada area marka) -> HoughLinesP -> segmen dikelompokkan menjadi garis
        -> garis tengah (jangkar) -> tepi kiri dan tepi kanan (dekat perkiraan)
        -> fit kurva (parabola) -> uji kewajaran -> EMA -> Kalman per titik
        -> fallback: lebar jalur/bahu dari sisi lain, prediksi Kalman, lalu dinyatakan hilang
        -> urutan garis dijaga (tidak saling silang)
        -> mask jalan (warna aspal acuan) -> bukti 3 jalur (voting + histeresis)
        -> gambar area, garis, label, titik x,y, dan legenda

Cara pakai:
  python deteksi_jalur_kiri.py
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --save hasil.mp4 --tanpa-tampil
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 40 --durasi 12 --save pesisir.mp4
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --tampil-semua
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --jalur 2 --koordinat koordinat.jsonl
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --tampil-roi
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --kalibrasi --save hasil.mp4
  python deteksi_jalur_kiri.py --source 0                     (webcam)
  python deteksi_jalur_kiri.py --source foto.jpg --save hasil.jpg

Tombol saat jendela tampil:
  q = keluar                  | p atau spasi = pause / lanjut
  d = mode debug (titik kandidat marka)
  c = titik x,y on/off        | r = garis ROI on/off
  k = sembunyikan / tampilkan bahu dan jalur kanan (deteksi tetap berjalan)
  Tombol di kanan atas layar bisa diklik: PAUSE / LANJUT dan SEMBUNYIKAN / TAMPILKAN.
  a = jumlah jalur otomatis   | 2 = paksa 2 jalur | 3 = paksa 3 jalur

Kebutuhan: Python 3, opencv-python, numpy.
"""

import argparse
import json
import threading
import time
from collections import deque

import cv2
import numpy as np

# ============================================================
#   PARAMETER
# ============================================================
LEBAR_PROSES = 640                   # frame diperkecil ke lebar ini sebelum diproses

# --- ROI: 40% bagian bawah frame, selebar frame
ROI_TINGGI = 0.40
ROI_ATAS = 1.0 - ROI_TINGGI          # 0.60 = batas atas ROI (proporsi tinggi frame)

# --- Sumbu acuan dan titik garis
Y_BAWAH = 0.88                       # garis digambar sampai di sini (kap mobil menutupi di bawahnya)
Y_REF = 0.80                         # garis acuan: pemisah kiri/kanan dan lebar dihitung di sini
Y_HORIZON = 0.48                     # perkiraan cakrawala, untuk perspektif lebar
N_TITIK = 9                          # jumlah titik per garis (dari ROI_ATAS ke Y_BAWAH)
Y_LEVELS = np.linspace(ROI_ATAS, Y_BAWAH, N_TITIK)
SKALA_T = 0.30                       # t = (y - Y_REF) / (SKALA_T * tinggi), dipakai saat fitting

# --- Posisi mobil (dasar pemeriksaan jalur 3)
POSISI_MOBIL = 0.50                  # posisi tengah mobil di frame (proporsi lebar). Sesuaikan bila kamera tidak di tengah
MARGIN_MOBIL = 0.02                  # toleransi posisi mobil (proporsi lebar)

# --- Pra-pemrosesan
BLUR_KSIZE = 5
CANNY_LOW, CANNY_HIGH = 50, 150

# --- Marka jalan
#     Marka = garis yang LEBIH TERANG dari KEDUA sisinya (pada jarak MARKA_JARAK_SISI).
#     Kecerahan dinormalisasi terhadap latar sekitar, sehingga marka di bawah bayangan tetap terlihat.
NORM_SIGMA = 0.035                   # sigma latar, proporsi lebar frame (~22 px pada lebar 640)
MARKA_JARAK_SISI = 12                # jarak sisi pembanding (pixel pada lebar 640)
MARKA_KONTRAS = 0.15                 # marka harus >= 15% lebih terang dari kedua sisi (rasio terhadap latar)
MARKA_PUTIH_MIN_V = 60               # batas bawah kecerahan mutlak (hanya membuang derau gelap)
MARKA_KUNING_H = (15, 35)            # rona kuning (skala OpenCV 0-180)
MARKA_KUNING_S = 90
MARKA_KUNING_V = 60
MARKA_DILATE = 7

# --- HoughLinesP
HOUGH_THRESH = 20
HOUGH_MIN_LEN = 15
HOUGH_MAX_GAP = 30
SLOPE_MIN = 0.35                     # |dy/dx| minimum: garis hampir mendatar dibuang
SLOPE_MAX = 40.0                     # |dy/dx| maksimum. Garis yang menuju titik hilang (tengah gambar) memang sangat tegak; tiang disaring oleh arah & posisi

# --- Pengelompokan segmen menjadi garis marka
KELOMPOK_TOL = 0.035                 # segmen berdekatan (proporsi lebar) dianggap satu garis
KELOMPOK_MIN_SPAN = 0.04             # rentang vertikal minimum garis (garis putus-putus ikut terbaca)
KELOMPOK_SPAN_LUAR = 0.10            # rentang minimum garis KUAT (menerus): dipakai untuk inisialisasi
KELOMPOK_TOL_KEMIRING = 0.40         # selisih kemiringan (dx/dy) segmen dengan garis yang dimasuki
GATE_TOL = 0.06                      # kandidat dicocokkan ke garis lama bila selisihnya di bawah ini
JARAK_PINDAH = 0.10                  # garis yang dilacak pindah ke garis kuat yang lebih dekat ke tengah

# --- Pasangan garis (proporsi lebar, diukur di garis acuan)
PASANGAN_MIN = 0.10                  # jarak minimum tepi kiri/kanan dari garis tengah
ZONA_TENGAH = 0.10                   # lebar zona di sekitar tengah gambar tempat garis dipertimbangkan dari kedua sisi
BAHU_RASIO_MAKS = 0.60               # bahu (garis luar) tidak boleh lebih lebar dari 60% jalur mobil
PASANGAN_MAX = 0.60                  # jarak maksimum: garis yang lebih jauh berasal dari jalur lain
INIT_TOL = 0.08                      # saat inisialisasi, kandidat harus dekat posisi perkiraan
TOL_TENGAH_DARI_KIRI = 0.20          # garis tengah yang dicari dari tepi kiri: toleransi lebih longgar

# --- Fit kurva & penghalusan
FIT_MIN_TITIK = 8
FIT_MIN_SPAN = 0.10                  # rentang vertikal minimum (proporsi tinggi) untuk memakai parabola
CURVE_MAX = 0.15                     # kelengkungan maksimum (proporsi lebar)
EMA_ALPHA = 0.40                     # EMA parameter kurva (lebih tinggi = lebih cepat mengikuti garis putus-putus)
WAJAR_TOL = 0.04                     # kurva baru harus dekat kurva lama (proporsi lebar)
RELOCK_FRAMES = 8                    # garis baru yang konsisten selama sekian frame menggantikan yang lama
MAX_HILANG = 60                      # frame tanpa deteksi sebelum garis kiri/tengah dinyatakan hilang
MAX_HILANG_LUAR = 150                # garis tepi kanan dipertahankan lebih lama (sumber bukti 3 jalur)

# --- Kalman filter (per titik level y)
KF_Q_POS = 0.0008
KF_Q_VEL = 0.0001
KF_VEL_DECAY = 0.90
KF_R_DETEKSI = 0.003                 # derau ukur saat garis terdeteksi langsung (proporsi lebar)
KF_R_TURUNAN = 0.012                 # derau ukur saat garis diturunkan dari sisi lain
KF_GATE = 3.0
KF_R_ESTIMASI = 0.020               # derau ukur saat garis diperkirakan dari riwayat (tidak terlihat)
RIWAYAT_FRAMES = 12                 # jumlah frame terlihat yang disimpan untuk memperkirakan garis
PELURUHAN_RIWAYAT = 0.97            # kecepatan perkiraan garis melemah tiap frame tanpa marka
KOREKSI_WIN = 0.02                  # jendela (proporsi tinggi) untuk mengukur selisih marka terhadap kurva per level
KOREKSI_ALPHA = 0.3                 # kecepatan koreksi per level (menangkap tikungan yang tidak tertangkap parabola)

# --- Lebar jalur dan lebar bahu (dipelajari terpisah per mode)
LEBAR_DEFAULT = 0.40                 # tebakan awal lebar jalur (proporsi lebar gambar)
LEBAR_BAHU_DEFAULT = 0.20            # tebakan awal lebar bahu (proporsi lebar gambar)
LEBAR_ALPHA = 0.02                   # kecepatan belajar: kecil agar tidak terpengaruh satu pasangan keliru
LEBAR_WARMUP = 30                    # jumlah pasangan valid sebelum lebar mulai dipelajari
LEBAR_JALUR_RENTANG = (0.15, 0.55)   # rentang wajar lebar jalur
LEBAR_BAHU_RENTANG = (0.10, 0.35)    # rentang wajar lebar bahu
BAHU_MIN = 0.08                     # jarak garis luar bahu dari garis kiri jalur mobil (proporsi lebar)
BAHU_MAX = 0.45                     # jarak maksimum garis luar bahu dari garis kiri jalur mobil
BAHU_STRIP_MIN = 0.05              # lebar minimum bahu aspal (tanpa garis luar), proporsi lebar
ASPAL_KROMA_MAX = 32              # selisih kanal BGR maksimum untuk aspal kelabu (tidak bergantung kecerahan)

# --- Jumlah jalur
VOTE_FRAMES = 120                    # jumlah bukti 3 jalur (hanya frame yang terukur) yang diingat
VOTE_MIN = 15                        # bukti minimal sebelum jumlah jalur boleh berubah
VOTE_NAIK = 0.70                     # pindah ke 3 jalur bila >= 70% bukti terakhir mendukung
VOTE_TURUN = 0.30                    # kembali ke 2 jalur bila <= 30% (histeresis)

# --- Aspal (permukaan jalan)
#     Aspal kelabu punya saturasi rendah. Warna jalan juga dipelajari dari aspal tepat di depan
#     mobil (lihat referensi_aspal), sehingga jalan yang sedikit berwarna tetap dikenali.
JALAN_S_MAX = 55                     # saturasi maksimum aspal kelabu; tanah merah dan kerikil di atas ini
JALAN_H_TOL = 12                     # toleransi hue terhadap warna jalan acuan (hanya bila jalan berwarna)
JALAN_S_TOL = 40                     # toleransi saturasi terhadap warna jalan acuan (hanya bila jalan berwarna)
JALAN_V_MIN = 40
RUMPUT_H = (28, 95)                 # rona hijau rumput (skala OpenCV 0-180)
RUMPUT_S = 45                       # saturasi minimum rumput (aspal berisik di bawah ini)
LANGIT_H = (95, 130)
LANGIT_S = 40
ASPAL_KANAN_MIN = 0.50               # bukti 3 jalur bila rasio jalan di kanan tepi kanan >= nilai ini

# --- Warna (format BGR)
#     2 jalur: hijau = jalur kiri, merah = jalur kanan
WARNA_JALUR_KIRI = (0, 200, 0)
WARNA_JALUR_KANAN = (0, 0, 255)
#     3 jalur: kuning = bahu, hijau = jalur kiri, merah = jalur kanan
WARNA_BAHU = (0, 140, 255)           # oranye: isian bahu (3 jalur)
#     Garis (sama untuk kedua mode)
# Warna garis menurut PERANNYA (sama untuk 2 dan 3 jalur). Ubah di sini bila ingin warna lain.
WARNA_PERAN = {
    "L2": (255, 0, 0),       # biru     : tepi luar bahu (3 jalur)
    "L1": (0, 255, 255),     # kuning   : tepi kiri jalur kiri (2 jalur) / batas bahu | jalur kiri (3 jalur)
    "R1": (255, 0, 255),     # magenta  : batas jalur kiri | jalur kanan
    "R2": (255, 255, 0),     # cyan     : tepi luar jalur kanan
}
WARNA_ROI = (255, 255, 0)            # cyan: garis ROI (bila ditampilkan)
WARNA_KANDIDAT = (160, 160, 160)     # abu-abu: titik kandidat (mode debug)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
JUDUL = "Deteksi Jalur"
KALIB_JUDUL = "Kalibrasi garis (klik)"
KALIB_SKALA = 2                      # tampilan kalibrasi diperbesar agar klik lebih presisi
TURUNAN_AKTIF = True                 # garis yang tidak terlihat diturunkan dari sisi lain (--tanpa-turunan untuk mematikan)


# ============================================================
#   MODEL GARIS: kurva x = A t^2 + B t + C
# ============================================================
def t_dari_y(y, h):
    """Ubah koordinat y (pixel) menjadi t yang ternormalisasi terhadap garis acuan."""
    return (np.asarray(y, dtype=np.float64) - Y_REF * h) / (SKALA_T * h)


def eval_kurva(theta, dom, t):
    """Nilai x kurva di t. Di luar rentang data (dom), garis diperpanjang lurus
    mengikuti garis singgung di ujung rentang."""
    A, B, C = theta
    lo, hi = dom
    tc = np.clip(t, lo, hi)
    x = A * tc * tc + B * tc + C
    x = x + (2 * A * lo + B) * np.minimum(t - lo, 0.0)
    x = x + (2 * A * hi + B) * np.maximum(t - hi, 0.0)
    return x


def _lstsq(t, x, bobot, kuadrat):
    """Kuadrat terkecil berbobot. Bila tidak kuadrat, A dipaksa 0 (garis lurus)."""
    sw = np.sqrt(bobot)
    if kuadrat:
        phi = np.stack([t * t, t, np.ones_like(t)], axis=1)
    else:
        phi = np.stack([np.zeros_like(t), t, np.ones_like(t)], axis=1)
    return np.linalg.lstsq(phi * sw[:, None], x * sw, rcond=None)[0]


def fit_kurva(ys, xs, bobot, w, h):
    """Fit x = A t^2 + B t + C ke titik-titik marka. Pencilan dibuang dengan MAD.
    Mengembalikan (theta, dom) atau None bila titik tidak cukup."""
    if len(xs) < FIT_MIN_TITIK:
        return None
    t = t_dari_y(ys, h)
    kuadrat = (ys.max() - ys.min()) / h >= FIT_MIN_SPAN
    keep = np.ones(len(xs), dtype=bool)
    th = None
    for _ in range(3):
        tt, xx, bb = t[keep], xs[keep], bobot[keep]
        if len(tt) < FIT_MIN_TITIK:
            return None
        th = _lstsq(tt, xx, bb, kuadrat)
        tm = max(abs(tt.min()), abs(tt.max()))
        if kuadrat and abs(th[0]) * tm * tm > CURVE_MAX * w:   # kelengkungan tidak masuk akal
            kuadrat = False
            th = _lstsq(tt, xx, bb, False)
        res = xs - (th[0] * t * t + th[1] * t + th[2])
        med = np.median(res[keep])
        mad = 1.4826 * np.median(np.abs(res[keep] - med))
        baru = np.abs(res - med) < max(0.02 * w, 2.5 * mad)
        if baru.sum() < FIT_MIN_TITIK or np.array_equal(baru, keep):
            break
        keep = baru
    dom = np.array([t[keep].min(), t[keep].max()])
    return th, dom


# ============================================================
#   KALMAN FILTER UNTUK TITIK-TITIK GARIS
# ============================================================
class KalmanTitik:
    """Kalman filter model kecepatan konstan untuk semua titik (level y) sekaligus.
    Tiap titik punya state [posisi, kecepatan]. Bila tidak ada ukuran (z = None),
    filter hanya memprediksi posisi berikutnya (dipakai saat garis sementara tertutup)."""

    def __init__(self):
        self.aktif = False

    def reset(self):
        self.aktif = False

    def langkah(self, z, r_std, w):
        if not self.aktif:
            if z is None:
                return None
            n = len(z)
            self.x = np.asarray(z, dtype=np.float64).copy()
            self.v = np.zeros(n)
            self.p00 = np.asarray(r_std, dtype=np.float64) ** 2
            self.p01 = np.zeros(n)
            self.p11 = np.full(n, (5.0 * KF_Q_VEL * w) ** 2)
            self.aktif = True
            return self.x.copy()

        # prediksi
        qx = (KF_Q_POS * w) ** 2
        qv = (KF_Q_VEL * w) ** 2
        d = KF_VEL_DECAY
        x = self.x + self.v
        v = d * self.v
        p00 = self.p00 + 2 * self.p01 + self.p11 + qx
        p01 = d * (self.p01 + self.p11)
        p11 = d * d * self.p11 + qv

        # koreksi dengan ukuran (penjaga loncatan: ukuran aneh -> derau diperbesar)
        if z is not None:
            r = np.asarray(r_std, dtype=np.float64) ** 2
            y = np.asarray(z, dtype=np.float64) - x
            s0 = p00 + r
            infl = np.maximum(1.0, y * y / (KF_GATE ** 2 * s0))
            s = p00 + r * infl
            k0 = p00 / s
            k1 = p01 / s
            x = x + k0 * y
            v = v + k1 * y
            p00, p01, p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01

        self.x, self.v = x, v
        self.p00, self.p01, self.p11 = p00, p01, p11
        return self.x.copy()


def langkah_kf(garis, z, st, w, n):
    """Jalankan Kalman untuk satu garis. Mengembalikan dict {x, status}.
    z = None -> prediksi saja (status 'estimasi'); bila Kalman belum aktif -> 'hilang'."""
    if z is None:
        x = garis.kf.langkah(None, None, w)
        return {"x": x, "status": "estimasi"} if x is not None else {"x": None, "status": "hilang"}
    derau = {"turunan": KF_R_TURUNAN, "estimasi": KF_R_ESTIMASI}.get(st, KF_R_DETEKSI)
    r = np.full(n, derau * w)
    return {"x": garis.kf.langkah(z, r, w), "status": st}


# ============================================================
#   GARIS YANG DILACAK ANTAR-FRAME
# ============================================================
class Garis:
    """Satu garis (tepi kiri, garis tengah, atau tepi kanan) yang dilacak antar-frame.
    Berisi kurva aktif, penghitung frame tanpa deteksi, dan Kalman filter untuk titik-titiknya."""

    def __init__(self, batas_hilang=MAX_HILANG):
        self.kf = KalmanTitik()
        self.batas_hilang = batas_hilang
        self.riwayat = deque(maxlen=RIWAYAT_FRAMES)   # parameter kurva saat garis terlihat (perspektif)
        self.vel = np.zeros(3)                        # perubahan parameter per frame (dari riwayat)
        self.peluruhan = 1.0
        self.koreksi = None                           # selisih marka terhadap kurva per level (tikungan)
        self.reset()

    def reset(self):
        self.koreksi = None
        self.riwayat.clear()
        self.vel = np.zeros(3)
        self.peluruhan = 1.0
        self.theta = None           # parameter kurva [A, B, C]
        self.dom = None             # rentang t yang punya data
        self.hilang = 0             # frame berturut-turut tanpa deteksi
        self.tolak = 0              # penolakan berturut-turut oleh uji kewajaran
        self.segar = False          # True bila frame ini diterima dari deteksi
        self.kf.reset()

    def x_pada(self, y, h):
        """Posisi x garis pada ketinggian y (boleh berupa daftar / array)."""
        return eval_kurva(self.theta, self.dom, t_dari_y(y, h))

    def x_ref(self, h):
        return float(self.x_pada([Y_REF * h], h)[0])

    def x_lv(self, lv, h):
        """Posisi x pada level-level yang digambar: kurva + koreksi per level (menangkap tikungan)."""
        x = self.x_pada(lv, h)
        if self.koreksi is not None and len(lv) == len(self.koreksi):
            x = x + self.koreksi
        return x

    def catat_koreksi(self, c, h):
        """Ukur selisih median titik marka terhadap kurva di tiap level, lalu haluskan ke koreksi."""
        if c is None or not self.segar or self.theta is None:
            return
        lv = Y_LEVELS * h
        ys, xs = c["ys"], c["xs"]
        res = xs - eval_kurva(self.theta, self.dom, t_dari_y(ys, h))
        r = np.full(len(lv), np.nan)
        for j, yv in enumerate(lv):
            m = np.abs(ys - yv) <= KOREKSI_WIN * h
            if m.sum() >= 5:
                r[j] = np.median(res[m])
        ok = ~np.isnan(r)
        if not ok.any():
            return
        if self.koreksi is None:
            self.koreksi = np.zeros(len(lv))
        self.koreksi[ok] = (1 - KOREKSI_ALPHA) * self.koreksi[ok] + KOREKSI_ALPHA * r[ok]

    def _wajar(self, theta, dom, w, h):
        """Kurva baru harus cocok dengan kurva lama di seluruh area ROI."""
        t = t_dari_y(Y_LEVELS * h, h)
        beda = eval_kurva(theta, dom, t) - eval_kurva(self.theta, self.dom, t)
        return float(np.mean(np.abs(beda))) < WAJAR_TOL * w

    def update(self, fit, w, h):
        """Gabungkan hasil fit frame ini dengan garis lama."""
        self.segar = False
        if fit is None:
            self._hilang()
            return
        theta, dom = fit
        if self.theta is None:
            self._ganti(theta, dom)
            return
        if not self._wajar(theta, dom, w, h):
            # dianggap pencilan sesaat; diterima hanya bila konsisten selama RELOCK_FRAMES
            self.tolak += 1
            if self.tolak >= RELOCK_FRAMES:
                self._ganti(theta, dom)
            else:
                self._hilang()
            return
        self.theta = EMA_ALPHA * theta + (1 - EMA_ALPHA) * self.theta
        self.dom = EMA_ALPHA * dom + (1 - EMA_ALPHA) * self.dom
        self.hilang = 0
        self.tolak = 0
        self.segar = True
        self._catat_riwayat()

    def _ganti(self, theta, dom):
        self.theta = np.asarray(theta, dtype=np.float64)
        self.dom = np.asarray(dom, dtype=np.float64)
        self.hilang = 0
        self.tolak = 0
        self.segar = True
        self.kf.reset()
        self._catat_riwayat()

    def _catat_riwayat(self):
        """Simpan parameter garis yang terlihat, lalu hitung kecenderungan (perspektif) dari riwayat."""
        self.riwayat.append(self.theta.copy())
        self.peluruhan = 1.0
        if len(self.riwayat) >= 2:
            self.vel = (self.riwayat[-1] - self.riwayat[0]) / (len(self.riwayat) - 1)

    def punya_riwayat(self):
        return self.theta is not None and len(self.riwayat) >= 4

    def _hilang(self):
        self.hilang += 1
        if self.punya_riwayat():
            # garis tidak terlihat: lanjutkan bentuknya mengikuti kecenderungan frame sebelumnya
            self.theta = self.theta + self.vel * self.peluruhan
            self.peluruhan *= PELURUHAN_RIWAYAT
        if self.hilang > self.batas_hilang:
            self.reset()


# ============================================================
#   DETEKSI MARKA & KANDIDAT GARIS
# ============================================================
KERNEL_DILATE = np.ones((MARKA_DILATE, MARKA_DILATE), np.uint8)


def citra_marka(roi, w):
    """Mask piksel marka (putih atau kuning) dan citra kecerahan ternormalisasi untuk deteksi tepi.
    Kecerahan setiap piksel dibagi kecerahan latar sekitarnya (blur besar). Bayangan yang
    menggelapkan jalan dan marka secara bersamaan tidak lagi mengubah hasil secara berarti."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    vf = vv.astype(np.float32) + 1.0
    # latar dihitung di seperempat resolusi (blur sigma besar itu mahal, dan latar memang halus)
    hr, wr = vf.shape
    kecil = cv2.resize(vf, (max(1, wr // 4), max(1, hr // 4)), interpolation=cv2.INTER_AREA)
    latar = cv2.resize(cv2.GaussianBlur(kecil, (0, 0), sigmaX=max(1.0, NORM_SIGMA * w / 4.0)),
                       (wr, hr), interpolation=cv2.INTER_LINEAR)
    vn = vf / latar                       # 1.0 = sama dengan latar, > 1 = lebih terang dari latar
    # Kontras untuk mask dihitung dari kecerahan ASLI (bukan dibagi latar), lalu dibandingkan dengan sisi
    # yang lebih terang. Dengan membagi latar, tepi bayangan ikut membuat "halo" terang di sisi jalan
    # yang terkena sinar, dan halo itu terbaca sebagai marka palsu.
    pusat_v = cv2.blur(vf, (5, 5))
    d = max(4, int(round(MARKA_JARAK_SISI * w / 640.0)))
    sisi_v = np.maximum(np.roll(pusat_v, d, axis=1), np.roll(pusat_v, -d, axis=1))
    kontras = (pusat_v - sisi_v) / sisi_v                    # kontras relatif terhadap sisi yang lebih terang

    warna_putih = (ss <= 60) | ((hh <= 30) & (ss <= 130))     # putih / krem, bukan hijau rumput
    putih = (kontras >= MARKA_KONTRAS) & (vv >= MARKA_PUTIH_MIN_V) & warna_putih
    kuning = ((hh >= MARKA_KUNING_H[0]) & (hh <= MARKA_KUNING_H[1]) & (ss >= MARKA_KUNING_S)
              & (vv >= MARKA_KUNING_V) & (kontras >= 0.6 * MARKA_KONTRAS))
    m = np.where(putih | kuning, 255, 0).astype(np.uint8)
    m = cv2.dilate(m, KERNEL_DILATE)
    gray_n = np.clip(vn * 128.0, 0, 255).astype(np.uint8)
    return m, gray_n


def deteksi_kandidat(roi, y0, w, h):
    """Cari garis marka di dalam ROI. Mengembalikan daftar kandidat, masing-masing berisi
    posisi di garis acuan (xref), rentang vertikal (span), dan titik-titik untuk fitting.
    Koordinat sudah dalam frame penuh."""
    mask, gray_n = citra_marka(roi, w)
    gray = cv2.GaussianBlur(gray_n, (BLUR_KSIZE, BLUR_KSIZE), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    edges = cv2.bitwise_and(edges, mask)                     # Canny hanya pada area marka

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, HOUGH_THRESH,
                            minLineLength=HOUGH_MIN_LEN, maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return []

    yref = Y_REF * h
    segmen = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(np.float64):
        y1 += y0
        y2 += y0
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 or dy == 0:
            continue
        if not (SLOPE_MIN <= abs(dy / dx) <= SLOPE_MAX):
            continue
        xref = x1 + (yref - y1) * dx / dy
        if not (-0.5 * w <= xref <= 1.5 * w):    # garis tepi luar bisa berada di luar frame pada baris acuan
            continue
        kmiring = dx / dy                     # garis kiri condong ke tengah saat naik: dx/dy < 0
        if (xref < w / 2 and kmiring >= 0) or (xref >= w / 2 and kmiring <= 0):
            continue                          # arah salah: bukan garis jalur
        panjang = float(np.hypot(dx, dy))
        n = max(2, int(panjang / 4))
        segmen.append((xref, panjang, kmiring,
                       np.linspace(x1, x2, n), np.linspace(y1, y2, n)))

    # kelompokkan segmen secara berurutan: segmen masuk ke garis terdekat bila posisinya
    # (di titik tengah segmen) dan kemiringannya cocok. Cara ini mengikuti garis melengkung.
    segmen.sort(key=lambda s: -s[1])                       # segmen terpanjang dulu sebagai awal
    grup = []                                              # tiap grup: segmen + titik (x, y, dx/dy)
    for s in segmen:
        xref_s, panjang_s, k_s, sx, sy = s
        xm = 0.5 * (sx[0] + sx[-1])
        ym = 0.5 * (sy[0] + sy[-1])
        terbaik, jarak_terbaik = None, None
        for g in grup:
            # garis lokal: dari anggota grup yang paling dekat secara vertikal
            tx, ty, tk = min(g["titik"], key=lambda t: abs(t[1] - ym))
            jarak = abs(xm - (tx + tk * (ym - ty)))
            if jarak < KELOMPOK_TOL * w and abs(k_s - tk) < KELOMPOK_TOL_KEMIRING:
                if jarak_terbaik is None or jarak < jarak_terbaik:
                    terbaik, jarak_terbaik = g, jarak
        if terbaik is None:
            grup.append({"anggota": [s], "titik": [(xm, ym, k_s)]})
        else:
            terbaik["anggota"].append(s)
            terbaik["titik"].append((xm, ym, k_s))

    kandidat = []
    for g in grup:
        anggota = g["anggota"]
        ys = np.concatenate([a[4] for a in anggota])
        span = (ys.max() - ys.min()) / h
        if span < KELOMPOK_MIN_SPAN:          # potongan terlalu pendek: derau
            continue
        total = sum(a[1] for a in anggota)
        xs = np.concatenate([a[3] for a in anggota])
        bobot = np.concatenate([np.full(len(a[3]), a[1] / len(a[3])) for a in anggota])
        xref = float(np.average([a[0] for a in anggota], weights=[a[1] for a in anggota]))
        kandidat.append({"xref": xref, "panjang": total, "span": span,
                         "xs": xs, "ys": ys, "bobot": bobot})
    return kandidat


def pilih_kandidat(daftar, garis, target, w, h, dari_tengah, tol=None):
    """Pilih kandidat untuk satu garis. daftar sudah dibatasi ke posisi yang masuk akal dan
    sudah terurut dari yang paling dekat ke tengah gambar.
    - Garis belum terkunci: hanya garis KUAT (menerus) yang diterima. Bila target (perkiraan
      posisi dari jangkar dan lebar) ada, ambil yang paling dekat ke target, dan harus dalam
      INIT_TOL. Bila target None, ambil yang paling dekat ke tengah gambar.
    - Garis sudah terkunci: kandidat terdekat ke prediksi garis, asal masih dalam GATE_TOL.
      Bila ada garis KUAT yang jauh lebih dekat ke tengah, pindah ke garis itu.
    dari_tengah = True bila garis berada di sisi kanan (yang lebih dekat tengah = xref lebih kecil)."""
    if not daftar:
        return None
    if garis.theta is None:
        kuat = [c for c in daftar if c["span"] >= KELOMPOK_SPAN_LUAR]
        if not kuat:
            return None
        if target is None:
            return kuat[0]
        terdekat = min(kuat, key=lambda c: abs(c["xref"] - target))
        batas = (INIT_TOL if tol is None else tol) * w
        return terdekat if abs(terdekat["xref"] - target) <= batas else None
    pred = garis.x_ref(h)
    jarak_pindah = JARAK_PINDAH * w
    kuat = [c for c in daftar if c["span"] >= KELOMPOK_SPAN_LUAR]
    if dari_tengah:
        dekat = [c for c in kuat if c["xref"] < pred - jarak_pindah]
    else:
        dekat = [c for c in kuat if c["xref"] > pred + jarak_pindah]
    if dekat:
        return dekat[0]
    if kuat:
        t_kuat = min(kuat, key=lambda c: abs(c["xref"] - pred))
        if abs(t_kuat["xref"] - pred) <= GATE_TOL * w:
            return t_kuat
    # kandidat lemah (mis. tepi bayangan) hanya diterima bila sangat dekat dengan perkiraan
    terdekat = min(daftar, key=lambda c: abs(c["xref"] - pred))
    return terdekat if abs(terdekat["xref"] - pred) <= 0.5 * GATE_TOL * w else None


def fit_kandidat(c, w, h):
    if c is None:
        return None
    return fit_kurva(c["ys"], c["xs"], c["bobot"], w, h)


# ============================================================
#   KEADAAN PELACAK, JUMLAH JALUR, LEBAR JALUR
# ============================================================
class Pelacak:
    """Seluruh keadaan yang dibawa dari frame ke frame, dan pengaturan tampilan.

    Garis dilacak per POSISI fisik (slot), sehingga pergantian 2/3 jalur tidak mengacak pelacakan:
      L1 = tepi kiri jalur mobil       L2 = garis luar bahu (di kiri L1)
      R1 = pemisah jalur mobil & kanan R2 = tepi luar jalur kanan
    Label mengikuti jumlah jalur:
      2 jalur : tepi_kiri = L1,  tengah = R1,  tepi_kanan = R2
      3 jalur : tepi_kiri = L2,  tengah = L1,  tepi_kanan = R1
    """

    def __init__(self, jalur="auto"):
        self.slot = {"L1": Garis(),
                     "L2": Garis(batas_hilang=MAX_HILANG_LUAR),
                     "R1": Garis(),
                     "R2": Garis(batas_hilang=MAX_HILANG_LUAR)}
        self.lebar = {2: LEBAR_DEFAULT, 3: LEBAR_BAHU_DEFAULT}   # 2: lebar jalur mobil, 3: lebar bahu
        self.lebar_valid = {2: 0, 3: 0}          # jumlah pasangan valid per lebar
        self.jalur = jalur                       # "auto", "2", atau "3"
        self.vote = deque(maxlen=VOTE_FRAMES)    # bukti 3 jalur yang terukur (True / False)
        self.mode = 2
        self.frame = 0
        self.tampil_koordinat = True             # titik x,y di gambar (tombol c)
        self.tampil_roi = False                  # garis ROI di gambar (tombol r)
        self.hanya_kiri = True                   # True: bahu dan jalur kanan tidak digambar (tombol k)

    @property
    def tepi_kiri(self):
        return self.slot["L2"] if self.mode == 3 else self.slot["L1"]

    @property
    def tengah(self):
        return self.slot["L1"] if self.mode == 3 else self.slot["R1"]

    @property
    def tepi_kanan(self):
        return self.slot["R1"] if self.mode == 3 else self.slot["R2"]


def tentukan_mode(p, bukti_3_jalur):
    """Jumlah jalur. bukti_3_jalur = True / False, atau None bila bukti tidak tersedia
    (garis tepi kanan tidak terlihat). None TIDAK dihitung sebagai bukti 2 jalur, sehingga
    mode tidak jatuh hanya karena garis sesaat hilang. --jalur 2 atau 3 memaksa mode."""
    if p.jalur in ("2", "3"):
        p.mode = int(p.jalur)
        return p.mode
    if bukti_3_jalur is not None:
        p.vote.append(1 if bukti_3_jalur else 0)
    if len(p.vote) < VOTE_MIN:
        return p.mode
    frac = sum(p.vote) / len(p.vote)
    if p.mode == 2 and frac >= VOTE_NAIK:
        p.mode = 3
    elif p.mode == 3 and frac <= VOTE_TURUN:
        p.mode = 2
    return p.mode


def lebar_px(y, h, w, p, mode=None):
    """Lebar (pixel) pada ketinggian y. Tanpa mode = mode aktif (bahu di 3 jalur, jalur di 2 jalur).
    Makin jauh (ke atas) makin sempit, mengikuti perspektif."""
    m = p.mode if mode is None else mode
    persp = np.maximum(0.05, (np.asarray(y, dtype=np.float64) / h - Y_HORIZON) / (Y_REF - Y_HORIZON))
    return p.lebar[m] * w * persp


def _perbarui_lebar(p, m, prop, rentang):
    lo, hi = rentang
    if not (lo < prop < hi):
        return
    p.lebar_valid[m] += 1
    if p.lebar_valid[m] <= LEBAR_WARMUP:
        return
    p.lebar[m] = (1 - LEBAR_ALPHA) * p.lebar[m] + LEBAR_ALPHA * prop


def pelajari_lebar(p, w, h):
    """Perbarui dua lebar dari garis yang terlihat frame ini, dengan kecepatan kecil (EMA):
    lebar jalur mobil (L1 ke R1) dan lebar bahu (L2 ke L1). Dipakai setelah LEBAR_WARMUP pasangan."""
    s = p.slot
    if s["L1"].segar and s["R1"].segar:
        _perbarui_lebar(p, 2, (s["R1"].x_ref(h) - s["L1"].x_ref(h)) / w, LEBAR_JALUR_RENTANG)
    if s["L2"].segar and s["L1"].segar:
        _perbarui_lebar(p, 3, (s["L1"].x_ref(h) - s["L2"].x_ref(h)) / w, LEBAR_BAHU_RENTANG)


def hitung_koordinat(p, w, h):
    """Koordinat final tiap garis untuk frame ini.
      - garis yang tidak terlihat hanya diprediksi Kalman sebentar. Tidak diturunkan dari sisi lain,
        kecuali TURUNAN_AKTIF (--turunan)
      - tepi kanan hanya dari deteksi, lalu diprediksi Kalman sementara bila hilang
    Setiap garis dihaluskan dengan Kalman filter."""
    lv = Y_LEVELS * h
    n = len(lv)
    lebar = lebar_px(lv, h, w, p)                  # selisih garis mode aktif
    lebar_jalur = lebar_px(lv, h, w, p, mode=2)    # lebar jalur, untuk batas jalur kanan
    kiri, tengah, luar = p.tepi_kiri, p.tengah, p.tepi_kanan

    if kiri.segar:
        z_k, st_k = kiri.x_lv(lv, h), "deteksi"
    elif kiri.punya_riwayat():
        z_k, st_k = kiri.x_lv(lv, h), "estimasi"            # bentuk dari riwayat frame sebelumnya
    elif TURUNAN_AKTIF and tengah.segar and p.mode != 3:     # garis luar bahu tidak ditebak dari garis tengah
        z_k, st_k = tengah.x_pada(lv, h) - lebar, "turunan"
    else:
        z_k, st_k = None, "estimasi"

    if tengah.segar:
        z_t, st_t = tengah.x_lv(lv, h), "deteksi"
    elif tengah.punya_riwayat():
        z_t, st_t = tengah.x_lv(lv, h), "estimasi"
    elif TURUNAN_AKTIF and kiri.segar:
        z_t, st_t = kiri.x_pada(lv, h) + lebar, "turunan"
    else:
        z_t, st_t = None, "estimasi"

    z_r = luar.x_lv(lv, h) if luar.segar else None

    garis = {
        "tepi_kiri": langkah_kf(kiri, z_k, st_k, w, n),
        "tengah": langkah_kf(tengah, z_t, st_t, w, n),
        "tepi_kanan": langkah_kf(luar, z_r, "deteksi", w, n),
    }

    # garis tepi luar jalur kanan (R2) selalu dihitung, walau label tepi_kanan menunjuk R1 (3 jalur)
    if p.mode == 3:
        r2_obj = p.slot["R2"]
        z2 = r2_obj.x_lv(lv, h) if r2_obj.segar else None
        r2_x = langkah_kf(r2_obj, z2, "deteksi", w, n)["x"]
    else:
        r2_x = garis["tepi_kanan"]["x"]

    # status mengikuti garis jalur mobil (2 jalur: tepi kiri & tengah; 3 jalur: tengah & tepi kanan)
    if p.mode == 3:
        st_inti = {garis["tengah"]["status"], garis["tepi_kanan"]["status"]}
    else:
        st_inti = {garis["tepi_kiri"]["status"], garis["tengah"]["status"]}
    if st_inti == {"deteksi"}:
        status = "normal"
    elif st_inti <= {"hilang"}:
        status = "hilang"
    else:
        status = "perkiraan"
    return {"garis": garis, "lebar": lebar, "lebar_jalur": lebar_jalur, "y": lv, "status": status,
            "r2": r2_x}


# ============================================================
#   JALAN (ASPAL) DAN BUKTI 2 / 3 JALUR
# ============================================================
def referensi_aspal(frame):
    """Hue dan saturasi median aspal tepat di depan mobil. Area ini hampir pasti jalan,
    jadi warnanya dipakai sebagai acuan. Marka dan pantulan yang paling terang dibuang."""
    h, w = frame.shape[:2]
    kot = frame[int(0.66 * h):int(0.86 * h), int(0.40 * w):int(0.60 * w)]
    if kot.size == 0:
        return None, None
    px = cv2.cvtColor(kot, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    px = px[px[:, 2] <= np.percentile(px[:, 2], 85)]
    return float(np.median(px[:, 0])), float(np.median(px[:, 1]))


def mask_jalan_frame(frame, ref_h, ref_s):
    """Piksel yang termasuk permukaan jalan.
    - Aspal kelabu (saturasi rendah) termasuk jalan, termasuk yang berada di bawah bayangan.
    - Tanah merah, rumput, dan langit/laut tidak termasuk.
    - Bila jalan itu sendiri berwarna (saturasi acuan tinggi), piksel yang mirip warna acuan juga
      dianggap jalan, sehingga aspal kemerahan tidak hilang."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    rumput = (hh >= RUMPUT_H[0]) & (hh <= RUMPUT_H[1]) & (ss >= RUMPUT_S)
    langit = (hh >= LANGIT_H[0]) & (hh <= LANGIT_H[1]) & (ss >= LANGIT_S)
    aspal = ss <= JALAN_S_MAX
    if ref_s is not None and ref_s > JALAN_S_MAX:
        beda_h = np.abs(hh.astype(np.float32) - ref_h)
        beda_h = np.minimum(beda_h, 180.0 - beda_h)
        beda_s = np.abs(ss.astype(np.float32) - ref_s)
        aspal = aspal | ((beda_h <= JALAN_H_TOL) & (beda_s <= JALAN_S_TOL))
    return (~rumput) & (~langit) & aspal & (vv >= JALAN_V_MIN)


def mask_rumput(frame):
    """Piksel rumput / tumbuhan (BGR). Syarat: rona hijau, saturasi cukup, dan benar-benar hijau
    (G lebih besar dari R dan B). Aspal kelabu yang berisik tidak lolos. Piksel rumput yang berdiri
    sendiri dibuang dulu, agar noise tidak memotong bahu. Bahu tidak pernah boleh masuk ke rumput."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    b, g, r = cv2.split(frame)
    hijau = (g.astype(np.int16) - np.maximum(r, b).astype(np.int16)) >= 15
    m = ((hh >= RUMPUT_H[0]) & (hh <= RUMPUT_H[1]) & (ss >= RUMPUT_S) & hijau).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m > 0


def bukti_bahu(frame, rumput_roi, y0, x1, h, w):
    """Bukti bahu aspal TANPA garis luar bahu: di kiri tepi jalur mobil (x1, baris acuan Y_REF) ada
    jalur aspal kelabu selebar bahu, antara rumput dan tepi jalur mobil. True / False."""
    r = int(round(Y_REF * h)) - y0
    if r < 0 or r >= rumput_roi.shape[0] or x1 is None:
        return False
    x1i = int(round(x1))
    lo = max(0, x1i - int(BAHU_MAX * w))
    if x1i - lo < 2:
        return False
    rumput_kiri = np.nonzero(rumput_roi[r, lo:x1i])[0]
    if rumput_kiri.size == 0:                       # tidak ada rumput dekat: bukan bahu (bisa jalan lurus)
        return False
    g = lo + int(rumput_kiri[-1])                   # rumput terdekat di kiri jalur mobil
    if x1i - (g + 1) < BAHU_STRIP_MIN * w:          # strip terlalu sempit: bukan bahu
        return False
    baris = frame[y0 + r, g + 1:x1i].astype(np.int16)
    krominan = baris.max(axis=1) - baris.min(axis=1)  # selisih kanal: aspal kelabu rendah, meski gelap
    return float(np.mean(krominan <= ASPAL_KROMA_MAX)) >= 0.5   # sebagian besar kelabu (aspal)


def area_bahu(rumput_roi, kiri, tengah, y0, h, w, lv):
    """Area bahu jalan (mask uint8 0/255, baris ROI). Dari garis tengah (sisi kanan bahu) ke kiri,
    berhenti di garis luar bahu (kiri) atau di rumput terdekat, mana yang lebih dekat.
    Rumput tidak pernah dianggap bahu."""
    hh = h - y0
    rows = np.arange(y0, h, dtype=np.float64)
    xr = np.clip(np.round(np.interp(rows, lv, tengah)), 0, w - 1).astype(np.int64)
    idx = np.where(rumput_roi, np.arange(w)[None, :], -1)
    rumput_kiri = np.maximum.accumulate(idx, axis=1)              # rumput terakhir di sebelah kiri
    batas = rumput_kiri[np.arange(hh), np.clip(xr - 1, 0, w - 1)]  # -1 bila tidak ada rumput
    if batas.size >= 17:                                          # haluskan tepi rumput (tidak bergerigi)
        pad = np.pad(batas, 8, mode="edge")
        batas = np.median(np.lib.stride_tricks.sliding_window_view(pad, 17), axis=1).astype(np.int64)
    batas = np.maximum(batas, xr - int(BAHU_MAX * w))         # bahu tidak lebih lebar dari BAHU_MAX
    if kiri is not None:
        batas = np.maximum(batas, np.round(np.interp(rows, lv, kiri)).astype(np.int64))
    xs = np.arange(w)[None, :]
    m = (xs > batas[:, None]) & (xs < xr[:, None])          # berhenti sebelum garis tengah
    m &= ~rumput_roi                                          # rumput tidak pernah jadi bahu
    return m.astype(np.uint8) * 255


def area_kanan_garis(lv, luar_x, y0, h, w):
    """Mask area di kanan garis tepi kanan, sampai tepi frame, hanya untuk baris ROI (y0..h).
    Hanya baris ROI yang diproses agar tidak membebani seluruh frame."""
    yi = np.round(lv).astype(np.int32) - y0
    xi = np.clip(np.round(luar_x), -w, 2 * w).astype(np.int32)
    region = np.zeros((h - y0, w), np.uint8)
    poly = np.vstack([np.stack([xi, yi], axis=1),
                      np.stack([np.full(len(lv), w - 1, dtype=np.int32), yi], axis=1)[::-1]])
    cv2.fillPoly(region, [poly], 1)
    return region > 0


def rasio_aspal_kanan(mask_roi, luar_x, lv, y0, h, w):
    """Bagian area di kanan garis tepi kanan (sampai tepi frame, di baris ROI) yang berupa jalan, 0-1.
    Mengembalikan None bila garis tepi kanan tidak tersedia."""
    if luar_x is None:
        return None
    region = area_kanan_garis(lv, luar_x, y0, h, w)
    total = int(region.sum())
    if total < 50:
        return None
    return float((mask_roi & region).sum()) / total


# ============================================================
#   ANALISIS SATU FRAME
# ============================================================
def cek_pasangan(p, w, h):
    """Garis yang tidak sesuai dengan pasangannya (lebar jalur, lebar bahu, atau lebar jalur kanan
    di luar rentang) dibuang dan dilacak ulang dari awal."""
    s = p.slot
    if s["R1"].theta is not None and s["L1"].theta is not None:
        if not (PASANGAN_MIN <= (s["R1"].x_ref(h) - s["L1"].x_ref(h)) / w <= PASANGAN_MAX):
            s["L1"].reset()
    if s["L1"].theta is not None and s["L2"].theta is not None:
        if not (BAHU_MIN <= (s["L1"].x_ref(h) - s["L2"].x_ref(h)) / w <= BAHU_MAX):
            s["L2"].reset()
    if s["R1"].theta is not None and s["R2"].theta is not None:
        if not (PASANGAN_MIN <= (s["R2"].x_ref(h) - s["R1"].x_ref(h)) / w <= PASANGAN_MAX):
            s["R2"].reset()


def analisis(frame, p, debug=False):
    """Satu frame: deteksi garis, pelacakan per posisi, jumlah jalur, lalu koordinat final.
    Garis kiri dan kanan mobil ditentukan dari posisi terhadap mobil (bukan dari tengah frame)."""
    h, w = frame.shape[:2]
    p.frame += 1
    y0 = int(round(ROI_ATAS * h))
    kand = deteksi_kandidat(frame[y0:h], y0, w, h)
    xc = POSISI_MOBIL * w
    # zona tumpang tindih di sekitar tengah: garis yang sedang melintas di tengah tetap dipertimbangkan
    # dari kedua sisi (tanpa ini, garis tengah yang berada di sisi kiri xc terlewat dan garis jadi meleset)
    kiri_list = sorted([c for c in kand if c["xref"] < xc + ZONA_TENGAH * w], key=lambda c: -c["xref"])
    kanan_list = sorted([c for c in kand if c["xref"] >= xc - ZONA_TENGAH * w], key=lambda c: c["xref"])
    s = p.slot

    # 1) R1 (pemisah jalur mobil dan jalur kanan) dicari dulu sebagai jangkar. Bila L1 sudah terkunci,
    #    R1 harus berada di kanannya (agar keduanya tidak memilih garis yang sama).
    if s["L1"].theta is not None:
        batas_l1 = s["L1"].x_ref(h) + PASANGAN_MIN * w
        kanan_r1 = [c for c in kanan_list if c["xref"] > batas_l1]
    else:
        kanan_r1 = kanan_list
    c_r1 = pilih_kandidat(kanan_r1, s["R1"], None, w, h, dari_tengah=True)
    if c_r1 is not None:
        jangkar = c_r1["xref"]
    elif s["R1"].theta is not None:
        jangkar = s["R1"].x_ref(h)
    else:
        jangkar = None

    # 2) L1 dan R2 dibatasi pada jarak lebar jalur dari jangkar
    if jangkar is not None:
        l1_list = [c for c in kiri_list
                   if jangkar - PASANGAN_MAX * w <= c["xref"] <= jangkar - PASANGAN_MIN * w]
        r2_list = [c for c in kanan_list
                   if jangkar + PASANGAN_MIN * w <= c["xref"] <= jangkar + PASANGAN_MAX * w
                   and c["span"] >= KELOMPOK_SPAN_LUAR]
    else:
        l1_list, r2_list = kiri_list, []
    c_l1 = pilih_kandidat(l1_list, s["L1"], None, w, h, dari_tengah=False)

    # 3) L2 (garis luar bahu) dicari di kiri L1 pada jarak lebar bahu
    pos_l1 = c_l1["xref"] if c_l1 is not None else (s["L1"].x_ref(h) if s["L1"].theta is not None else None)
    if pos_l1 is not None:
        l2_list = [c for c in kiri_list
                   if pos_l1 - BAHU_MAX * w <= c["xref"] <= pos_l1 - BAHU_MIN * w
                   and c["span"] >= KELOMPOK_SPAN_LUAR]
    else:
        l2_list = []
    c_l2 = pilih_kandidat(l2_list, s["L2"], None, w, h, dari_tengah=False)
    c_r2 = pilih_kandidat(r2_list, s["R2"], None, w, h, dari_tengah=True)

    for garis, c in ((s["L1"], c_l1), (s["R1"], c_r1), (s["L2"], c_l2), (s["R2"], c_r2)):
        garis.update(fit_kandidat(c, w, h), w, h)
        garis.catat_koreksi(c, h)

    cek_pasangan(p, w, h)
    pelajari_lebar(p, w, h)

    # 4) jumlah jalur: 3 bila ada garis luar bahu (L2), atau bahu aspal tanpa garis di kiri jalur mobil.
    #    Tanpa L1 yang pernah terlihat, bukti tidak ada.
    rumput_roi = mask_rumput(frame[y0:h])
    if s["L1"].theta is None:
        bukti = None
    else:
        # garis luar bahu hanya dianggap bahu bila lebih sempit dari jalur mobil (bahu tidak pernah
        # selebar jalur mobil; bila hampir sama, itu garis jalur lain, bukan bahu)
        l2_bahu = bool(s["L2"].segar)
        if l2_bahu and s["R1"].theta is not None:
            lebar_jalur_px = s["R1"].x_ref(h) - s["L1"].x_ref(h)
            bahu_px = s["L1"].x_ref(h) - s["L2"].x_ref(h)
            l2_bahu = lebar_jalur_px > 0 and bahu_px <= BAHU_RASIO_MAKS * lebar_jalur_px
        bukti = l2_bahu or bukti_bahu(frame, rumput_roi, y0, pos_l1, h, w)
    tentukan_mode(p, bukti)

    hasil = hitung_koordinat(p, w, h)
    ref_h, ref_s = referensi_aspal(frame)
    mask_roi = mask_jalan_frame(frame[y0:h], ref_h, ref_s)          # hanya baris ROI
    hasil["mode"] = p.mode
    hasil["y0"] = y0
    hasil["mask_jalan"] = mask_roi
    hasil["rumput_roi"] = rumput_roi
    hasil["rasio_aspal"] = rasio_aspal_kanan(mask_roi, hasil["garis"]["tepi_kanan"]["x"], hasil["y"], y0, h, w)
    hasil["frame"] = p.frame
    if debug:
        hasil["kandidat"] = [(c["xref"], Y_REF * h) for c in kand]
    return hasil


# ============================================================
#   GAMBAR
# ============================================================
def tulis_teks(img, teks, org, fs, warna, tebal=2):
    """Teks dengan garis tepi hitam agar mudah dibaca di atas gambar apa pun."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, teks, org, font, fs, (0, 0, 0), tebal + 2, cv2.LINE_AA)
    cv2.putText(img, teks, org, font, fs, warna, tebal, cv2.LINE_AA)


def tulis_label(img, teks, x, y, s):
    """Nama bagian jalan: teks putih di tengah (x, y), tetap di dalam gambar."""
    h, w = img.shape[:2]
    fs = 0.5 * s
    (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    x = int(np.clip(x - tw / 2, 4, w - tw - 4))
    y = int(np.clip(y + th / 2, th + 4, h - 4))
    tulis_teks(img, teks, (x, y), fs, (255, 255, 255))


def gambar_titik(img, daftar, lv, s):
    """Titik koordinat setiap garis di setiap level, dengan teks 'x,y' (piksel frame yang diproses).
    daftar = [(x_array, warna, sisi)]; sisi -1 = teks di kiri titik, +1 = teks di kanan titik."""
    h, w = img.shape[:2]
    fs = 0.34 * s
    for x_arr, warna, sisi in daftar:
        if x_arr is None:
            continue
        for xv, yv in zip(x_arr, lv):
            px, py = int(round(xv)), int(round(yv))
            if not (0 <= px < w and 0 <= py < h):
                continue
            cv2.circle(img, (px, py), max(2, int(round(3 * s))), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), max(1, int(round(2 * s))), warna, -1, cv2.LINE_AA)
            teks = f"{px},{py}"
            (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            tx = px - tw - int(6 * s) if sisi < 0 else px + int(6 * s)
            tx = int(np.clip(tx, 2, w - tw - 2))
            ty = int(np.clip(py + th // 2, th + 2, h - 2))
            tulis_teks(img, teks, (tx, ty), fs, (255, 255, 255), 1)


def garis_tampil(kiri, tengah, luar, mode, hanya, r2=None):
    """Garis yang ditampilkan sebagai daftar (nama, x, warna, sisi). Warna mengikuti PERAN garis
    (WARNA_PERAN), bukan labelnya, sehingga sama di 2 dan 3 jalur. Mode hanya jalur kiri menyisakan
    garis pembatas jalur mobil saja."""
    if hanya:
        sisa = ("tengah", "kanan") if mode == 3 else ("kiri", "tengah")
    else:
        sisa = ("kiri", "tengah", "kanan")
    peran = ({"kiri": "L2", "tengah": "L1", "kanan": "R1"} if mode == 3
             else {"kiri": "L1", "tengah": "R1", "kanan": "R2"})
    semua = {"kiri": (kiri, -1), "tengah": (tengah, 1), "kanan": (luar, 1)}
    gl = [(nama, semua[nama][0], WARNA_PERAN[peran[nama]], semua[nama][1])
          for nama in ("kiri", "tengah", "kanan")
          if nama in sisa and semua[nama][0] is not None]
    if mode == 3 and not hanya and r2 is not None:      # 3 jalur: tepi luar jalur kanan (R2) ikut digambar
        gl.append(("r2", r2, WARNA_PERAN["R2"], 1))
    return gl


def gambar_legenda(img, mode, s, hanya=False):
    """Keterangan warna di pojok kiri atas. Warna tiap garis sama dengan warna perannya (WARNA_PERAN)."""
    if hanya:
        items = [("Jalur kiri (hijau)", WARNA_JALUR_KIRI),
                 ("Tepi kiri jalur kiri (kuning)", WARNA_PERAN["L1"]),
                 ("Tepi kanan jalur kiri (magenta)", WARNA_PERAN["R1"])]
    elif mode == 3:
        items = [("Bahu (oranye)", WARNA_BAHU),
                 ("Jalur kiri (hijau)", WARNA_JALUR_KIRI),
                 ("Jalur kanan (merah)", WARNA_JALUR_KANAN),
                 ("Tepi luar bahu (biru)", WARNA_PERAN["L2"]),
                 ("Bahu | jalur kiri (kuning)", WARNA_PERAN["L1"]),
                 ("Jalur kiri | kanan (magenta)", WARNA_PERAN["R1"]),
                 ("Tepi luar kanan (cyan)", WARNA_PERAN["R2"])]
    else:
        items = [("Jalur kiri (hijau)", WARNA_JALUR_KIRI),
                 ("Tepi kiri jalur kiri (kuning)", WARNA_PERAN["L1"]),
                 ("Jalur kiri | kanan (magenta)", WARNA_PERAN["R1"]),
                 ("Jalur kanan (merah)", WARNA_JALUR_KANAN),
                 ("Tepi luar kanan (cyan)", WARNA_PERAN["R2"])]
    kotak = max(7, int(round(10 * s)))
    x = int(8 * s)
    for k, (teks, warna) in enumerate(items):
        y = int((48 + 18 * k) * s)
        cv2.rectangle(img, (x, y), (x + kotak, y + kotak), warna, -1)
        cv2.rectangle(img, (x, y), (x + kotak, y + kotak), (255, 255, 255), 1)
        tulis_teks(img, teks, (x + kotak + int(6 * s), y + kotak), 0.42 * s, (255, 255, 255), 1)


def gambar(frame, hasil, p, debug=False):
    """Gambar area, garis, label, titik x,y, garis ROI (bila aktif), dan legenda.
    Jalur mobil dan jalur kanan diwarnai di antara garisnya (jalur kanan berhenti di garis tepi luar).
    Bahu diwarnai dari garis kiri bahu sampai rumput, sehingga tidak pernah masuk rumput.
    Bahu dan jalur kanan tidak digambar bila mode hanya jalur kiri aktif (tombol k)."""
    h, w = frame.shape[:2]
    s = w / 640.0
    out = frame.copy()
    lv = hasil["y"]
    y0 = hasil["y0"]
    yi = np.round(lv).astype(np.int32)
    mode = hasil["mode"]
    G = {k: v["x"] for k, v in hasil["garis"].items()}
    lebar = hasil["lebar_jalur"]
    kiri, tengah, luar = G["tepi_kiri"], G["tengah"], G["tepi_kanan"]
    r2 = hasil["r2"]
    rumput_roi = hasil["rumput_roi"]
    hanya = p.hanya_kiri
    kk = N_TITIK - 1
    k2 = max(0, kk - 2)
    yl = 0.94 * h
    ALPHA_ISI = 0.5
    hh = h - y0

    def pts(x):                                  # koordinat frame penuh (garis, label, titik)
        xi = np.clip(np.round(x), -w, 2 * w).astype(np.int32)
        return np.stack([xi, yi], axis=1)

    def poligon(a, b):                           # koordinat lokal baris ROI (untuk area)
        ax = np.clip(np.round(a), -w, 2 * w).astype(np.int32)
        bx = np.clip(np.round(b), -w, 2 * w).astype(np.int32)
        yl_roi = yi - y0
        return np.vstack([np.stack([ax, yl_roi], axis=1), np.stack([bx, yl_roi], axis=1)[::-1]])

    def mask_poligon(a, b):
        m8 = np.zeros((hh, w), np.uint8)
        cv2.fillPoly(m8, [poligon(a, b)], 255)
        return m8

    region = out[y0:h]

    def lapis(mask8, warna):
        """Campur warna ke area mask (uint8 0/255) pada baris ROI. Operasi di sisi C++ (cepat)."""
        if not mask8.any():
            return
        warna_img = np.empty_like(region)
        warna_img[:] = warna
        campur = cv2.addWeighted(region, 1 - ALPHA_ISI, warna_img, ALPHA_ISI, 0)
        cv2.copyTo(campur, mask8, region)

    # jalur mobil: 2 jalur = tepi kiri..tengah ; 3 jalur = tengah..tepi kanan
    if mode == 3:
        a_mobil = tengah
        b_mobil = luar if luar is not None else (tengah + lebar if tengah is not None else None)
        r1 = luar
    else:
        a_mobil, b_mobil = kiri, tengah
        r1 = tengah

    # 1) jalur mobil (di antara garisnya)
    if a_mobil is not None and b_mobil is not None:
        lapis(mask_poligon(a_mobil, b_mobil), WARNA_JALUR_KIRI)

    # 2) bahu (mode 3) dan jalur kanan (di antara garisnya, sampai garis tepi luar)
    bahu8 = None
    if not hanya:
        if mode == 3 and tengah is not None:
            bahu8 = area_bahu(rumput_roi, kiri, tengah, y0, h, w, lv)
            lapis(bahu8, WARNA_BAHU)
        if r1 is not None and r2 is not None:      # jalur kanan hanya sampai garis tepi luar yang terdeteksi
            lapis(mask_poligon(r1, r2), WARNA_JALUR_KANAN)

    # 3) garis (sesuai mode tampilan)
    gl = garis_tampil(kiri, tengah, luar, mode, hanya, r2)
    tebal = max(2, int(round(w / 200)))
    for nama, x, warna, _ in gl:
        cv2.polylines(out, [pts(x)], False, warna, tebal if nama in ("kanan", "r2") else tebal + 1, cv2.LINE_AA)

    # 4) garis ROI (hanya bila ditampilkan)
    if p.tampil_roi:
        cv2.rectangle(out, (0, y0), (w - 1, h - 1), WARNA_ROI, 1, cv2.LINE_AA)
        persen = 100.0 * (h - y0) / h
        teks = f"ROI 40% bawah: y={y0}..{h} ({h - y0} dari {h} px = {persen:.0f}%)"
        tulis_teks(out, teks, (int(6 * s), h - int(6 * s)), 0.36 * s, WARNA_ROI, 1)

    # 5) nama bagian jalan
    if a_mobil is not None and b_mobil is not None:
        tulis_label(out, "JALUR KIRI", (a_mobil[k2] + b_mobil[k2]) / 2, lv[k2], s)
    if not hanya:
        if bahu8 is not None:
            baris = min(max(int(round(yl)) - y0, 0), hh - 1)
            kolom = np.nonzero(bahu8[baris])[0]
            if kolom.size:
                tulis_label(out, "BAHU", (kolom[0] + kolom[-1]) / 2, yl, s)
        if r1 is not None and r2 is not None:
            tulis_label(out, "JALUR KANAN", (r1[kk] + r2[kk]) / 2, yl, s)

    # 6) titik koordinat x,y
    if p.tampil_koordinat:
        gambar_titik(out, [(x, warna, sisi) for _, x, warna, sisi in gl], lv, s)

    # 7) mode debug: titik kandidat garis marka
    if debug and "kandidat" in hasil:
        for x, y in hasil["kandidat"]:
            cv2.circle(out, (int(x), int(y)), max(2, int(round(3 * s))), WARNA_KANDIDAT, -1)

    # 8) status dan legenda
    sumber = "otomatis" if p.jalur == "auto" else "manual"
    teks = f"Jalur: {mode} ({sumber})  |  Status: {hasil['status']}"
    if hanya:
        teks += "  |  Hanya jalur kiri"
    tulis_teks(out, teks, (int(8 * s), int(22 * s)), 0.5 * s, (255, 255, 255))
    gambar_legenda(out, mode, s, hanya)
    return out


# ============================================================
# ============================================================
#   KOORDINAT (JSON)
# ============================================================
def ke_json(hasil, waktu):
    """Hasil satu frame sebagai objek JSON. Titik dalam pixel frame yang diproses."""
    garis_json = {}
    for nama, info in hasil["garis"].items():
        if info["x"] is None:
            garis_json[nama] = None
            continue
        garis_json[nama] = {
            "status": info["status"],
            "titik": [{"x": int(round(x)), "y": int(round(y))}
                      for x, y in zip(info["x"], hasil["y"])],
        }
    return {"frame": hasil["frame"], "waktu": round(waktu, 3), "jumlah_jalur": hasil["mode"],
            "rasio_aspal_kanan": None if hasil["rasio_aspal"] is None else round(hasil["rasio_aspal"], 3),
            "status": hasil["status"], "garis": garis_json}


# ============================================================
#   MASUKAN: FOTO, VIDEO, DAN WEBCAM
# ============================================================
def ubah_lebar(frame, lebar):
    h0, w0 = frame.shape[:2]
    if w0 == lebar:
        return frame
    return cv2.resize(frame, (lebar, int(round(h0 * lebar / w0))), interpolation=cv2.INTER_AREA)


# ============================================================
#   KALIBRASI MANUAL (--kalibrasi)
# ============================================================
KALIB_NAMA = [
    ("kiri", "TEPI KIRI (kuning)", WARNA_PERAN["L1"]),
    ("tengah", "PEMISAH KIRI|KANAN (magenta)", WARNA_PERAN["R1"]),
    ("kanan", "TEPI KANAN (cyan)", WARNA_PERAN["R2"]),
]


def kalibrasi(frame, p):
    """Klik garis yang benar pada frame pertama. Tiap garis cukup 2 titik (lebih banyak = lebih teliti).
    Urutan: tepi kiri (biru), garis tengah (kuning), tepi kanan (magenta, boleh dilewati).
    Tombol: klik = tambah titik | u = hapus titik terakhir | n = lanjut | s = lewati garis ini |
            q = batal (kembali ke deteksi otomatis)."""
    h, w = frame.shape[:2]
    sk = KALIB_SKALA
    base = cv2.resize(frame, (w * sk, h * sk), interpolation=cv2.INTER_LINEAR)
    warna_kode = {kode: warna for kode, _, warna in KALIB_NAMA}
    selesai = {}
    keadaan = {"titik": [], "langkah": 0, "pesan": ""}

    def saat_klik(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and keadaan["langkah"] < len(KALIB_NAMA):
            keadaan["titik"].append((x / sk, y / sk))
            keadaan["pesan"] = ""

    cv2.namedWindow(KALIB_JUDUL, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(KALIB_JUDUL, saat_klik)
    batal = False
    while keadaan["langkah"] < len(KALIB_NAMA):
        kode, nama, warna = KALIB_NAMA[keadaan["langkah"]]
        img = base.copy()
        for k2, pts_k in selesai.items():
            if pts_k:
                arr = np.array([[int(x * sk), int(y * sk)] for x, y in pts_k], np.int32)
                cv2.polylines(img, [arr], False, warna_kode[k2], 3, cv2.LINE_AA)
        for x, y in keadaan["titik"]:
            cv2.circle(img, (int(x * sk), int(y * sk)), 6, warna, -1, cv2.LINE_AA)
        if len(keadaan["titik"]) >= 2:
            arr = np.array([[int(x * sk), int(y * sk)] for x, y in keadaan["titik"]], np.int32)
            cv2.polylines(img, [arr], False, warna, 2, cv2.LINE_AA)
        tulis_teks(img, f"Klik garis: {nama}", (12, 30), 0.8, (255, 255, 255))
        tulis_teks(img, "klik=titik  u=hapus  n=lanjut  s=lewati  q=batal",
                   (12, 60), 0.6, (255, 255, 255), 1)
        if keadaan["pesan"]:
            tulis_teks(img, keadaan["pesan"], (12, 90), 0.6, (0, 0, 255), 2)
        cv2.imshow(KALIB_JUDUL, img)
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(KALIB_JUDUL, cv2.WND_PROP_VISIBLE) < 1:
            batal = True                                  # jendela ditutup dengan tombol X
            break
        if key == ord("q"):
            batal = True
            break
        if key == ord("u") and keadaan["titik"]:
            keadaan["titik"].pop()
        elif key == ord("s"):
            selesai[kode] = None
            keadaan["titik"], keadaan["langkah"] = [], keadaan["langkah"] + 1
        elif key == ord("n"):
            if len(keadaan["titik"]) >= 2:
                selesai[kode] = list(keadaan["titik"])
                keadaan["titik"], keadaan["langkah"] = [], keadaan["langkah"] + 1
            else:
                keadaan["pesan"] = "Minimal 2 titik. Klik garis dulu."
    cv2.destroyWindow(KALIB_JUDUL)
    return None if batal else selesai


def terapkan_kalibrasi(hasil, p, w, h):
    """Pasang garis hasil klik sebagai awal pelacakan. Garis yang dilewati atau kurang dari
    2 titik tidak dipasang. Lebar awal diambil dari jarak garis yang diklik."""
    garis_map = {"kiri": p.tepi_kiri, "tengah": p.tengah, "kanan": p.tepi_kanan}
    dom = np.array([t_dari_y(ROI_ATAS * h, h), t_dari_y(Y_BAWAH * h, h)], dtype=np.float64)
    terpasang = []
    for kode, garis in garis_map.items():
        pts_k = hasil.get(kode)
        if not pts_k or len(pts_k) < 2:
            continue
        xs = np.array([q[0] for q in pts_k], dtype=np.float64)
        ys = np.array([q[1] for q in pts_k], dtype=np.float64)
        kuadrat = len(xs) >= 4 and (ys.max() - ys.min()) / h >= FIT_MIN_SPAN
        theta = _lstsq(t_dari_y(ys, h), xs, np.ones(len(xs)), kuadrat)
        garis.reset()
        garis._ganti(theta, dom)
        lv = Y_LEVELS * h                                  # Kalman diaktifkan dari garis yang diklik,
        garis.kf.langkah(garis.x_pada(lv, h), np.full(len(lv), KF_R_DETEKSI * w), w)  # agar tampil sebelum terdeteksi
        terpasang.append(kode)

    d_kt = None
    d_tk = None
    if "kiri" in terpasang and "tengah" in terpasang:
        d_kt = (p.tengah.x_ref(h) - p.tepi_kiri.x_ref(h)) / w
    if "kanan" in terpasang and "tengah" in terpasang:
        d_tk = (p.tepi_kanan.x_ref(h) - p.tengah.x_ref(h)) / w
    if d_tk is not None and LEBAR_JALUR_RENTANG[0] < d_tk < LEBAR_JALUR_RENTANG[1]:
        p.lebar[2] = d_tk                                 # tengah - kanan: lebar jalur
        if d_kt is not None and LEBAR_BAHU_RENTANG[0] < d_kt < LEBAR_BAHU_RENTANG[1]:
            p.lebar[3] = d_kt                             # kiri - tengah: lebar bahu (3 jalur)
    elif d_kt is not None and LEBAR_JALUR_RENTANG[0] < d_kt < LEBAR_JALUR_RENTANG[1]:
        p.lebar[2] = d_kt                                 # tanpa garis kanan: kiri - tengah = lebar jalur
    return terpasang


def kalibrasi_dari_frame(frame, p):
    h, w = frame.shape[:2]
    hasil = kalibrasi(frame, p)
    if hasil is None:
        print("Kalibrasi dibatalkan: memakai deteksi otomatis.")
        return
    terpasang = terapkan_kalibrasi(hasil, p, w, h)
    if terpasang:
        print("Kalibrasi diterapkan untuk:", ", ".join(terpasang))
    else:
        print("Kalibrasi tidak diterapkan: tidak ada garis dengan minimal 2 titik.")


def proses_foto(path, args, p):
    """Foto tunggal: diproses berulang agar pelacak stabil, lalu ditampilkan / disimpan."""
    frame = cv2.imread(path)
    if frame is None:
        print("Tidak bisa membuka foto:", path)
        return
    frame = ubah_lebar(frame, args.lebar)
    if args.kalibrasi and not args.tanpa_tampil:
        kalibrasi_dari_frame(frame, p)
    for _ in range(15):
        hasil = analisis(frame, p, args.debug)
    out = gambar(frame, hasil, p, args.debug)
    data = ke_json(hasil, 0.0)
    print(json.dumps(data, ensure_ascii=False))
    if args.koordinat:
        with open(args.koordinat, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    if args.save:
        cv2.imwrite(args.save, out)
        print("Tersimpan:", args.save)
    if not args.tanpa_tampil:
        cv2.namedWindow(JUDUL, cv2.WINDOW_NORMAL)
        cv2.imshow(JUDUL, out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def tangani_tombol(key, p, args):
    """Proses satu tombol. Mengembalikan 'keluar', 'jeda', atau None (tidak ada aksi jeda/keluar).
    Tombol lain (d, c, r, k, a, 2, 3) langsung mengubah pengaturan tampilan atau mode."""
    if key == ord("q"):
        return "keluar"
    if key in (ord("p"), ord(" ")):
        return "jeda"
    if key == ord("d"):
        args.debug = not args.debug
    elif key == ord("c"):
        p.tampil_koordinat = not p.tampil_koordinat
    elif key == ord("r"):
        p.tampil_roi = not p.tampil_roi
    elif key == ord("k"):
        p.hanya_kiri = not p.hanya_kiri
    elif key == ord("a"):
        p.jalur = "auto"
    elif key == ord("2"):
        p.jalur = "2"
    elif key == ord("3"):
        p.jalur = "3"
    return None


def tombol_layar(w, h):
    """Kotak tombol di pojok kanan atas, dalam pixel frame yang diproses:
    {nama: (x1, y1, x2, y2)}. Hanya untuk tampilan, tidak ikut tersimpan ke video."""
    s = w / 640.0
    bw, bh = int(140 * s), int(24 * s)
    pad = int(6 * s)
    x2 = w - pad
    x1 = x2 - bw
    return {"jeda": (x1, pad, x2, pad + bh),
            "bahu": (x1, 2 * pad + bh, x2, 2 * pad + 2 * bh)}


def tombol_terkena(ix, iy, w, h):
    """Nama tombol yang diklik (koordinat frame), atau None bila tidak ada tombol di situ."""
    for nama, (x1, y1, x2, y2) in tombol_layar(w, h).items():
        if x1 <= ix <= x2 and y1 <= iy <= y2:
            return nama
    return None


def gambar_tombol(img, p, jeda):
    """Gambar tombol PAUSE/LANJUT dan SEMBUNYIKAN/TAMPILKAN di layar."""
    h, w = img.shape[:2]
    s = w / 640.0
    kotak = tombol_layar(w, h)
    daftar = (("jeda", "LANJUT (p)" if jeda else "PAUSE (p)", (0, 0, 200) if jeda else (40, 40, 40)),
              ("bahu", "TAMPIL (k)" if p.hanya_kiri else "SEMBUNYI (k)",
               (0, 120, 0) if p.hanya_kiri else (40, 40, 40)))
    for nama, teks, latar in daftar:
        x1, y1, x2, y2 = kotak[nama]
        cv2.rectangle(img, (x1, y1), (x2, y2), latar, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
        fs = 0.45 * s
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        tulis_teks(img, teks, (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2), fs, (255, 255, 255), 1)


def tampilkan(img, kontrol, p, jeda):
    """Tampilkan frame di jendela beserta tombol di layar (tombol tidak ikut tersimpan)."""
    tayang = img.copy()
    h, w = tayang.shape[:2]
    kontrol.ukuran = (w, h)
    gambar_tombol(tayang, p, jeda)
    cv2.imshow(JUDUL, tayang)


class Kontrol:
    """Menerima klik mouse pada tombol di layar. Klik disimpan lalu diproses oleh loop utama."""

    def __init__(self):
        self.ukuran = (640, 480)
        self.klik = None

    def saat_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        ix, iy = self._ke_frame(x, y)
        self.klik = tombol_terkena(ix, iy, *self.ukuran)

    def _ke_frame(self, x, y):
        """Ubah koordinat jendela menjadi koordinat frame (jendela bisa diubah ukurannya)."""
        try:
            rx, ry, rw, rh = cv2.getWindowImageRect(JUDUL)
        except cv2.error:
            return x, y
        if rw <= 0 or rh <= 0:
            return x, y
        w, h = self.ukuran
        return (x - rx) * w / rw, (y - ry) * h / rh

    def ambil_klik(self):
        k, self.klik = self.klik, None
        return k


class PembacaTerbaru:
    """Membaca kamera di thread terpisah dan hanya menyimpan frame yang paling baru.
    Bila pemrosesan lebih lambat dari kamera, frame lama dibuang, sehingga tampilan
    tidak tertinggal (buffer OpenCV tidak menumpuk frame lama)."""

    def __init__(self, cap):
        self.cap = cap
        self.kunci = threading.Lock()
        self.frame = None
        self.baru = False
        self.selesai = False
        self.t = threading.Thread(target=self._baca, daemon=True)
        self.t.start()

    def _baca(self):
        while not self.selesai:
            ok, f = self.cap.read()
            if not ok:
                self.selesai = True
                break
            with self.kunci:
                self.frame = f
                self.baru = True

    def ambil(self):
        """Frame terbaru yang belum pernah diambil. Menunggu sebentar bila belum ada.
        Mengembalikan (False, None) bila kamera sudah berhenti."""
        while True:
            with self.kunci:
                if self.baru:
                    self.baru = False
                    return True, self.frame
                if self.selesai:
                    return False, None
            time.sleep(0.001)

    def tutup(self):
        self.selesai = True
        self.t.join(timeout=1.0)


def proses_video(args, p):
    """Video file atau webcam. Berhenti bila video habis, tombol q, atau durasi tercapai.
    Pause: tombol p / spasi, atau klik tombol PAUSE di layar. Saat pause, frame terakhir tetap
    tampil dan tombol k / SEMBUNYI tetap bisa dipakai. Waktu pause tidak dihitung, sehingga
    video tidak mengejar setelah dilanjutkan."""
    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        print("Tidak bisa membuka sumber:", args.source)
        return
    pembaca = None
    if is_cam:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        pembaca = PembacaTerbaru(cap)            # webcam: selalu ambil frame paling baru

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 < fps <= 240.0):
        fps = 30.0

    # --mulai: lompat ke posisi, dan proses 2 detik sebelumnya dulu (tanpa disimpan)
    # agar pelacak sudah stabil saat bagian yang diminta mulai tampil
    mulai_pem, n_pemanasan = 0.0, 0
    if args.mulai > 0 and not is_cam:
        mulai_pem = max(0.0, args.mulai - 2.0)
        cap.set(cv2.CAP_PROP_POS_MSEC, mulai_pem * 1000.0)
        n_pemanasan = int(round((args.mulai - mulai_pem) * fps))

    frame_pertama = None
    if args.kalibrasi and args.tanpa_tampil:
        print("--kalibrasi butuh jendela, jadi diabaikan bersama --tanpa-tampil.")
    elif args.kalibrasi:
        ok0, f0 = cap.read()
        if ok0:
            frame_pertama = ubah_lebar(f0, args.lebar)
            kalibrasi_dari_frame(frame_pertama, p)

    batas_waktu = args.mulai + args.durasi if args.durasi > 0 else None
    koor = open(args.koordinat, "w", encoding="utf-8") if args.koordinat else None
    writer = None
    kontrol = Kontrol()
    if not args.tanpa_tampil:
        cv2.namedWindow(JUDUL, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(JUDUL, kontrol.saat_mouse)

    idx = 0
    tersimpan = 0
    n_mode = {2: 0, 3: 0}
    n_status = {"normal": 0, "perkiraan": 0, "hilang": 0}
    t_mulai = time.perf_counter()
    jeda = False
    frame_tampil = None        # frame terakhir yang diproses (untuk ditampilkan ulang saat pause)
    hasil_tampil = None        # hasil analisis frame tersebut
    gambar_ulang = False

    while True:
        # ---- mode pause: tidak membaca frame baru, hanya menunggu tombol / klik
        if jeda:
            key = cv2.waitKey(30) & 0xFF
            aksi = tangani_tombol(key, p, args)
            klik = kontrol.ambil_klik()
            if klik == "jeda":
                aksi = "jeda"
            elif klik == "bahu":
                p.hanya_kiri = not p.hanya_kiri
            if key != 255 or klik is not None:
                gambar_ulang = True
            if aksi == "keluar":
                break
            if aksi == "jeda":                          # pause lagi: lanjut
                jeda = False
                # waktu dihitung kembali ke posisi video, bukan waktu nyata, agar tidak ngebut
                t_mulai = time.perf_counter() - (idx - n_pemanasan) / fps
                continue
            if gambar_ulang and hasil_tampil is not None:
                out = gambar(frame_tampil, hasil_tampil, p, args.debug)
                if not args.tanpa_tampil:
                    tampilkan(out, kontrol, p, jeda=True)
                gambar_ulang = False
            continue

        # ---- mode putar: baca dan proses frame berikutnya
        if frame_pertama is not None:
            ok, frame = True, frame_pertama
            frame_pertama = None
        else:
            ok, frame = pembaca.ambil() if pembaca is not None else cap.read()
        if not ok:
            break
        waktu = mulai_pem + idx / fps
        idx += 1
        if batas_waktu is not None and waktu >= batas_waktu:
            break

        frame = ubah_lebar(frame, args.lebar)
        hasil = analisis(frame, p, args.debug)
        if idx <= n_pemanasan:
            continue                                  # masa pemanasan: tidak disimpan / ditampilkan

        out = gambar(frame, hasil, p, args.debug)
        n_mode[hasil["mode"]] += 1
        n_status[hasil["status"]] += 1
        tersimpan += 1
        frame_tampil, hasil_tampil = frame, hasil

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (out.shape[1], out.shape[0]))
            writer.write(out)
        if koor is not None:
            koor.write(json.dumps(ke_json(hasil, waktu), ensure_ascii=False) + "\n")

        aksi, klik = None, None
        if not args.tanpa_tampil:
            tampilkan(out, kontrol, p, jeda=False)
            if not is_cam:                             # video file: ikuti kecepatan asli
                tunggu = (idx - n_pemanasan) / fps - (time.perf_counter() - t_mulai)
                if tunggu > 0:
                    time.sleep(tunggu)
            key = cv2.waitKey(1) & 0xFF
            aksi = tangani_tombol(key, p, args)
            klik = kontrol.ambil_klik()
        if klik == "jeda":
            aksi = "jeda"
        elif klik == "bahu":
            p.hanya_kiri = not p.hanya_kiri

        if aksi == "keluar":
            break
        if aksi == "jeda":
            jeda = True
            gambar_ulang = True

    if pembaca is not None:
        pembaca.tutup()
    cap.release()
    if writer is not None:
        writer.release()
    if koor is not None:
        koor.close()
    if not args.tanpa_tampil:
        cv2.destroyAllWindows()

    print(f"Frame diproses: {tersimpan} | jalur 2: {n_mode[2]} | jalur 3: {n_mode[3]} | "
          f"status normal/perkiraan/hilang: {n_status['normal']}/{n_status['perkiraan']}/{n_status['hilang']}")
    print(f"Lebar terpelajari (proporsi lebar frame): jalur {p.lebar[2]:.3f}, bahu {p.lebar[3]:.3f}")
    if args.save and tersimpan:
        print("Video hasil tersimpan:", args.save)
    if args.koordinat:
        print("Koordinat tersimpan:", args.koordinat)


def main():
    ap = argparse.ArgumentParser(
        description="Deteksi jalur dari video jalan (2 jalur: kiri-kanan; 3 jalur: bahu-kiri-kanan).")
    ap.add_argument("--source", default="video_jalan.mp4",
                    help="0 = webcam, path video (mis. video_jalan.mp4), atau path foto")
    ap.add_argument("--jalur", choices=["auto", "2", "3"], default="auto",
                    help="jumlah jalur: auto (otomatis), 2, atau 3")
    ap.add_argument("--lebar", type=int, default=LEBAR_PROSES,
                    help="lebar frame yang diproses (default 640)")
    ap.add_argument("--mulai", type=float, default=0.0,
                    help="(video) mulai dari detik ke-N")
    ap.add_argument("--durasi", type=float, default=0.0,
                    help="(video) proses N detik saja (0 = sampai habis)")
    ap.add_argument("--save", default="",
                    help="simpan hasil: file .mp4 (video) atau .jpg/.png (foto)")
    ap.add_argument("--koordinat", default="",
                    help="simpan koordinat tiap frame ke file .jsonl")
    ap.add_argument("--tanpa-tampil", action="store_true",
                    help="jangan buka jendela (untuk proses tanpa layar)")
    ap.add_argument("--debug", action="store_true",
                    help="tampilkan titik kandidat garis marka")
    ap.add_argument("--tanpa-koordinat", action="store_true",
                    help="sembunyikan titik koordinat x,y (tombol c = tampil/sembunyi)")
    ap.add_argument("--tampil-roi", action="store_true",
                    help="tampilkan garis ROI (tombol r = tampil/sembunyi; default tersembunyi)")
    ap.add_argument("--tampil-semua", action="store_true",
                    help="tampilkan juga bahu dan jalur kanan (default: tidak digambar, tetapi tetap dideteksi; tombol k = tampil/sembunyi)")
    ap.add_argument("--kalibrasi", action="store_true",
                    help="klik garis yang benar pada frame pertama, lalu garis itu yang dilacak (disarankan)")
    ap.add_argument("--tanpa-turunan", action="store_true",
                    help="jangan menurunkan garis yang tidak terlihat dari sisi lainnya (default: turunan aktif)")
    args = ap.parse_args()
    global TURUNAN_AKTIF
    TURUNAN_AKTIF = not args.tanpa_turunan

    p = Pelacak(jalur=args.jalur)
    p.tampil_koordinat = not args.tanpa_koordinat
    p.tampil_roi = args.tampil_roi
    p.hanya_kiri = not args.tampil_semua
    if args.source.lower().endswith(IMAGE_EXT):
        proses_foto(args.source, args, p)
    else:
        proses_video(args, p)


if __name__ == "__main__":
    main()