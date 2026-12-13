
"""
============================================================
                ADAPTIVE ROAD LANE DETECTION
============================================================

DESKRIPSI:
Program deteksi marka dan area jalan secara adaptif
menggunakan metode pengolahan citra digital.

METODE:
1. Region of Interest (ROI)
2. CIELAB Color Space
3. Gaussian Blur
4. CLAHE
5. Multi-scale Ridge Detection
6. Morphological Top-Hat
7. Canny Edge Detection
8. Probabilistic Hough Transform (HoughLinesP)
9. Connected Component Analysis
10. Adaptive Scanline
11. Huber IRLS
12. Polynomial Curve Fitting
13. Asphalt Corridor Segmentation
14. Geometric Lane Classification
15. Alpha-Beta Filter
16. Innovation Gating
17. Mode Hysteresis
18. Validated Reference Memory
19. Automatic Text Masking
20. Classical Object Guard
21. Adaptive Frame Processing

KONFIGURASI JALAN:
- Dua lajur kendaraan.
- Tiga area: bahu jalan, jalur kiri, jalur kanan.
- Empat lajur kendaraan: dua kiri dan dua kanan.
- Jalan lurus dan menikung.
- Marka solid, ganda dan putus-putus.

WARNA VISUALISASI:
Hijau  = Jalur kiri.
Merah  = Jalur kanan.
Oranye = Bahu jalan.
Kuning = Batas jalur kiri.
Ungu   = Pemisah arah lalu lintas.
Cyan   = Batas luar jalur kanan.
Biru   = Batas luar bahu jalan.
Putih  = Pembagi lajur searah.

============================================================
INSTALASI LIBRARY
============================================================

python -m pip install opencv-python numpy

============================================================
CARA PENGGUNAAN
============================================================

1. DETEKSI VIDEO OTOMATIS (REKOMENDASI)

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --deteksi-objek guard --lebar 640 --interval 3 --thread 4 --preview-lebar 800 --alpha 0.38 --beta 0.08

2. SIMPAN VIDEO DAN KOORDINAT TANPA PREVIEW

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --deteksi-objek guard --lebar 640 --interval 3 --thread 4 --alpha 0.38 --beta 0.08 --save output/hasil_deteksi.mp4 --koordinat output/koordinat.jsonl --tanpa-tampil

3. SIMPAN VIDEO SEKALIGUS MENAMPILKAN PREVIEW

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --lebar 640 --interval 3 --save output/hasil_deteksi.mp4 --koordinat output/koordinat.jsonl

4. PEMROSESAN LEBIH RINGAN

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --lebar 480 --interval 4 --thread 4 --preview-lebar 640

5. PEMROSESAN LEBIH DETAIL

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --lebar 800 --interval 2 --thread 4 --preview-lebar 800

6. SMOOTHING LEBIH HALUS

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --alpha 0.25 --beta 0.04

7. SMOOTHING LEBIH RESPONSIF

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --alpha 0.55 --beta 0.12

8. PENGUJIAN TIGA AREA / BAHU JALAN

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 30 --durasi 50 --warmup 0 --mode auto --tampil-semua --lebar 640 --interval 3

9. PENGUJIAN EMPAT LAJUR

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 234 --durasi 12 --warmup 0 --mode auto --tampil-semua --lebar 640 --interval 3

10. PENGUJIAN KHUSUS DUA LAJUR

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode 2 --tampil-semua

11. PENGUJIAN KHUSUS TIGA AREA

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode 3 --tampil-semua

12. PENGUJIAN KHUSUS EMPAT LAJUR

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode 4 --tampil-semua

13. WEBCAM LAPTOP

python deteksi_jalur_kiri.py --source 0 --mode auto --tampil-semua --lebar 480 --interval 3 --thread 4 --preview-lebar 640

14. WEBCAM EKSTERNAL

python deteksi_jalur_kiri.py --source 1 --mode auto --tampil-semua --lebar 480 --interval 3

15. REKAM HASIL WEBCAM

python deteksi_jalur_kiri.py --source 0 --mode auto --tampil-semua --lebar 480 --interval 3 --save output/hasil_webcam.mp4 --koordinat output/koordinat_webcam.jsonl

16. DETEKSI FOTO

python deteksi_jalur_kiri.py --source foto.jpg --mode auto --tampil-semua --save output/hasil_foto.jpg

17. DETEKSI JALUR KIRI SAJA

python deteksi_jalur_kiri.py --source video_jalan.mp4 --hanya-kiri

18. SIMPAN VIDEO TANPA TULISAN KOORDINAT

python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --tanpa-koordinat --save output/hasil_deteksi.mp4 --koordinat output/koordinat.jsonl --tanpa-tampil

19. MENAMPILKAN BANTUAN PARAMETER

python deteksi_jalur_kiri.py --help

============================================================
KETERANGAN PARAMETER
============================================================

--source          : Sumber foto, video atau webcam.
--mode            : auto, 2, 3 atau 4.
--alpha           : Koreksi posisi Alpha-Beta Filter.
--beta            : Koreksi kecepatan Alpha-Beta Filter.
--lebar           : Lebar resolusi pemrosesan.
--interval        : Interval pencarian kandidat global.
--thread          : Jumlah thread OpenCV.
--preview-lebar   : Lebar tampilan preview.
--mulai           : Detik awal pemrosesan.
--durasi          : Durasi pemrosesan dalam detik.
--warmup          : Waktu awal membangun history.
--tampil-semua    : Menampilkan seluruh area.
--hanya-kiri      : Menampilkan jalur kiri saja.
--deteksi-objek   : guard atau off.
--save            : Lokasi penyimpanan hasil.
--koordinat       : Penyimpanan koordinat JSONL.
--referensi       : Lokasi file referensi.
--tanpa-tampil    : Tidak menampilkan preview.
--tanpa-koordinat : Menyembunyikan tulisan koordinat.
--tanpa-bahu      : Menyembunyikan bahu jalan.
--tanpa-mask-kap  : Menonaktifkan mask kap kendaraan.
--tampil-roi      : Menampilkan batas ROI.
--debug           : Menampilkan mask deteksi.

============================================================
KONTROL KEYBOARD
============================================================

Q / ESC   : Keluar.
P / SPASI : Pause atau lanjutkan video.
C         : Koordinat on/off.
K         : Jalur kanan on/off.
B         : Bahu jalan on/off.
R         : ROI on/off.
D         : Debug mask on/off.
V         : Simpan referensi yang benar.

============================================================
REFERENCE MEMORY
============================================================

1. Jalankan program.
2. Cari hasil deteksi dua lajur yang benar.
3. Tekan P untuk pause.
4. Tekan V untuk menyimpan referensi yang valid.
5. Referensi disimpan pada referensi_jalur.json.

Referensi menyimpan deskripsi visual dan rasio geometris.
Koordinat lama tidak langsung disalin ke video baru.

============================================================
CATATAN
============================================================

- Tidak menggunakan EMA.
- Tidak menggunakan Kalman Filter.
- Tidak menggunakan HSV.
- Tidak menggunakan RANSAC.
- Tidak menggunakan Optical Flow.
- Tidak menggunakan YOLO.
- Tidak menggunakan Deep Learning.
- Tidak menggunakan pretrained model.

- Mode 3 merupakan tiga area, bukan tiga lajur kendaraan.
- Mode manual tetap memerlukan bukti marka yang valid.
- Semua frame file video tetap diproses.
- Resolusi dan FPS video hasil mengikuti sumber.
- Audio tidak disimpan oleh OpenCV.
- FPS hasil webcam mengikuti FPS kamera yang dilaporkan.
- Pemutaran rekaman webcam bisa lebih cepat dari waktu nyata.
- Program merupakan eksperimen pengolahan citra.
- Bukan sistem kendali kendaraan.
============================================================
"""


# ============================================================
# 1. IMPORT LIBRARY
# ============================================================

import argparse
import json
import time
import os

from pathlib import Path
from itertools import combinations
from collections import deque

# Mengurangi penggunaan thread matriks yang berlebihan.

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np


# ============================================================
# 2. KONFIGURASI PROGRAM
# ============================================================

TITLE = "Adaptive Road Lane Detection"

CLAHE = cv2.createCLAHE(
    2.0,
    (8, 4)
)

# Titik sampling kurva.

T = np.linspace(0, 1, 61)

Q = np.linspace(-.12, .65, 18)

# Warna garis dalam format BGR OpenCV.

COL = {
    "L": (0, 235, 255),
    "M": (255, 0, 255),
    "R": (255, 245, 0),
    "S": (255, 121, 41),
    "D1": (255, 255, 255),
    "D2": (255, 255, 255)
}

GREEN = (0, 220, 0)

RED = (96, 69, 255)

ORANGE = (32, 176, 255)


# ============================================================
# 3. FUNGSI DASAR
# ============================================================

def resize(f, w):

    h, b = f.shape[:2]

    if w == b:
        return f

    return cv2.resize(
        f,
        (w, round(h * w / b)),
        interpolation=(
            cv2.INTER_AREA
            if w < b
            else cv2.INTER_LINEAR
        )
    )


def y0(h):

    return round(.60 * (h - 1))


def ty(y, h):

    return (
        np.asarray(y) - y0(h)
    ) / max(1, h - 1 - y0(h))


def cy(t, h):

    return (
        y0(h)
        + np.asarray(t) * (h - 1 - y0(h))
    )


# Evaluasi polinomial menggunakan Horner's Method.

def cx(c, t):

    return (
        c[0] * t + c[1]
    ) * t + c[2]


def dist(a, b):

    return float(
        np.mean(
            abs(cx(a - b, Q))
        )
    )


def runs(r):

    x = np.flatnonzero(
        np.diff(
            np.r_[False, r > 0, False]
        )
    )

    return zip(
        x[::2],
        x[1::2]
    )


# ============================================================
# 4. REGION OF INTEREST DAN MASK KAP MOBIL
# ============================================================

def visible(h, w, hood):

    m = np.full(
        (h, w),
        255,
        np.uint8
    )

    # ROI visualisasi menggunakan 40% bagian bawah.

    m[:y0(h)] = 0

    if hood:

        p = np.array([
            (0, .985),
            (.10, .95),
            (.25, .90),
            (.40, .885),
            (.53, .885),
            (.65, .90),
            (.80, .94),
            (.94, .99),
            (1, 1),
            (0, 1)
        ])

        cv2.fillPoly(
            m,
            [
                np.rint(
                    p * [w - 1, h - 1]
                ).astype(np.int32)
            ],
            0
        )

    return m


# ============================================================
# 5. HUBER IRLS DAN POLYNOMIAL FITTING
# ============================================================

def fit(t, x, seed=None, tol=.010):

    t = np.asarray(t)

    x = np.asarray(x)

    if (
        len(t) < 7
        or np.ptp(t) < .15
    ):
        return None

    # Matriks polinomial orde dua.

    A = np.column_stack((
        t * t,
        t,
        np.ones(len(t))
    ))

    c = (
        np.linalg.lstsq(
            A,
            x,
            rcond=None
        )[0]

        if seed is None

        else seed.copy()
    )

    # Huber M-Estimation.
    # Iteratively Reweighted Least Squares.

    for _ in range(4):

        r = abs(A @ c - x)

        w = np.sqrt(
            np.minimum(
                1,
                .006 / np.maximum(r, 1e-6)
            )
        )

        c = np.linalg.lstsq(
            A * w[:, None],
            x * w,
            rcond=None
        )[0]

    ok = abs(A @ c - x) < tol

    if (
        ok.sum() < 7
        or np.ptp(t[ok]) < .15
        or abs(c[0]) > 2.2
    ):
        return None

    # Gunakan model linear jika dukungan
    # marka terlalu pendek untuk kurva.

    if np.ptp(t[ok]) < .32:

        c = np.r_[
            0.,
            np.polyfit(
                t[ok],
                x[ok],
                1
            )
        ]

    return c


# ============================================================
# 6. MODEL MARKA JALAN
# ============================================================

def mark(
    c,
    kind="marka",
    actual=True,
    q=0.
):

    return dict(
        c=np.asarray(c),
        kind=kind,
        actual=actual,
        q=float(q)
    )


# ============================================================
# 7. AUTOMATIC TEXT MASKING
# ============================================================

def title_mask(f):

    h, w = f.shape[:2]

    b, g, r = f.astype(
        np.int16
    ).transpose(2, 0, 1)

    a = np.zeros(
        (h, w),
        np.uint8
    )

    d = a.copy()

    # Mask tulisan Sekotong-Lembar.

    s = np.s_[
        round(.48 * h):round(.65 * h),
        round(.20 * w):round(.80 * w)
    ]

    a[s] = (
        (r > 100)
        & (b > 100)
        & (r - g > 45)
        & (b - g > 45)
    )[s]

    # Mask tulisan Lombok.

    s = np.s_[
        round(.63 * h):round(.81 * h),
        round(.33 * w):round(.68 * w)
    ]

    d[s] = (
        (b > 100)
        & (b - r > 40)
        & (b - g > 35)
    )[s]

    if (
        a.sum() > .001 * h * w
        and d.sum() > .001 * h * w
    ):

        return cv2.dilate(
            a | d,
            np.ones((9, 9), np.uint8)
        ) > 0

    return a.astype(bool) & False


# ============================================================
# 8. PREPROCESSING DAN PENCARIAN BUKTI MARKA
# ============================================================

class Evidence:

    def __init__(self, f, hood, guard):

        self.h, self.w = h, w = f.shape[:2]

        # Konversi ke CIELAB.

        self.lab = cv2.cvtColor(
            f,
            cv2.COLOR_BGR2LAB
        ).astype(np.float32)

        L, A, B = self.lab.transpose(2, 0, 1)

        # Gaussian Blur.

        g = cv2.GaussianBlur(
            L.astype(np.uint8),
            (3, 3),
            0
        )

        # Peningkatan kontras.

        self.eq = CLAHE.apply(g)

        # ROI pencarian marka lebih luas
        # daripada ROI visualisasi.

        self.vis = visible(h, w, hood) > 0

        self.vis[:y0(h)] = True

        self.vis[:round(.49 * h)] = False

        self.vis[round(.91 * h):] = False

        # Mengabaikan tulisan pembuka.

        self.vis &= ~title_mask(f)

        # ====================================================
        # 9. MULTI-SCALE RIDGE DETECTION
        # ====================================================

        z = g.astype(np.int16)

        ridge = np.zeros_like(z)

        # Mencari pusat marka yang lebih terang
        # daripada kedua sisi di sekitarnya.

        for k in (2, 4, 7, 11):

            d = np.zeros_like(z)

            d[:, k:-k] = (
                z[:, k:-k]

                - np.maximum(
                    z[:, :-2 * k],
                    z[:, 2 * k:]
                )
            )

            ridge = np.maximum(
                ridge,
                d
            )

        # ====================================================
        # 10. MORPHOLOGICAL TOP-HAT
        # ====================================================

        top = cv2.morphologyEx(
            g,
            cv2.MORPH_TOPHAT,
            np.ones(
                (
                    1,
                    max(13, round(.035 * w) | 1)
                ),
                np.uint8
            )
        )

        # ====================================================
        # 11. ANALISIS TEKSTUR
        # ====================================================

        tex = np.sqrt(
            np.maximum(
                0,

                cv2.blur(
                    L * L,
                    (9, 9)
                )

                - cv2.blur(
                    L,
                    (9, 9)
                ) ** 2
            )
        )

        # ====================================================
        # 12. ASPHALT CORRIDOR SEGMENTATION
        # ====================================================

        road = (
            (
                ((A - 128) / 19) ** 2

                + ((B - 121) / 29) ** 2

                < 1.21
            )

            & (L > 27)

            & (tex < 34)
        )

        self.road = cv2.morphologyEx(
            road.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones(
                (
                    3,
                    max(9, round(.04 * w) | 1)
                ),
                np.uint8
            )
        )

        self.road = cv2.morphologyEx(
            self.road,
            cv2.MORPH_OPEN,
            np.ones(
                (3, 5),
                np.uint8
            )
        )

        # ====================================================
        # 13. CLASSICAL OBJECT GUARD
        # ====================================================

        occ = (
            (
                (abs(A - 128) > 24)

                | (abs(B - 121) > 32)

                | (tex > 42)
            )

            & self.vis
        )

        occ = (

            cv2.morphologyEx(
                occ.astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8)
            )

            if guard

            else np.zeros_like(g)
        )

        near = cv2.dilate(
            self.road,
            np.ones((7, 31), np.uint8)
        ) > 0

        # ====================================================
        # 14. WHITE MARKING SEGMENTATION
        # ====================================================

        white = (
            (ridge >= 8)

            & (top >= 9)

            & (L > 48)

            & near

            & (abs(A - 128) < 21)

            & (B > 90)

            & (B < 152)

            & self.vis

            & (occ == 0)
        )

        self.mask = (
            white.astype(np.uint8) * 255
        )

        raw = L.astype(np.uint8)

        rt = cv2.morphologyEx(
            raw,
            cv2.MORPH_TOPHAT,
            np.ones(
                (
                    1,
                    max(13, round(.035 * w) | 1)
                ),
                np.uint8
            )
        )

        # Mask tambahan untuk marka solid.

        self.solid = (
            (
                (rt > 12)

                & (L > 95)

                & (np.hypot(A - 128, B - 128) < 23)

                & self.vis

                & near
            ).astype(np.uint8) * 255
        )

        white |= self.solid > 0

        self.mask = white.astype(np.uint8) * 255

        # ====================================================
        # 15. DOUBLE MARKING SCANLINE
        # ====================================================

        self.double_rows = []

        for yy in range(
            round(.50 * h),
            round(.91 * h),
            2
        ):

            xx = [

                (a + b - 1) / (2 * w)

                for a, b in runs(self.solid[yy])

                if (
                    3 <= a < b <= w - 3

                    and b - a <= max(
                        8,
                        .024 * w
                    )
                )
            ]

            self.double_rows.append((
                float(ty(yy, h)),
                np.asarray(xx)
            ))

        # ====================================================
        # 16. ADAPTIVE SCANLINE
        # ====================================================

        self.rows = []

        self.env = []

        prev = None

        for y in range(
            round(.49 * h),
            round(.91 * h),
            2
        ):

            t = float(ty(y, h))

            xs = []

            for a, b in runs(white[y]):

                if (
                    2 <= a < b <= w - 2

                    and b - a <= max(
                        8,
                        .025 * w
                    )
                ):

                    xs.append(
                        (a + b - 1) / (2 * w)
                    )

            self.rows.append((
                t,
                np.array(xs)
            ))

            if y < .56 * h:
                continue

            opts = []

            # =================================================
            # 17. ADAPTIVE ASPHALT TRACKING
            # =================================================

            for a, b in runs(self.road[y]):

                if b - a < .10 * w:
                    continue

                if prev is None:

                    if a > .85 * w or b < .25 * w:
                        continue

                    score = (

                        (b - a) / w

                        - .6 * abs(
                            (a + b) / (2 * w) - .56
                        )
                    )

                else:

                    pa, pb = prev

                    ov = max(
                        0,
                        min(b, pb) - max(a, pa)
                    )

                    if ov < .3 * min(
                        b - a,
                        pb - pa
                    ):
                        continue

                    score = (

                        (b - a) / w

                        + .6 * ov / max(
                            b - a,
                            pb - pa
                        )

                        - .5 * abs(
                            a + b - pa - pb
                        ) / w
                    )

                opts.append((
                    score,
                    a,
                    b
                ))

            if opts:

                _, a, b = max(opts)

                prev = (a, b)

                self.env.append((
                    t,
                    a / w,
                    b / w
                ))

        self.env = np.array(
            self.env
        ).reshape(-1, 3)

        # ====================================================
        # 18. VECTORIZED NUMPY
        # ====================================================

        self.t = np.array([
            t for t, x in self.rows
        ])

        n = max(
            [
                len(x)
                for t, x in self.rows
            ] + [1]
        )

        self.x = np.full(
            (len(self.t), n),
            np.inf
        )

        for i, (_, x) in enumerate(self.rows):

            self.x[i, :len(x)] = x


    # ========================================================
    # 19. PENCARIAN PUSAT MARKA TERDEKAT
    # ========================================================

    def nearest(self, c):

        err = abs(
            self.x - cx(c, self.t)[:, None]
        )

        j = err.argmin(1)

        i = np.arange(len(j))

        return (
            self.x[i, j],
            err[i, j]
        )


    # ========================================================
    # 20. VALIDASI DUKUNGAN MARKA
    # ========================================================

    def support(self, c, gate=.008):

        _, err = self.nearest(c)

        xx = np.rint(
            cx(c, self.t) * self.w
        ).astype(int)

        yy = np.rint(
            cy(self.t, self.h)
        ).astype(int)

        ok = (

            (xx >= 0)

            & (xx < self.w)

            & self.vis[
                yy,
                np.clip(
                    xx,
                    0,
                    self.w - 1
                )
            ]
        )

        hit = ok & (err < gate)

        return (

            hit,

            ok,

            float(
                hit.sum() / max(1, ok.sum())
            )
        )


    # ========================================================
    # 21. TRACKING MARKA ANTARFRAME
    # ========================================================

    def track(self, d, gate=.018):

        x, err = self.nearest(d["c"])

        ok = err < gate

        c = fit(
            self.t[ok],
            x[ok],
            d["c"]
        )

        if (
            c is None

            or dist(c, d["c"]) > .035
        ):
            return None

        hit, vis, q = self.support(c)

        return (
            mark(c, q=q)

            if hit.sum() >= 8

            else None
        )


    # ========================================================
    # 22. BATAS PERMUKAAN ASPAL
    # ========================================================

    def boundary(self, side):

        if len(self.env) < 12:
            return None

        t = self.env[:, 0]

        x = self.env[
            :,
            1 if side == "L" else 2
        ]

        ok = (
            (x > .012)
            & (x < .988)
        )

        c = fit(
            t[ok],
            x[ok],
            tol=.025
        )

        return (

            mark(
                c,
                "tepi aspal",
                True,
                .45
            )

            if c is not None

            else None
        )


    # ========================================================
    # 23. VALIDASI TRANSISI TEPI JALAN
    # ========================================================

    def border(self, c, side):

        t = np.linspace(
            -.05,
            .60,
            14
        )

        y = np.rint(
            cy(t, self.h)
        ).astype(int)

        x = np.rint(
            cx(c, t) * self.w
        ).astype(int)

        ok = (
            (x >= 10)

            & (x < self.w - 10)
        )

        if ok.sum() < 5:
            return 0.

        i = self.lab[
            y[ok],
            x[ok] - side * 8
        ]

        o = self.lab[
            y[ok],
            x[ok] + side * 8
        ]

        ci = np.hypot(
            i[:, 1] - 128,
            i[:, 2] - 121
        )

        co = np.hypot(
            o[:, 1] - 128,
            o[:, 2] - 121
        )

        return float(
            np.mean(

                (ci < 28)

                & (

                    (co > ci + 5)

                    | (
                        abs(
                            i[:, 0] - o[:, 0]
                        ) > 18
                    )
                )
            )
        )


    # ========================================================
    # 24. VALIDASI AREA ASPAL ANTAR MARKA
    # ========================================================

    def asphalt(self, a, b):

        t = np.linspace(
            -.10,
            .65,
            12
        )

        x = np.rint(
            (
                cx(a, t)[:, None]

                + cx(b - a, t)[:, None]

                * np.array([
                    .2,
                    .5,
                    .8
                ])

            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(
                cy(t, self.h)
            ).astype(int)[:, None],
            x.shape
        )

        ok = (
            (x >= 0)

            & (x < self.w)
        )

        if ok.sum() < 10:
            return 0.

        z = self.lab[
            y[ok],
            x[ok]
        ]

        return float(
            np.mean(

                (abs(z[:, 1] - 128) < 22)

                & (abs(z[:, 2] - 121) < 29)

                & (z[:, 0] > 28)
            )
        )


# ============================================================
# 25. CANNY DAN PROBABILISTIC HOUGH TRANSFORM
# ============================================================

def candidates(e, prior):

    h, w = e.h, e.w

    seeds = []

    # Canny digunakan untuk pencarian tepi.
    # Bukan untuk menentukan jumlah lajur.

    edge = cv2.bitwise_and(

        cv2.Canny(
            e.eq,
            45,
            110
        ),

        cv2.dilate(
            e.mask,
            np.ones((3, 3), np.uint8)
        )
    )

    # HoughLinesP sebagai kandidat garis awal.

    lines = cv2.HoughLinesP(
        edge,
        1,
        np.pi / 180,
        13,
        minLineLength=max(
            10,
            round(.035 * h)
        ),
        maxLineGap=10
    )

    if lines is not None:

        for x, y, X, Y in lines.reshape(-1, 4):

            if abs(Y - y) < 8:
                continue

            b = (

                (X - x) / w

                / (
                    ty(Y, h) - ty(y, h)
                )
            )

            if abs(b) < 3:

                seeds.append(
                    np.array([
                        0.,
                        b,
                        x / w - b * ty(y, h)
                    ])
                )

    # ========================================================
    # 26. CONNECTED COMPONENT ANALYSIS
    # ========================================================

    n, lab, stats, _ = (
        cv2.connectedComponentsWithStats(
            e.solid
        )
    )

    for i in np.argsort(
        -stats[1:, 4]
    )[:40] + 1:

        x, y, ww, hh, area = stats[i]

        if hh < 9:
            continue

        yy, xx = np.where(

            lab[
                y:y + hh,
                x:x + ww
            ] == i
        )

        u = np.unique(yy)

        if len(u) < 7:
            continue

        t = ty(
            u + y,
            h
        )

        v = np.array([

            np.median(
                xx[yy == k]
            ) + x

            for k in u

        ]) / w

        seeds.append(

            np.polyfit(
                t,
                v,
                2
            )

            if len(u) > 12

            else np.r_[
                0.,
                np.polyfit(t, v, 1)
            ]
        )

    # History dipakai sebagai kandidat awal.

    seeds.extend(

        d["c"]

        for d in prior.values()

        if (
            d is not None

            and d["kind"] != "tepi aspal"
        )
    )

    # ========================================================
    # 27. PENYARINGAN KANDIDAT
    # ========================================================

    ranked = []

    for c in seeds:

        if (
            not np.isfinite(c).all()

            or abs(c[0]) > 2.5
        ):
            continue

        _, r = e.nearest(c)

        score = (

            (r < .023).sum()

            + .4 * (r < .010).sum()
        )

        if score >= 8:

            ranked.append((
                score,
                c
            ))

    chosen = []

    out = []

    bins = {}

    # ========================================================
    # 28. ROBUST CURVE REFINEMENT
    # ========================================================

    for _, c in sorted(
        ranked,
        key=lambda a: -a[0]
    ):

        # Menghapus kandidat yang hampir sama.

        if any(
            dist(c, d) < .006

            for d in chosen
        ):
            continue

        # Menjaga distribusi kandidat
        # di berbagai bagian jalan.

        bucket = int(
            np.clip(
                cx(c, .25) * 10,
                0,
                9
            )
        )

        if bins.get(bucket, 0) >= 6:
            continue

        bins[bucket] = (
            bins.get(bucket, 0) + 1
        )

        chosen.append(c)

        # Koreksi kandidat menggunakan IRLS.

        for gate in (
            .024,
            .012
        ):

            x, err = e.nearest(c)

            ok = err < gate

            c = fit(
                e.t[ok],
                x[ok],
                c
            )

            if c is None:
                break

        if c is not None:

            hit, ok, q = e.support(c)

            if (

                hit.sum() >= 7

                and np.ptp(e.t[hit]) > .13

                and not any(

                    dist(
                        c,
                        d["c"]
                    ) < .007

                    for d in out
                )
            ):

                d = mark(
                    c,
                    q=q
                )

                d["hits"] = int(
                    hit.sum()
                )

                out.append(d)

        # Membatasi beban komputasi.

        if len(chosen) >= 36:
            break

    out = sorted(
        out,
        key=lambda d: -d["hits"]
    )

    selected = []

    bins = {}

    for d in out:

        bucket = int(
            np.clip(
                cx(d["c"], .25) * 10,
                0,
                9
            )
        )

        if bins.get(bucket, 0) >= 4:
            continue

        bins[bucket] = (
            bins.get(bucket, 0) + 1
        )

        selected.append(d)

    return selected[:20], edge


# ============================================================
# 29. GEOMETRIC CONSTRAINT
# ============================================================

def ordered(ds, gap=.012):

    return all(

        np.min(
            cx(
                b["c"] - a["c"],
                T
            )
        ) > gap

        for a, b in zip(
            ds,
            ds[1:]
        )
    )


def ratio(a, b, c):

    u = cx(
        b - a,
        Q
    )

    v = cx(
        c - b,
        Q
    )

    if min(
        u.min(),
        v.min()
    ) < .015:

        return False

    f = u / (u + v)

    return (

        .23 < f.min()

        and f.max() < .77

        and np.ptp(f) < .34
    )


# ============================================================
# 30. PENCARIAN KHUSUS EMPAT LAJUR
# ============================================================

def four_layout(e):

    h, w = e.h, e.w

    L, A, B = e.lab.transpose(
        2, 0, 1
    )

    u = L.astype(np.uint8)

    top = cv2.morphologyEx(
        u,
        cv2.MORPH_TOPHAT,
        np.ones(
            (
                1,
                max(11, round(.035 * w) | 1)
            ),
            np.uint8
        )
    )

    mask = (

        (np.hypot(A - 128, B - 128) < 23)

        & (L > 115)

        & (top > 14)

        & e.vis

    ).astype(np.uint8)

    mask[:round(.52 * h)] = 0

    n, lab, st, _ = (
        cv2.connectedComponentsWithStats(
            mask
        )
    )

    rows = []

    for y in range(
        round(.52 * h),
        round(.91 * h)
    ):

        x = np.array([

            (a + b - 1) / (2 * w)

            for a, b in runs(mask[y])

            if (

                a > 1

                and b < w - 1

                and b - a <= max(
                    8,
                    .025 * w
                )
            )
        ])

        rows.append((
            float(ty(y, h)),
            x
        ))

    t = np.array([
        v for v, _ in rows
    ])

    n = max(
        [
            len(x)
            for _, x in rows
        ] + [1]
    )

    xx = np.full(
        (len(t), n),
        np.inf
    )

    for j, (_, x) in enumerate(rows):

        xx[j, :len(x)] = x

    def nearest(c):

        r = abs(
            xx - cx(c, t)[:, None]
        )

        i = r.argmin(1)

        j = np.arange(len(t))

        return (
            xx[j, i],
            r[j, i]
        )

    ds = []

    # ========================================================
    # 31. KANDIDAT MARKA SOLID PANJANG
    # ========================================================

    for i in np.argsort(
        -st[1:, 4]
    )[:35] + 1:

        x, y, ww, hh, area = st[i]

        if (

            hh < .055 * h

            or area < .00012 * w * h
        ):
            continue

        yy, xs = np.where(

            lab[
                y:y + hh,
                x:x + ww
            ] == i
        )

        uy = np.unique(yy)

        ts = ty(
            uy + y,
            h
        )

        X = np.array([

            np.median(
                xs[yy == j]
            ) + x

            for j in uy

        ]) / w

        if len(ts) < 8:
            continue

        c = np.polyfit(
            ts,
            X,
            2
        )

        lo = ts.min()

        hi = ts.max()

        for _ in range(2):

            v, r = nearest(c)

            ok = (

                (r < .012)

                & (t >= lo - .11)

                & (t <= hi + .11)
            )

            if ok.sum() < 8:
                break

            ts = t[ok]

            X = v[ok]

            lo = ts.min()

            hi = ts.max()

            c = np.polyfit(
                ts,
                X,
                2
            )

            # Huber IRLS.

            M = np.column_stack((
                ts * ts,
                ts,
                np.ones(len(ts))
            ))

            for j in range(4):

                sw = np.sqrt(
                    np.minimum(
                        1,

                        .004 / np.maximum(
                            abs(M @ c - X),
                            1e-6
                        )
                    )
                )

                c = np.linalg.lstsq(

                    M * sw[:, None],

                    X * sw,

                    rcond=None

                )[0]

        if (

            hi - lo < .17

            or abs(c[0]) > 2.5

            or lo > .08
        ):
            continue

        q = len(ts) / max(
            1,

            cy(hi, h) - cy(lo, h) + 1
        )

        if (

            q < .65

            or any(

                dist(
                    c,
                    d["c"]
                ) < .016

                for d in ds
            )
        ):
            continue

        ds.append(

            dict(
                mark(c, q=q),
                lo=lo,
                hi=hi
            )
        )

    # ========================================================
    # 32. DETEKSI PEMBAGI PUTUS-PUTUS
    # ========================================================

    def divide(a, b):

        g = cx(
            b - a,
            t
        )

        p = cx(
            (a + b) / 2,
            t
        )

        x, r = nearest(
            (a + b) / 2
        )

        ok = (

            (t > -.16)

            & (t < .40)

            & (g > .045)

            & (p > .03)

            & (p < .97)
        )

        hit = (

            ok

            & (
                r < np.maximum(
                    .008,
                    .12 * g
                )
            )
        )

        n = hit.sum()

        q = n / max(
            1,
            ok.sum()
        )

        if (
            n < max(5, .018 * h)

            or q > .86
        ):
            return None, 0

        j = np.flatnonzero(hit)

        groups = sum(

            len(z) >= 3

            for z in np.split(

                j,

                np.where(

                    np.diff(j) > max(
                        2,
                        .018 * h
                    )

                )[0] + 1
            )
        )

        if groups < 1:
            return None, 0

        r = float(
            np.clip(

                np.median(

                    (
                        x[hit]

                        - cx(
                            a,
                            t[hit]
                        )
                    )

                    / g[hit]
                ),

                .38,
                .62
            )
        )

        return (

            mark(
                a + r * (b - a),
                "estimasi pembagi",
                False,
                q
            ),

            groups
        )

    best = None

    score = -1

    # ========================================================
    # 33. VALIDASI KONFIGURASI EMPAT LAJUR
    # ========================================================

    for l, m, r in combinations(

        sorted(
            ds,
            key=lambda d: cx(d["c"], 0)
        ),

        3
    ):

        a, b, c = [

            d["c"]

            for d in (l, m, r)
        ]

        if (

            l["hi"] < .44

            or m["hi"] < .23

            or r["hi"] < .035

            or max(
                l["lo"],
                m["lo"],
                r["lo"]
            ) > -.025
        ):
            continue

        if (

            not ordered(
                [l, m, r],
                .015
            )

            or not ratio(a, b, c)

            or cx(c - a, .2) < .40
        ):
            continue

        if min(
            e.asphalt(a, b),
            e.asphalt(b, c)
        ) < .76:

            continue

        d1, g1 = divide(a, b)

        d2, g2 = divide(b, c)

        if (

            d1 is None

            or d2 is None

            or g1 + g2 < 3
        ):
            continue

        s = (

            7.5

            + l["q"]

            + m["q"]

            + r["q"]

            + d1["q"]

            + d2["q"]
        )

        if s > score:

            best = {

                "L": l,

                "D1": d1,

                "M": m,

                "D2": d2,

                "R": r
            }

            score = s

    return best, score


# ============================================================
# 34. GEOMETRIC LANE CLASSIFICATION
# ============================================================

def classify(e, ds):

    # Pemilihan konfigurasi berdasarkan bukti
    # marka, geometri dan permukaan aspal.

    out = {}

    score = {}

    edgeL = e.boundary("L")

    edgeR = e.boundary("R")

    def put(mode, items, s):

        if s > score.get(mode, -1):

            out[mode] = items

            score[mode] = s

    # ========================================================
    # 35. DOUBLE MARKING VERIFICATION
    # ========================================================

    pairs = []

    L = e.lab[:, :, 0]

    for d in ds[:12]:

        a = []

        b = []

        t = []

        for u, xs in e.double_rows:

            if (

                not -.08 < u < .76

                or len(xs) < 2
            ):
                continue

            opts = []

            y = round(
                cy(u, e.h)
            )

            pred = cx(
                d["c"],
                u
            )

            for x, z in zip(
                xs[:-1],
                xs[1:]
            ):

                if (

                    not max(
                        3 / e.w,
                        .004
                    ) < z - x < .036

                    or abs(
                        (x + z) / 2 - pred
                    ) > .022
                ):
                    continue

                i = round(x * e.w)

                j = round(z * e.w)

                # Memastikan terdapat celah gelap
                # di antara dua pusat marka.

                if (

                    min(
                        L[y, i],
                        L[y, j]
                    )

                    - L[
                        y,
                        (i + j) // 2
                    ]

                ) >= 8:

                    opts.append((

                        abs(
                            (x + z) / 2 - pred
                        ),

                        x,

                        z
                    ))

            if opts:

                _, x, z = min(opts)

                t.append(u)

                a.append(x)

                b.append(z)

        if (

            len(t) < 14

            or np.ptp(t) < .27
        ):
            continue

        ca = fit(
            t,
            a,
            tol=.008
        )

        cb = fit(
            t,
            b,
            tol=.008
        )

        if (
            ca is None

            or cb is None
        ):
            continue

        g = cx(

            cb - ca,

            np.linspace(
                0,
                .65,
                15
            )
        )

        if (

            g.min() > .0015

            and g.max() < .05

            and np.mean(

                (
                    abs(
                        cx(ca, np.array(t)) - a
                    ) < .006
                )

                & (
                    abs(
                        cx(cb, np.array(t)) - b
                    ) < .006
                )

            ) > .80

            and not any(

                dist(
                    cb,
                    p[0]["c"]
                ) < .012

                for p in pairs
            )
        ):

            pairs.append((

                mark(
                    cb,
                    q=.75
                ),

                len(t)
            ))

    # ========================================================
    # 36. PEMILIHAN KANDIDAT BATAS JALAN
    # ========================================================

    ds = sorted(
        ds,
        key=lambda d: cx(d["c"], .25)
    )

    left = ds + (
        [edgeL]
        if edgeL
        else []
    )

    right = ds + (
        [edgeR]
        if edgeR
        else []
    )

    # ========================================================
    # 37. KLASIFIKASI DUA LAJUR
    # ========================================================

    for l in left:

        a = l["c"]

        bl = e.border(
            a,
            -1
        )

        if (

            bl < .25

            and l is not edgeL
        ):
            continue

        if (

            edgeL is not None

            and dist(
                a,
                edgeL["c"]
            ) > .15

            and bl < .65
        ):
            continue

        for m in ds:

            b = m["c"]

            g = cx(
                b - a,
                Q
            )

            if (

                g.min() < .025

                or g.max() > .95
            ):
                continue

            road = e.asphalt(
                a,
                b
            )

            if road < .68:
                continue

            for r in right:

                c = r["c"]

                if (

                    not ratio(
                        a,
                        b,
                        c
                    )

                    or not ordered([
                        l,
                        m,
                        r
                    ])
                ):
                    continue

                br = e.border(
                    c,
                    1
                )

                if (

                    br < .25

                    and r is not edgeR
                ):
                    continue

                ar = e.asphalt(
                    b,
                    c
                )

                if ar < .64:
                    continue

                s = (

                    l["q"]

                    + m["q"]

                    + r["q"]

                    + 1.5 * bl

                    + 1.5 * br

                    + road

                    + ar

                    + .8 * min(
                        cx(c - a, .45),
                        .8
                    )
                )

                put(

                    2,

                    {
                        "L": l,
                        "M": m,
                        "R": r
                    },

                    s
                )

            # Apabila batas kanan berada di luar frame,
            # tidak perlu membuat garis fiktif.

            if (

                cx(b, .65) > .83

                and bl > .26
            ):

                put(

                    2,

                    {
                        "L": l,
                        "M": m
                    },

                    l["q"]

                    + m["q"]

                    + bl

                    + road

                    - .3
                )

    # ========================================================
    # 38. PEMULIHAN MARKA TENGAH PUTUS-PUTUS
    # ========================================================

    for l in left:

        a = l["c"]

        bl = e.border(
            a,
            -1
        )

        if bl < .45:
            continue

        for r in right:

            c = r["c"]

            br = e.border(
                c,
                1
            )

            if (

                br < .45

                or not ordered(
                    [l, r],
                    .09
                )
            ):
                continue

            m = (a + c) / 2

            hit, ok, q = e.support(
                m,
                .018
            )

            if (

                hit.sum() < 5

                or e.asphalt(a, c) < .80
            ):
                continue

            x, err = e.nearest(m)

            valid = err < .018

            z = fit(

                e.t[valid],

                x[valid],

                m
            )

            if (

                z is not None

                and ratio(a, z, c)

                and dist(z, m) < .035
            ):

                m = z

            d = mark(
                m,
                "estimasi pembagi",
                False,
                q
            )

            put(

                2,

                {
                    "L": l,
                    "M": d,
                    "R": r
                },

                l["q"]

                + r["q"]

                + bl

                + br

                + q

                + 1.7
            )

    # ========================================================
    # 39. KLASIFIKASI TIGA AREA / BAHU JALAN
    # ========================================================
    #
    # S = batas luar bahu.
    # L = batas jalur kiri.
    # M = pemisah arah.
    # R = batas jalur kanan.
    #
    # ========================================================

    for l, n in pairs:

        a = l["c"]

        for sh in left:

            s = sh["c"]

            g = cx(
                a - s,
                Q
            )

            # Validasi lebar bahu.

            if (

                g.min() < .045

                or np.median(g) < .10

                or g.max() > .95
            ):
                continue

            bl = e.border(
                s,
                -1
            )

            if (

                sh is not edgeL

                and bl < .18
            ):
                continue

            if (

                edgeL is not None

                and dist(
                    s,
                    edgeL["c"]
                ) > .22
            ):
                continue

            # Memastikan bahu merupakan area
            # permukaan jalan yang sesuai.

            if e.asphalt(s, a) < .65:
                continue

            for m in ds:

                b = m["c"]

                gap = cx(
                    b - a,
                    Q
                )

                if (

                    gap.min() < .030

                    or gap.max() > .95

                    or not ordered([
                        sh,
                        l,
                        m
                    ])
                ):
                    continue

                road = e.asphalt(
                    a,
                    b
                )

                if road < .70:
                    continue

                base = (

                    2.3

                    + min(n / 30, 1)

                    + l["q"]

                    + m["q"]

                    + sh["q"]

                    + bl

                    + road
                )

                # Bahu dan kiri dapat ditampilkan
                # walaupun batas kanan belum valid.

                if cx(b, .72) > .73:

                    put(

                        3,

                        {
                            "S": sh,
                            "L": l,
                            "M": m
                        },

                        base
                    )

                for r in right:

                    c = r["c"]

                    if (

                        not ratio(
                            a,
                            b,
                            c
                        )

                        or not ordered([
                            sh,
                            l,
                            m,
                            r
                        ])
                    ):
                        continue

                    br = e.border(
                        c,
                        1
                    )

                    ar = e.asphalt(
                        b,
                        c
                    )

                    if (

                        ar < .65

                        or (

                            r is not edgeR

                            and br < .15

                            and cx(c, .4) < .96
                        )
                    ):
                        continue

                    put(

                        3,

                        {
                            "S": sh,
                            "L": l,
                            "M": m,
                            "R": r
                        },

                        base

                        + r["q"]

                        + br

                        + ar
                    )

    # ========================================================
    # 40. KLASIFIKASI EMPAT LAJUR
    # ========================================================

    solid = [

        d

        for d in ds

        if d["q"] >= .48
    ]

    # Pemeriksaan pembagi lajur searah.

    def divider(a, b):

        t = np.array([
            u for u, x in e.double_rows
        ])

        g = cx(
            b - a,
            t
        )

        c = (a + b) / 2

        pred = cx(
            c,
            t
        )

        x = np.array([

            xs[
                np.argmin(
                    abs(xs - p)
                )
            ]

            if len(xs)

            else np.inf

            for p, (_, xs) in zip(
                pred,
                e.double_rows
            )
        ])

        err = abs(
            x - pred
        )

        ok = (

            (g > .035)

            & (pred > .025)

            & (pred < .975)

            & (t > -.16)

            & (t < .52)
        )

        hit = (

            ok

            & (
                err < np.maximum(
                    .008,
                    .15 * g
                )
            )
        )

        count = hit.sum()

        q = count / max(
            1,
            ok.sum()
        )

        yy = np.rint(
            cy(t, e.h)
        ).astype(int)

        ix = np.rint(
            np.clip(

                np.where(
                    np.isfinite(x),
                    x,
                    0
                ) * e.w,

                0,

                e.w - 1
            )
        ).astype(int)

        # Memerlukan bukti marka terang,
        # untuk mengurangi kandidat bayangan.

        hit &= e.lab[
            yy,
            ix,
            0
        ] > 135

        count = hit.sum()

        q = count / max(
            1,
            ok.sum()
        )

        if (

            count < 5

            or not .12 < q < .82
        ):
            return None, 0

        groups = sum(

            len(g) >= 2

            for g in np.split(

                np.flatnonzero(hit),

                np.where(

                    np.diff(
                        np.flatnonzero(hit)
                    ) > 2

                )[0] + 1
            )
        )

        if groups < 1:
            return None, 0

        r = float(
            np.clip(

                np.median(

                    (
                        x[hit]

                        - cx(
                            a,
                            t[hit]
                        )
                    )

                    / g[hit]
                ),

                .35,

                .65
            )
        )

        return (

            mark(
                a + r * (b - a),
                "estimasi pembagi",
                False,
                q
            ),

            groups
        )

    # ========================================================
    # 41. VALIDASI LIMA BATAS EMPAT LAJUR
    # ========================================================

    for l, m, r in combinations(
        solid,
        3
    ):

        a, b, c = [

            d["c"]

            for d in (l, m, r)
        ]

        if (

            not ratio(a, b, c)

            or not ordered([
                l,
                m,
                r
            ])
        ):
            continue

        # Prioritaskan konfigurasi bahu apabila
        # bukti tiga area sudah ditemukan.

        if 3 in out:
            continue

        if (

            edgeL is not None

            and dist(
                a,
                edgeL["c"]
            ) > .15
        ):
            continue

        if (

            min(
                cx(b - a, .2),
                cx(c - b, .2)
            ) < .12

            or cx(c - a, .2) < .43
        ):
            continue

        bl = e.border(
            a,
            -1
        )

        br = e.border(
            c,
            1
        )

        if (

            min(bl, br) < .20

            or min(
                e.asphalt(a, b),
                e.asphalt(b, c)
            ) < .75
        ):
            continue

        d1, g1 = divider(
            a,
            b
        )

        d2, g2 = divider(
            b,
            c
        )

        if (

            d1 is None

            or d2 is None

            or g1 + g2 < 3
        ):
            continue

        put(

            4,

            {
                "L": l,
                "D1": d1,
                "M": m,
                "D2": d2,
                "R": r
            },

            7.5

            + l["q"]

            + m["q"]

            + r["q"]

            + bl

            + br

            + d1["q"]

            + d2["q"]
        )

    # Pencarian alternatif empat lajur.

    if 3 not in out:

        q, s = four_layout(e)

        if q is not None:

            put(
                4,
                q,
                s
            )

    return out, score


# ============================================================
# 42. KONFIGURASI ALPHA-BETA FILTER
# ============================================================

# Tiga titik kontrol pada ketinggian tetap.

ANCHOR = np.array([
    0.,
    .35,
    .70
])

MATRIX = np.linalg.inv(
    np.column_stack((
        ANCHOR ** 2,
        ANCHOR,
        np.ones(3)
    ))
)

# Identitas setiap garis berdasarkan konfigurasi.

ORDER = {

    2: [
        "L",
        "M",
        "R"
    ],

    3: [
        "S",
        "L",
        "M",
        "R"
    ],

    4: [
        "L",
        "D1",
        "M",
        "D2",
        "R"
    ]
}


# ============================================================
# 43. ALPHA-BETA FILTER
# ============================================================

class AlphaBeta:

    def __init__(self, d):

        # Posisi awal.

        self.x = cx(
            d["c"],
            ANCHOR
        )

        # Kecepatan perubahan posisi awal.

        self.v = np.zeros(3)

        self.age = 0.

        self.last = d.copy()


    def update(
        self,
        d,
        dt,
        alpha,
        beta
    ):

        # ====================================================
        # 44. PREDIKSI POSISI
        # ====================================================

        pred = (
            self.x
            + self.v * dt
        )

        self.age += dt

        if d is not None:

            z = cx(
                d["c"],
                ANCHOR
            )

            # Residual pengukuran.

            r = z - pred

            # =================================================
            # 45. INNOVATION GATING
            # =================================================

            # Kandidat yang berubah terlalu jauh
            # tidak langsung diterima.

            if np.max(abs(r)) < .095:

                # Koreksi posisi.

                self.x = (
                    pred
                    + alpha * r
                )

                # Koreksi kecepatan.

                self.v = np.clip(

                    self.v

                    + beta * r / dt,

                    -.55,

                    .55
                )

                self.age = 0.

                self.last = d.copy()

                return dict(

                    d,

                    c=MATRIX @ self.x
                )

        # ====================================================
        # 46. PREDIKSI MARKA HILANG SEMENTARA
        # ====================================================

        self.x = pred

        # Redam kecepatan ketika pengukuran hilang.

        self.v *= .85

        # Prediksi tidak boleh dipertahankan
        # terlalu lama tanpa pengukuran.

        if self.age > .18:
            return None

        return mark(

            MATRIX @ self.x,

            "prediksi Alpha-Beta",

            False,

            self.last["q"]
        )


# ============================================================
# 47. VALIDATED REFERENCE MEMORY
# ============================================================

class Memory:

    def __init__(self, path):

        self.path = Path(path)

        self.data = []

        try:

            for d in json.loads(

                self.path.read_text(
                    encoding="utf8"
                )
            ):

                v = np.asarray(
                    d["descriptor"]
                )

                r = float(
                    d["ratio"]
                )

                if (

                    v.shape == (144,)

                    and np.isfinite(v).all()

                    and .3 <= r <= .7
                ):

                    self.data.append((
                        v,
                        r
                    ))

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            pass


    def find(self, v):

        if not self.data:
            return None

        a, r = min(

            self.data,

            key=lambda d: np.mean(
                abs(v - d[0])
            )
        )

        return (

            r

            if np.mean(
                abs(v - a)
            ) < .075

            else None
        )


    def save(self, v, r):

        # Membatasi jumlah referensi.

        self.data = (

            self.data + [(v, r)]

        )[-150:]

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        tmp = self.path.with_suffix(
            ".tmp"
        )

        tmp.write_text(

            json.dumps([

                dict(
                    descriptor=a.tolist(),
                    ratio=b
                )

                for a, b in self.data
            ]),

            encoding="utf8"
        )

        tmp.replace(self.path)


# ============================================================
# 48. SIMILAR SCENE RECOGNITION
# ============================================================

def descriptor(f):

    h, w = f.shape[:2]

    g = cv2.cvtColor(

        f,

        cv2.COLOR_BGR2GRAY

    )[

        round(.4 * h):round(.86 * h),

        round(.12 * w):round(.88 * w)
    ]

    v = cv2.resize(

        g,

        (16, 9),

        interpolation=cv2.INTER_AREA

    ).astype(float)

    return (

        np.clip(

            (
                v - v.mean()
            )

            / max(
                15.,
                v.std()
            ),

            -3,

            3
        )

        / 6 + .5

    ).ravel()


# ============================================================
# 49. VALIDASI MODEL KONFIGURASI
# ============================================================

def valid_model(mode, p):

    if (

        mode not in ORDER

        or not all(
            k in p
            for k in ("L", "M")
        )
    ):
        return False

    # Tiga area harus memiliki batas bahu.

    if (
        mode == 3

        and "S" not in p
    ):
        return False

    # Empat lajur harus memiliki lima batas.

    if (

        mode == 4

        and not all(
            k in p
            for k in ORDER[4]
        )
    ):
        return False

    ds = [

        p[k]

        for k in ORDER[mode]

        if k in p
    ]

    # Mencegah garis bersilangan.

    return (

        ordered(
            ds,
            .008
        )

        and all(

            np.isfinite(
                d["c"]
            ).all()

            and abs(
                d["c"][0]
            ) < 3

            for d in ds
        )
    )


# ============================================================
# 50. ADAPTIVE LANE DETECTOR
# ============================================================

class LaneDetector:

    def __init__(self, a, fps):

        self.a = a

        self.fps = fps

        self.mem = Memory(
            a.referensi
        )

        self.reset()

        self.gray = None

        self.i = 0

        self.ref = None


    def reset(self):

        self.mode = None

        self.pending = None

        self.count = 0

        self.filters = {}

        self.last = {}

        self.age = 0.

        self.last_scan = -999


    # ========================================================
    # 51. DETEKSI SETIAP FRAME
    # ========================================================

    def detect(self, f):

        self.i += 1

        dt = 1 / self.fps

        self.age += dt

        self.ref = None

        g = cv2.resize(

            cv2.cvtColor(
                f,
                cv2.COLOR_BGR2GRAY
            ),

            (64, 36)
        )

        # ====================================================
        # 52. SCENE CHANGE PROTECTION
        # ====================================================

        if (

            self.gray is not None

            and np.mean(

                cv2.absdiff(
                    g,
                    self.gray
                )

            ) > 35
        ):

            self.reset()

        self.gray = g

        e = Evidence(

            f,

            not self.a.tanpa_mask_kap,

            self.a.deteksi_objek == "guard"
        )

        # ====================================================
        # 53. ADAPTIVE FRAME PROCESSING
        # ====================================================

        # Pencarian global hanya dilakukan
        # sesuai interval atau ketika tracking hilang.

        scan = (

            self.i - self.last_scan
            >= self.a.interval

            or not self.last
        )

        obs = {}

        mask = e.mask

        raw = None

        # ====================================================
        # 54. PENCARIAN KONFIGURASI JALAN
        # ====================================================

        if scan:

            self.last_scan = self.i

            ds, edge = candidates(

                e,

                self.last
            )

            opts, scores = classify(

                e,

                ds
            )

            # Mode manual untuk pengujian.

            if self.a.mode != "auto":

                opts = {

                    k: v

                    for k, v in opts.items()

                    if k == int(self.a.mode)
                }

            # Memastikan kandidat lolos validasi.

            opts = {

                k: v

                for k, v in opts.items()

                if valid_model(k, v)
            }

            raw = (

                max(

                    opts,

                    key=lambda k: scores[k]
                )

                if opts

                else None
            )

            # =================================================
            # 55. MODE HYSTERESIS
            # =================================================

            if (

                raw == self.mode

                and raw is not None
            ):

                self.pending = None

                self.count = 0

                self.age = 0.

                obs = opts[raw]

            elif raw is not None:

                self.count = (

                    self.count + 1

                    if raw == self.pending

                    else 1
                )

                self.pending = raw

                # Mode awal dapat langsung digunakan.
                #
                # Perpindahan mode membutuhkan
                # beberapa konfirmasi pencarian.

                need = (

                    1

                    if self.mode is None

                    else (

                        4

                        if (
                            self.mode == 3
                            and raw == 4
                        )

                        else (
                            3 if raw == 2 else 2
                        )
                    )
                )

                if self.count >= need:

                    self.mode = raw

                    self.pending = None

                    self.count = 0

                    # Reset filter jika konfigurasi
                    # identitas marka berubah.

                    self.filters = {}

                    self.last = {}

                    self.age = 0.

                    obs = opts[raw]

                elif self.mode in opts:

                    obs = opts[
                        self.mode
                    ]

                    self.age = 0.

            else:

                self.pending = None

                self.count = 0

        if self.mode is None:

            return (

                {},

                None,

                "validasi marka",

                mask
            )

        # ====================================================
        # 56. LIGHTWEIGHT HISTORICAL TRACKING
        # ====================================================

        for k, d in self.last.items():

            if k in obs:
                continue

            # Tracking batas aspal.

            if (

                d["kind"] == "tepi aspal"

                and k in (
                    "S",
                    "L",
                    "R"
                )
            ):

                z = e.boundary(

                    "L"

                    if k in ("L", "S")

                    else "R"
                )

                if (

                    z is not None

                    and dist(
                        z["c"],
                        d["c"]
                    ) < .045
                ):

                    obs[k] = z

            # Tracking marka kendaraan.

            elif k not in (
                "D1",
                "D2"
            ):

                z = e.track(d)

                if z is not None:

                    obs[k] = z

        # ====================================================
        # 57. REFERENCE MEMORY RECOVERY
        # ====================================================

        v = descriptor(f)

        if (

            self.mode == 2

            and "L" in obs

            and "R" in obs

            and "M" not in obs
        ):

            r = self.mem.find(v)

            if r is not None:

                c = (

                    obs["L"]["c"]

                    + r * (

                        obs["R"]["c"]

                        - obs["L"]["c"]
                    )
                )

                hit, ok, q = e.support(

                    c,

                    .018
                )

                # Referensi hanya dipakai jika
                # ada piksel pendukung.

                if hit.sum() >= 5:

                    obs["M"] = mark(

                        c,

                        "estimasi referensi",

                        False,

                        q
                    )

        # ====================================================
        # 58. TRACKING PEMBAGI EMPAT LAJUR
        # ====================================================

        if self.mode == 4:

            for key, a, b in [

                ("D1", "L", "M"),

                ("D2", "M", "R")
            ]:

                if (

                    key in obs

                    or not all(

                        k in obs

                        for k in (a, b)
                    )

                    or not all(

                        k in self.last

                        for k in (a, b, key)
                    )
                ):
                    continue

                aa = self.last[a]["c"]

                bb = self.last[b]["c"]

                r = float(
                    np.clip(

                        cx(

                            self.last[key]["c"] - aa,

                            .3
                        )

                        / max(

                            .015,

                            cx(
                                bb - aa,
                                .3
                            )
                        ),

                        .35,

                        .65
                    )
                )

                c = (

                    obs[a]["c"]

                    + r * (

                        obs[b]["c"]

                        - obs[a]["c"]
                    )
                )

                hit, ok, q = e.support(

                    c,

                    .015
                )

                if hit.sum() >= 4:

                    obs[key] = mark(

                        c,

                        "estimasi pembagi",

                        False,

                        q
                    )

        # ====================================================
        # 59. ALPHA-BETA TEMPORAL SMOOTHING
        # ====================================================

        result = {}

        for k in ORDER[
            self.mode
        ]:

            d = obs.get(k)

            if k not in self.filters:

                if d is not None:

                    self.filters[k] = AlphaBeta(
                        d
                    )

                    result[k] = d

            else:

                z = self.filters[k].update(

                    d,

                    dt,

                    self.a.alpha,

                    self.a.beta
                )

                if z is not None:

                    result[k] = z

                elif d is not None:

                    # Reakuisisi jika prediksi lama
                    # telah melewati batas waktu.

                    self.filters[k] = AlphaBeta(
                        d
                    )

                    result[k] = d

        # ====================================================
        # 60. VALIDASI HASIL SMOOTHING
        # ====================================================

        if (

            self.age > .45

            or not valid_model(

                self.mode,

                result
            )
        ):

            self.last = {}

            self.filters = {}

            if self.age > .45:

                self.mode = None

            return (

                {},

                None,

                "validasi ulang",

                mask
            )

        self.last = result

        # ====================================================
        # 61. VALIDATED REFERENCE UPDATE
        # ====================================================

        if (

            self.mode == 2

            and all(

                k in obs

                and obs[k]["actual"]

                and obs[k]["q"] > .35

                for k in (
                    "L",
                    "M",
                    "R"
                )
            )
        ):

            a, b, c = [

                obs[k]["c"]

                for k in (
                    "L",
                    "M",
                    "R"
                )
            ]

            r = float(
                np.median(

                    cx(
                        b - a,
                        Q
                    )

                    / cx(
                        c - a,
                        Q
                    )
                )
            )

            if .3 <= r <= .7:

                self.ref = (
                    v,
                    r
                )

        # ====================================================
        # 62. STATUS DETEKSI
        # ====================================================

        status = {

            2: "2 lajur",

            3: "3 area - bahu",

            4: "4 lajur"

        }[self.mode]

        if any(

            not d["actual"]

            for d in result.values()
        ):

            status += " / estimasi"

        if "R" not in result:

            status += " / kanan belum valid"

        return (

            result,

            self.mode,

            status,

            mask
        )


# ============================================================
# 63. KONVERSI KOORDINAT X DAN Y
# ============================================================

def points(
    d,
    h,
    w,
    t=T
):

    return np.rint(

        np.column_stack((

            cx(
                d["c"],
                t
            ) * w,

            cy(
                t,
                h
            )
        ))

    ).astype(np.int32)


def coords(
    d,
    h,
    w,
    hood
):

    vis = visible(
        h,
        w,
        hood
    )

    return [

        [
            int(x),
            int(y)
        ]

        for x, y in points(

            d,

            h,

            w,

            np.linspace(
                .03,
                .96,
                9
            )
        )

        if (

            0 <= x < w

            and 0 <= y < h

            and vis[y, x]
        )
    ]


# ============================================================
# 64. CONTINUOUS OVERLAY VISUALIZATION
# ============================================================

def draw(
    f,
    p,
    mode,
    status,
    mask,
    a,
    original=None
):

    h, w = f.shape[:2]

    oh, ow = original or (
        h,
        w
    )

    hood = not a.tanpa_mask_kap

    vis = visible(
        h,
        w,
        hood
    )

    out = f.copy()

    scale = w / 1280

    # ========================================================
    # 65. TEKS TANPA BACKGROUND HITAM
    # ========================================================

    def text(
        msg,
        x,
        y,
        col=(255, 255, 255),
        size=.75,
        th=2,
        center=False
    ):

        fs = max(
            .30,
            size * scale
        )

        th = max(
            1,
            round(th * scale)
        )

        (tw, hh), base = cv2.getTextSize(

            msg,

            cv2.FONT_HERSHEY_SIMPLEX,

            fs,

            th
        )

        if center:

            x -= tw / 2

        cv2.putText(

            out,

            msg,

            (

                int(
                    np.clip(
                        x,
                        2,
                        max(2, w - tw - 2)
                    )
                ),

                int(
                    np.clip(
                        y,
                        hh + 2,
                        h - base - 2
                    )
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            fs,

            col,

            th,

            cv2.LINE_AA
        )

    # ========================================================
    # 66. DEBUG MASK
    # ========================================================

    if a.debug:

        out[

            cv2.resize(

                mask,

                (w, h),

                interpolation=cv2.INTER_NEAREST

            ) > 0

        ] = (0, 0, 255)

    if mode is not None:

        # ====================================================
        # 67. OVERLAY EMPAT LAJUR
        # ====================================================

        if mode == 4:

            regions = [

                (
                    "L",
                    "D1",
                    GREEN,
                    "KIRI 1"
                ),

                (
                    "D1",
                    "M",
                    GREEN,
                    "KIRI 2"
                ),

                (
                    "M",
                    "D2",
                    RED,
                    "KANAN 1"
                ),

                (
                    "D2",
                    "R",
                    RED,
                    "KANAN 2"
                )
            ]

            keys = ORDER[4]

        # ====================================================
        # 68. OVERLAY DUA LAJUR
        # ====================================================

        else:

            regions = [

                (
                    "L",
                    "M",
                    GREEN,
                    "JALUR KIRI"
                ),

                (
                    "M",
                    "R",
                    RED,
                    "JALUR KANAN"
                )
            ]

            keys = [
                "L",
                "M",
                "R"
            ]

        # ====================================================
        # 69. OVERLAY TIGA AREA / BAHU JALAN
        # ====================================================

        if (

            mode == 3

            and not a.tanpa_bahu
        ):

            regions.insert(

                0,

                (
                    "S",
                    "L",
                    ORANGE,
                    "BAHU JALAN"
                )
            )

            keys = [
                "S"
            ] + keys

        # Hanya menampilkan jalur kiri.

        if not a.tampil_semua:

            regions = [

                r

                for r in regions

                if r[2] == GREEN
            ]

            keys = [

                k

                for k in keys

                if k in (
                    "L",
                    "D1",
                    "M"
                )
            ]

        layer = out.copy()

        area = np.zeros(

            (h, w),

            np.uint8
        )

        labels = []

        # ====================================================
        # 70. PEMBENTUKAN POLYGON OVERLAY
        # ====================================================

        for l, r, c, msg in regions:

            if (

                l not in p

                or r not in p
            ):
                continue

            poly = np.vstack((

                points(
                    p[l],
                    h,
                    w
                ),

                points(
                    p[r],
                    h,
                    w
                )[::-1]
            ))

            cv2.fillPoly(

                layer,

                [poly],

                c
            )

            cv2.fillPoly(

                area,

                [poly],

                255
            )

            # =================================================
            # 71. POSISI LABEL JALUR
            # =================================================

            for t in (

                .46,

                .32,

                .18,

                .60
            ):

                x1 = max(

                    0,

                    cx(
                        p[l]["c"],
                        t
                    ) * w
                )

                x2 = min(

                    w - 1,

                    cx(
                        p[r]["c"],
                        t
                    ) * w
                )

                x = round(
                    (x1 + x2) / 2
                )

                y = round(
                    cy(t, h)
                )

                tw = cv2.getTextSize(

                    msg,

                    cv2.FONT_HERSHEY_SIMPLEX,

                    max(
                        .3,
                        .85 * scale
                    ),

                    max(
                        1,
                        round(3 * scale)
                    )

                )[0][0]

                if (

                    x2 - x1 > tw + 8

                    and 0 <= x < w

                    and vis[y, x]
                ):

                    labels.append((
                        msg,
                        x,
                        y
                    ))

                    break

        # ====================================================
        # 72. OVERLAY UTUH
        # ====================================================

        # Mask objek dan teks tidak digunakan
        # untuk membuat lubang pada overlay.

        cv2.copyTo(

            cv2.addWeighted(

                out,

                .35,

                layer,

                .65,

                0
            ),

            area & vis,

            out
        )

        layer = out.copy()

        ct = []

        # ====================================================
        # 73. VISUALISASI GARIS SOLID
        # ====================================================

        for k in keys:

            if k not in p:
                continue

            d = p[k]

            col = COL[k]

            cv2.polylines(

                layer,

                [
                    points(
                        d,
                        h,
                        w
                    )
                ],

                False,

                col,

                max(
                    2,
                    round(4 * scale)
                ),

                cv2.LINE_AA
            )

            # =================================================
            # 74. TITIK DAN TULISAN KOORDINAT
            # =================================================

            if not a.tanpa_koordinat:

                for ox, oy in coords(

                    d,

                    oh,

                    ow,

                    hood
                ):

                    x = round(
                        ox * w / ow
                    )

                    y = round(
                        oy * h / oh
                    )

                    if (

                        0 <= x < w

                        and 0 <= y < h

                        and vis[y, x]
                    ):

                        cv2.circle(

                            layer,

                            (x, y),

                            max(
                                2,
                                round(4 * scale)
                            ),

                            col,

                            -1,

                            cv2.LINE_AA
                        )

                        ct.append((

                            f"{ox},{oy}",

                            x + 7,

                            y - 4,

                            col
                        ))

        cv2.copyTo(

            layer,

            vis,

            out
        )

        # Label putih tanpa background hitam.

        for msg, x, y in labels:

            text(

                msg,

                x,

                y,

                size=.85,

                th=3,

                center=True
            )

        # Koordinat mengikuti warna garis.

        for msg, x, y, col in ct:

            text(

                msg,

                x,

                y,

                col,

                .49
            )

    # ========================================================
    # 75. VISUALISASI REGION OF INTEREST
    # ========================================================

    if a.tampil_roi:

        cv2.line(

            out,

            (
                0,
                y0(h)
            ),

            (
                w - 1,
                y0(h)
            ),

            COL["R"],

            2
        )

    # ========================================================
    # 76. STATUS DETEKSI
    # ========================================================

    text(

        "Status: " + status,

        .08 * w,

        .06 * h
    )

    return out


# ============================================================
# 77. MAIN PROGRAM
# ============================================================

def main():

    ap = argparse.ArgumentParser(

        description=TITLE
    )

    # Sumber dan lokasi penyimpanan.

    for k, v in [

        (
            "source",
            "video_jalan.mp4"
        ),

        (
            "save",
            ""
        ),

        (
            "koordinat",
            ""
        ),

        (
            "referensi",
            "referensi_jalur.json"
        )
    ]:

        ap.add_argument(

            "--" + k,

            default=v
        )

    # ========================================================
    # 78. PARAMETER PERFORMA
    # ========================================================

    for k, v in [

        ("lebar", 640),

        ("interval", 3),

        ("thread", 4),

        ("preview-lebar", 800)
    ]:

        ap.add_argument(

            "--" + k,

            type=int,

            default=v
        )

    # Durasi dan parameter Alpha-Beta Filter.

    for k, v in [

        ("mulai", 0.),

        ("durasi", 0.),

        ("warmup", 3.),

        ("alpha", .38),

        ("beta", .08)
    ]:

        ap.add_argument(

            "--" + k,

            type=float,

            default=v
        )

    # ========================================================
    # 79. PARAMETER VISUALISASI
    # ========================================================

    for k in (

        "tanpa-tampil",

        "tanpa-koordinat",

        "tampil-roi",

        "tanpa-mask-kap",

        "tanpa-bahu",

        "debug"
    ):

        ap.add_argument(

            "--" + k,

            action="store_true"
        )

    group = ap.add_mutually_exclusive_group()

    group.add_argument(

        "--tampil-semua",

        dest="tampil_semua",

        action="store_true"
    )

    group.add_argument(

        "--hanya-kiri",

        dest="tampil_semua",

        action="store_false"
    )

    ap.set_defaults(
        tampil_semua=True
    )

    # ========================================================
    # 80. MODE KLASIFIKASI JALAN
    # ========================================================

    ap.add_argument(

        "--mode",

        choices=[
            "auto",
            "2",
            "3",
            "4"
        ],

        default="auto"
    )

    ap.add_argument(

        "--deteksi-objek",

        choices=[
            "guard",
            "off"
        ],

        default="guard"
    )

    a = ap.parse_args()

    # ========================================================
    # 81. VALIDASI PARAMETER
    # ========================================================

    if (

        min(
            a.lebar,
            a.preview_lebar
        ) < 320

        or min(
            a.interval,
            a.thread
        ) < 1

        or min(
            a.mulai,
            a.durasi,
            a.warmup
        ) < 0

        or not (

            0 < a.alpha <= 1

            and 0 < a.beta < 4 - 2 * a.alpha
        )
    ):

        ap.error(
            "Parameter tidak valid"
        )

    photo = Path(
        a.source
    ).suffix.lower() in (

        ".jpg",

        ".jpeg",

        ".png",

        ".bmp",

        ".webp",

        ".tif",

        ".tiff"
    )

    cam = a.source.isdigit()

    if (

        (photo or cam)

        and a.mulai
    ):

        ap.error(
            "--mulai hanya untuk video"
        )

    # ========================================================
    # 82. KONFIGURASI WEBCAM
    # ========================================================

    if cam:

        # Mask kap otomatis nonaktif pada webcam.

        a.tanpa_mask_kap = True

    paths = [

        Path(x).resolve()

        for x in (

            a.source,

            a.save,

            a.koordinat,

            a.referensi
        )

        if x
    ]

    # Mencegah video sumber tertimpa.

    if len(set(paths)) != len(paths):

        ap.error(
            "Nama file harus berbeda"
        )

    # Optimasi CPU.

    cv2.setNumThreads(
        a.thread
    )

    cap = None

    writer = None

    jf = None

    total = 0

    paused = False

    start = time.monotonic()

    try:

        # ====================================================
        # 83. MEMBUKA SUMBER FOTO
        # ====================================================

        if photo:

            f = cv2.imread(
                a.source
            )

            fps = 30.

            idx = 0

            target = 0

            if f is None:

                raise RuntimeError(
                    "Foto tidak dapat dibuka"
                )

        # ====================================================
        # 84. MEMBUKA VIDEO ATAU WEBCAM
        # ====================================================

        else:

            cap = cv2.VideoCapture(

                int(a.source)

                if cam

                else a.source
            )

            if not cap.isOpened():

                raise RuntimeError(
                    "Sumber tidak dapat dibuka"
                )

            # Mengurangi antrean webcam
            # jika didukung oleh backend kamera.

            if cam:

                cap.set(

                    cv2.CAP_PROP_BUFFERSIZE,

                    1
                )

            fps = cap.get(
                cv2.CAP_PROP_FPS
            )

            fps = (

                fps

                if 1 < fps < 241

                else 30.
            )

            target = round(
                a.mulai * fps
            )

            idx = max(

                0,

                target

                - round(
                    a.warmup * fps
                )
            )

            if idx:

                cap.set(

                    cv2.CAP_PROP_POS_FRAMES,

                    idx
                )

        # Inisialisasi detektor.

        d = LaneDetector(
            a,
            fps
        )

        # ====================================================
        # 85. PERSIAPAN FILE OUTPUT
        # ====================================================

        if a.save:

            Path(a.save).parent.mkdir(

                parents=True,

                exist_ok=True
            )

        if a.koordinat:

            Path(a.koordinat).parent.mkdir(

                parents=True,

                exist_ok=True
            )

            jf = open(

                a.koordinat,

                "w",

                encoding="utf8"
            )

        if not a.tanpa_tampil:

            cv2.namedWindow(

                TITLE,

                cv2.WINDOW_NORMAL
            )

        print(

            TITLE,

            "| FPS sumber:",

            fps,

            "| mulai proses",

            flush=True
        )

        # ====================================================
        # 86. LOOP PEMROSESAN FRAME
        # ====================================================

        while (

            not a.durasi

            or total < round(
                a.durasi * fps
            )
        ):

            if not photo:

                ok, f = cap.read()

                if not ok:
                    break

            # Perkecil resolusi pemrosesan,
            # bukan resolusi video hasil.

            small = resize(

                f,

                a.lebar
            )

            p, mode, status, mask = d.detect(
                small
            )

            # Warmup history.

            if idx < target:

                idx += 1

                continue

            h, w = f.shape[:2]

            out = None

            # =================================================
            # 87. PENYIMPANAN VIDEO DAN FOTO
            # =================================================

            if a.save:

                out = draw(

                    f,

                    p,

                    mode,

                    status,

                    mask,

                    a
                )

                if photo:

                    if not cv2.imwrite(

                        a.save,

                        out
                    ):

                        raise RuntimeError(
                            "Gagal menyimpan foto"
                        )

                else:

                    if writer is None:

                        writer = cv2.VideoWriter(

                            a.save,

                            cv2.VideoWriter_fourcc(
                                *"mp4v"
                            ),

                            fps,

                            (w, h)
                        )

                        if not writer.isOpened():

                            raise RuntimeError(
                                "Gagal membuka VideoWriter"
                            )

                    # Seluruh frame tetap disimpan.

                    writer.write(out)

            # =================================================
            # 88. PENYIMPANAN KOORDINAT JSONL
            # =================================================

            if jf:

                lines = {

                    k: dict(

                        jenis=z["kind"],

                        aktual=z["actual"],

                        titik=coords(

                            z,

                            h,

                            w,

                            not a.tanpa_mask_kap
                        )
                    )

                    for k, z in p.items()
                }

                jf.write(

                    json.dumps(

                        dict(

                            frame=idx,

                            waktu=idx / fps,

                            mode=mode,

                            status=status,

                            garis=lines
                        )

                    ) + "\n"
                )

            total += 1

            idx += 1

            stop = False

            # =================================================
            # 89. MONITORING KECEPATAN
            # =================================================

            if (

                total == 1

                or total % 60 == 0
            ):

                print(

                    "Frame:",

                    total,

                    "| FPS proses:",

                    round(

                        total / max(

                            .01,

                            time.monotonic() - start
                        ),

                        1
                    ),

                    "|",

                    status,

                    flush=True
                )

            # =================================================
            # 90. PREVIEW DAN KONTROL KEYBOARD
            # =================================================

            if not a.tanpa_tampil:

                while True:

                    cv2.imshow(

                        TITLE,

                        draw(

                            resize(

                                f,

                                min(
                                    w,
                                    a.preview_lebar
                                )
                            ),

                            p,

                            mode,

                            status,

                            mask,

                            a,

                            (h, w)
                        )
                    )

                    k = cv2.waitKey(

                        30

                        if paused or photo

                        else 1

                    ) & 255

                    # Keluar dari program.

                    if (

                        k in (
                            ord("q"),
                            27
                        )

                        or cv2.getWindowProperty(

                            TITLE,

                            cv2.WND_PROP_VISIBLE

                        ) < 1
                    ):

                        stop = True

                        break

                    # Pause dan lanjut.

                    if k in (
                        ord("p"),
                        32
                    ):

                        paused = not paused

                    # Tampilkan koordinat.

                    if k == ord("c"):

                        a.tanpa_koordinat = (
                            not a.tanpa_koordinat
                        )

                    # Tampilkan jalur kanan.

                    if k == ord("k"):

                        a.tampil_semua = (
                            not a.tampil_semua
                        )

                    # Tampilkan bahu jalan.

                    if k == ord("b"):

                        a.tanpa_bahu = (
                            not a.tanpa_bahu
                        )

                    # Tampilkan ROI.

                    if k == ord("r"):

                        a.tampil_roi = (
                            not a.tampil_roi
                        )

                    # Debug mask.

                    if k == ord("d"):

                        a.debug = not a.debug

                    # =========================================
                    # 91. SIMPAN REFERENSI
                    # =========================================

                    if k == ord("v"):

                        if d.ref is not None:

                            d.mem.save(
                                *d.ref
                            )

                            print(

                                "Referensi tersimpan",

                                flush=True
                            )

                        else:

                            print(

                                "Referensi belum valid",

                                flush=True
                            )

                    if (

                        not paused

                        and not photo
                    ):

                        break

            if stop or photo:

                break

    # ========================================================
    # 92. MENUTUP RESOURCE
    # ========================================================

    finally:

        if cap is not None:

            cap.release()

        if writer is not None:

            writer.release()

        if jf is not None:

            jf.close()

        if not a.tanpa_tampil:

            cv2.destroyAllWindows()

    print(

        "Selesai. Frame:",

        total
    )


# ============================================================
# 93. MENJALANKAN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
