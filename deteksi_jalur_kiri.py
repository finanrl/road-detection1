
"""
ADAPTIVE ROAD LANE DETECTION + EMA - VALIDASI PER LAJUR

Metode:
- Segmentasi koridor aspal CIELAB
- Multi-scale Ridge Detection
- Top-Hat Transformation
- CLAHE
- Canny Edge Detection
- Probabilistic Hough Transform
- Connected Components
- Huber IRLS
- Validasi marka ganda dan putus-putus
- Foreground Masking
- Occlusion Handling
- Adaptive EMA multikomponen

Mode 2 = dua lajur kendaraan.
Mode 3 = bahu beraspal + dua lajur kendaraan.
Mode 4 = empat lajur kendaraan.

Warna:
- Hijau: jalur kiri
- Merah: jalur kanan
- Oranye: bahu jalan
- Kuning: batas kiri
- Ungu: marka tengah
- Cyan: batas kanan
- Biru: batas bahu
- Putih: pembagi lajur searah

INSTALASI:
python -m pip install opencv-python numpy

VIDEO:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --mode auto --tampil-semua --lebar 640 --interval 3 --thread 4 --preview-lebar 800 --smoothing adaptive-ema

SIMPAN VIDEO:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --tampil-semua --deteksi-objek guard --lebar 640 --interval 3 --thread 4 --preview-lebar 800 --save output/hasil_deteksi.mp4 --koordinat output/koordinat.jsonl --tanpa-tampil

RINGAN:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --lebar 480 --interval 5 --preview-lebar 640

DETAIL:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --lebar 800 --interval 2

WEBCAM:
python deteksi_jalur_kiri.py --source 0 --lebar 480 --interval 4

WEBCAM USB:
python deteksi_jalur_kiri.py --source 1 --lebar 480

REKAM WEBCAM:
python deteksi_jalur_kiri.py --source 0 --save output/webcam.mp4 --koordinat output/webcam.jsonl

FOTO:
python deteksi_jalur_kiri.py --source foto.jpg --save output/foto.jpg

UJI BAHU:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 30 --durasi 50

UJI EMPAT LAJUR:
python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 234 --durasi 12

BANTUAN:
python deteksi_jalur_kiri.py --help

Kontrol keyboard:
Q / ESC : Keluar
P / Spasi : Jeda
C : Koordinat
K : Jalur kanan
B : Bahu
R : ROI
D : Debug
A : Mask aspal
V : Simpan referensi dua lajur yang valid

Semua frame video diproses dengan resolusi dan FPS asli, tanpa audio.

Mask aspal dan penghalang merupakan metode heuristik,
bukan model klasifikasi kendaraan.

Tanpa HSV, RANSAC, Kalman Filter, Alpha-Beta Filter,
Optical Flow, YOLO, maupun Deep Learning.

Kode telah diuji pada sampel video.
Seluruh video belum diproses ulang menggunakan revisi terakhir.
Webcam belum diuji secara langsung.
Program ini untuk eksperimen pengolahan citra,
bukan sistem kendali kendaraan.
"""

import argparse
import json
import time
import os

from pathlib import Path
from itertools import combinations

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2
import numpy as np

# ============================================================
# KONFIGURASI DASAR
# ============================================================

TITLE = 'Adaptive Road Lane Detection'

CLAHE = cv2.createCLAHE(2.0, (8, 4))

T = np.linspace(0, 1, 61)
Q = np.linspace(-.12, .65, 18)

COL = {
    'L': (0, 235, 255),
    'M': (255, 0, 255),
    'R': (255, 245, 0),
    'S': (255, 121, 41),
    'D1': (255, 255, 255),
    'D2': (255, 255, 255)
}

GREEN = (0, 220, 0)
RED = (96, 69, 255)
ORANGE = (32, 176, 255)

# ============================================================
# FUNGSI DASAR GEOMETRI
# ============================================================

def resize(f, w):
    h, b = f.shape[:2]

    return cv2.resize(
        f,
        (w, max(2, round(h * w / b))),
        interpolation=cv2.INTER_AREA if w < b else cv2.INTER_LINEAR
    ) if w != b else f

def y0(h):
    return round(.60 * (h - 1))

def ty(y, h):
    return (np.asarray(y) - y0(h)) / max(1, h - 1 - y0(h))

def cy(t, h):
    return y0(h) + np.asarray(t) * (h - 1 - y0(h))

def cx(c, t):
    return (c[0] * t + c[1]) * t + c[2]

def dist(a, b):
    return float(np.mean(abs(cx(a - b, Q))))

def runs(r):
    x = np.flatnonzero(
        np.diff(np.r_[False, r > 0, False])
    )

    return zip(x[::2], x[1::2])

# ============================================================
# ROI DAN MASK KAP KENDARAAN
# ============================================================

def visible(h, w, hood):
    m = np.full((h, w), 255, np.uint8)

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
            [np.rint(p * [w - 1, h - 1]).astype(np.int32)],
            0
        )

    return m

# ============================================================
# ROBUST POLYNOMIAL FITTING
# ============================================================

def fit(t, x, seed=None, tol=.010, iterations=4):

    t = np.asarray(t)
    x = np.asarray(x)

    if len(t) < 6 or np.ptp(t) < .12:
        return None

    A = np.column_stack(
        (t * t, t, np.ones(len(t)))
    )

    c = np.linalg.lstsq(
        A, x, rcond=None
    )[0] if seed is None else seed.copy()

    # Regularisasi kurva untuk mengurangi ekstrapolasi berlebihan.
    anchor = c.copy()

    reg = np.diag([.35, .06, .01])

    for _ in range(iterations):

        r = abs(A @ c - x)

        sw = np.sqrt(
            np.minimum(
                1,
                .005 / np.maximum(r, 1e-6)
            )
        )

        c = np.linalg.lstsq(
            np.vstack((A * sw[:, None], reg)),
            np.r_[x * sw, reg @ anchor],
            rcond=None
        )[0]

    ok = abs(A @ c - x) < tol

    if (
        ok.sum() < 6
        or np.ptp(t[ok]) < .12
        or ok.mean() < .62
        or abs(c[0]) > 1.8
    ):
        return None

    if np.ptp(t[ok]) < .28:
        c = np.r_[0., np.polyfit(t[ok], x[ok], 1)]

    return c

def mark(c, kind='marka', actual=True, q=0.):

    return dict(
        c=np.asarray(c),
        kind=kind,
        actual=actual,
        q=float(q)
    )

# ============================================================
# MASK TEKS VIDEO
# ============================================================

def title_mask(f):

    h, w = f.shape[:2]

    b, g, r = f.astype(np.int16).transpose(2, 0, 1)

    a = np.zeros((h, w), np.uint8)

    d = a.copy()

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

    s = np.s_[
        round(.63 * h):round(.81 * h),
        round(.33 * w):round(.68 * w)
    ]

    d[s] = (
        (b > 100)
        & (b - r > 40)
        & (b - g > 35)
    )[s]

    if a.sum() > .001 * h * w and d.sum() > .001 * h * w:

        return cv2.dilate(
            a | d,
            np.ones((9, 9), np.uint8)
        ) > 0

    s = np.s_[
        round(.48 * h):round(.70 * h),
        round(.30 * w):round(.70 * w)
    ]

    z = np.zeros_like(a)

    z[s] = (
        (b > 100)
        & (b - r > 55)
        & (b - g > 40)
    )[s]

    if z.sum() <= .0005 * h * w:
        return a.astype(bool) & False

    n, lab, st, _ = cv2.connectedComponentsWithStats(z)

    ids = np.flatnonzero(
        (st[1:, 4] >= 4)
        & (st[1:, 2] < .12 * w)
        & (st[1:, 3] < .10 * h)
    ) + 1

    if len(ids) >= 5 and z.sum() > .0005 * h * w:

        return cv2.dilate(
            np.isin(lab, ids).astype(np.uint8),
            np.ones((5, 5), np.uint8)
        ) > 0

    return a.astype(bool) & False

# ============================================================
# FOREGROUND MASKING / DETEKSI KANDIDAT PENGHALANG
# ============================================================

def foreground_mask(f, lab, raw, corridor, prior, hood):

    """
    Deteksi penghalang menggunakan:
    - Kontras intensitas
    - Tekstur vertikal dan horizontal
    - Bentuk komponen
    - Kontak objek dengan permukaan jalan
    """

    h, w = raw.shape

    L, A, B = lab.transpose(2, 0, 1)

    g = L.astype(np.uint8)

    search = corridor.copy()

    keys = [
        k for k in ('S', 'L', 'D1', 'M', 'D2', 'R')
        if k in prior
    ]

    if len(keys) >= 2:

        ts = np.linspace(-.25, .82, 50)

        lo = prior[keys[0]]['c']

        hi = prior[keys[-1]]['c']

        if 'R' not in prior and 'M' in prior and 'L' in prior:
            hi = 2 * prior['M']['c'] - prior['L']['c']

        poly = np.vstack((
            np.column_stack((cx(lo, ts) * w, cy(ts, h))),
            np.column_stack((cx(hi, ts) * w, cy(ts, h)))[::-1]
        ))

        cv2.fillPoly(
            search,
            [np.rint(poly).astype(np.int32)],
            255
        )

    contact = cv2.dilate(
        search,
        np.ones(
            (7, max(9, round(.025 * w) | 1)),
            np.uint8
        )
    )

    # Area pencarian badan objek berbeda dengan ROI overlay.
    search = cv2.dilate(
        search,
        np.ones(
            (
                max(9, round(.055 * h) | 1),
                max(9, round(.025 * w) | 1)
            ),
            np.uint8
        )
    )

    # Referensi intensitas aspal adaptif.
    ref_y = np.arange(round(.40 * h), round(.92 * h), 4)

    ref_v = []

    last = 125.

    for y in ref_y:

        z = L[y, raw[y] & (search[y] > 0)]

        if len(z) >= 12:
            last = float(np.median(z))

        ref_v.append(last)

    ref = np.interp(
        np.arange(h),
        ref_y,
        ref_v
    ).astype(np.float32)

    ref = cv2.blur(ref[:, None], (1, 11))

    k = max(13, round(.06 * w) | 1)

    black = cv2.morphologyEx(
        g,
        cv2.MORPH_BLACKHAT,
        np.ones(
            (max(9, round(.04 * h) | 1), k),
            np.uint8
        )
    )

    dx = np.abs(
        cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    )

    dy = np.abs(
        cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    )

    # Marka putih tidak digunakan sebagai inti objek.
    seed = (
        (L < np.minimum(ref - 25, 103))
        & ((black > 14) | (L < 58))
        & (search > 0)
    ).astype(np.uint8)

    seed[:round(.49 * h)] = 0

    seed[round(.91 * h):] = 0

    seed = cv2.morphologyEx(
        seed,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    seed = cv2.morphologyEx(
        seed,
        cv2.MORPH_CLOSE,
        np.ones(
            (
                max(5, round(.018 * h) | 1),
                max(5, round(.012 * w) | 1)
            ),
            np.uint8
        )
    )

    n, labels, st, _ = cv2.connectedComponentsWithStats(seed)

    out = np.zeros_like(g)

    for i in range(1, n):

        x, y, b, a, area = map(int, st[i])

        foot = y + a - 1

        if (
            area < max(18, .00007 * w * h)
            or a < max(6, .018 * h)
            or b < 4
            or b / a > 4.0
            or a / b > 6
        ):
            continue

        if (
            foot < round(.52 * h)
            or foot > round(.91 * h)
            or b > min(.40 * w, max(18, 2.4 * (foot - .48 * h)))
            or a > .38 * h
        ):
            continue

        if area / (a * b) < .22:
            continue

        yy = min(h - 1, foot + 4)

        xx = slice(max(0, x), min(w, x + b))

        if (
            np.mean(contact[yy, xx] > 0) < .35
            or not contact[yy, min(w - 1, x + b // 2)]
        ):
            continue

        # Periksa struktur dan kontras objek.
        pad = max(2, round(min(a, b) * .15))

        left = max(0, x - pad)

        right = min(w, x + b + pad)

        top = max(0, y - pad)

        bottom = min(h, y + a + pad)

        box = np.s_[top:bottom, left:right]

        p = L[box]

        ex = dx[box]

        ey = dy[box]

        if (
            np.ptp(p) < 45
            or min(np.mean(ex > 60), np.mean(ey > 60)) < .095
        ):
            continue

        inner = np.s_[y:y + a, x:x + b]

        core = L[inner]

        # Tolak vegetasi.
        if np.mean((A[inner] < 120) & (B[inner] > 138)) > .36:
            continue

        # Kendaraan gelap memiliki detail internal.
        # Bayangan halus tidak memenuhi syarat ini.
        if min(
            np.mean(dx[inner] > 60),
            np.mean(dy[inner] > 60)
        ) < .075:
            continue

        if b / a > 1.8 and np.mean(dx[inner] > 65) < .15:
            continue

        below = raw[
            foot + 1:min(h, foot + max(5, pad + 3)),
            x:x + b
        ]

        if (
            below.size
            and np.mean(below) < .12
            and x > 3
            and x + b < w - 3
            and not prior
        ):
            continue

        # Bentuk mask mengikuti kontur, bukan kotak objek yang besar.
        part = (
            labels[inner] == i
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            part,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:

            cv2.fillConvexPoly(
                out[inner],
                cv2.convexHull(np.vstack(contours)),
                255
            )

        top2 = max(0, y - round(.85 * a))

        body = np.s_[
            top2:min(h, foot + 2),
            left:right
        ]

        nearcore = cv2.dilate(
            out[body],
            np.ones(
                (
                    max(3, round(.65 * a) | 1),
                    max(3, round(.30 * b) | 1)
                ),
                np.uint8
            )
        )

        residual = (
            abs(
                L[body] - ref[top2:min(h, foot + 2)]
            ) > 25
        )

        add = (
            (nearcore > 0)
            & residual
            & (search[body] > 0)
        )

        add = cv2.morphologyEx(
            add.astype(np.uint8),
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8)
        )

        out[body] |= add * 255

    out = cv2.dilate(
        out,
        np.ones((5, 5), np.uint8)
    )

    out &= search

    if hood:
        out[y0(h):][visible(h, w, True)[y0(h):] == 0] = 0

    return out

# ============================================================
# EKSTRAKSI BUKTI VISUAL JALAN DAN MARKA
# ============================================================

class Evidence:

    def __init__(self, f, hood, guard, full=True, prior=None):

        self.h, self.w = h, w = f.shape[:2]

        self.lab = cv2.cvtColor(
            f,
            cv2.COLOR_BGR2LAB
        ).astype(np.float32)

        L, A, B = self.lab.transpose(2, 0, 1)

        g = cv2.GaussianBlur(
            L.astype(np.uint8),
            (3, 3),
            0
        )

        self.eq = CLAHE.apply(g) if full else None

        self.vis = visible(h, w, hood) > 0

        self.vis[:y0(h)] = True

        self.vis[:round(.49 * h)] = False

        self.vis[round(.91 * h):] = False

        self.vis &= ~title_mask(f)

        # Model warna aspal adaptif.
        sl = np.s_[
            round(.76 * h):round(.85 * h),
            round(.40 * w):round(.64 * w)
        ]

        ok = (
            (L[sl] > 35)
            & (A[sl] >= 124)
            & (A[sl] <= 143)
            & (B[sl] >= 105)
            & (B[sl] <= 143)
        )

        ab = (
            np.median(self.lab[sl][ok, 1:], axis=0)
            if ok.sum() > 20
            else np.array([131, 130])
        )

        tex = np.sqrt(
            np.maximum(
                0,
                cv2.blur(L * L, (7, 7))
                - cv2.blur(L, (7, 7)) ** 2
            )
        )

        # Penolakan tanah, pasir, dan vegetasi.
        raw = (
            (A >= max(121, ab[0] - 9))
            & (A <= min(146, ab[0] + 11))
            & (B >= max(94, ab[1] - 26))
            & (B <= min(144, max(138, ab[1] + 13)))
            & (L > 28)
            & (tex < 42)
        )

        raw[:round(.48 * h)] = False

        self.raw = raw

        # Menutup celah kecil, bukan memperluas ke tanah.
        r = cv2.morphologyEx(
            raw.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones(
                (5, max(9, round(.022 * w) | 1)),
                np.uint8
            )
        )

        r = cv2.morphologyEx(
            r,
            cv2.MORPH_OPEN,
            np.ones((3, 5), np.uint8)
        )

        self.env = []

        prev = None

        last_y = None

        self.corridor = np.zeros((h, w), np.uint8)

        edges = np.diff(
            np.pad(
                r.astype(np.int8),
                ((0, 0), (1, 1))
            ),
            axis=1
        )

        # Penelusuran koridor dari bawah ke atas.
        for y in range(
            round(.86 * h) - 1,
            round(.49 * h) - 1,
            -2
        ):

            opts = []

            for a, b in zip(
                np.flatnonzero(edges[y] > 0),
                np.flatnonzero(edges[y] < 0)
            ):

                if b - a < .07 * w:
                    continue

                if prev is None:

                    if not a < .62 * w or not b > .38 * w:
                        continue

                    score = (
                        (b - a) / w
                        - .5 * abs((a + b) / (2 * w) - .5)
                    )

                else:

                    pa, pb = prev

                    ov = max(
                        0,
                        min(b, pb) - max(a, pa)
                    )

                    if (
                        ov < .35 * min(b - a, pb - pa)
                        or b - a > pb - pa + .12 * w
                        or abs(a + b - pa - pb) > .16 * w
                    ):
                        continue

                    score = (
                        (b - a) / w
                        + ov / max(b - a, pb - pa)
                        - abs(a + b - pa - pb) / w
                    )

                opts.append((score, a, b))

            if not opts:

                if (
                    last_y is not None
                    and last_y - y > max(14, .08 * h)
                ):
                    break

                continue

            _, a, b = max(opts)

            prev = (a, b)

            last_y = y

            self.env.append((
                float(ty(y, h)),
                a / w,
                b / w
            ))

            self.corridor[
                max(0, y - 1):min(h, y + 1),
                a:b
            ] = 255

        self.env = np.array(
            self.env[::-1]
        ).reshape(-1, 3)

        # Median lokal untuk mengurangi lonjakan batas.
        if len(self.env) >= 7:

            env = self.env.copy()

            self.corridor[:] = 0

            for i in range(len(env)):

                lo = max(0, i - 3)

                hi = min(len(env), i + 4)

                ab = np.median(
                    env[lo:hi, 1:],
                    axis=0
                )

                self.env[i, 1:] = ab

                y = round(cy(env[i, 0], h))

                a, b = np.rint(ab * w).astype(int)

                self.corridor[
                    max(0, y - 1):min(h, y + 1),
                    a:b
                ] = 255

        # Interpolasi celah koridor pendek.
        if len(self.env) >= 7:

            for p1, p2 in zip(
                self.env,
                self.env[1:]
            ):

                y1 = round(cy(p1[0], h))

                y2 = round(cy(p2[0], h))

                if 2 < y2 - y1 <= max(8, round(.035 * h)):

                    for y in range(y1 + 1, y2):

                        a, b = np.rint(
                            (
                                p1[1:]
                                + (p2[1:] - p1[1:])
                                * (y - y1) / (y2 - y1)
                            ) * w
                        ).astype(int)

                        self.corridor[y, a:b] = 255

        self.corridor = cv2.morphologyEx(
            self.corridor,
            cv2.MORPH_CLOSE,
            np.ones((5, 3), np.uint8)
        )

        self.surface = cv2.bitwise_and(
            self.corridor,
            r * 255
        )

        ys = np.flatnonzero(
            np.any(self.corridor > 0, axis=1)
        )

        # Perpanjangan batas dekat kendaraan.
        if len(ys) and ys[-1] >= round(.83 * h):

            tail = self.env[-min(9, len(self.env)):]

            if len(tail) >= 5:

                slope = np.clip(
                    np.polyfit(
                        tail[:, 0],
                        tail[:, 1:],
                        1
                    )[0],
                    -1.5,
                    1.5
                )

            else:
                slope = np.zeros(2)

            for yy in range(ys[-1] + 1, h):

                ab = (
                    tail[-1, 1:]
                    + slope * (ty(yy, h) - tail[-1, 0])
                )

                aa, bb = np.clip(
                    np.rint(ab * w).astype(int),
                    0,
                    w
                )

                self.surface[yy, aa:bb] = r[yy, aa:bb] * 255

                self.corridor[yy, aa:bb] = 255

        # Area tambahan untuk mencari pusat marka.
        near = cv2.dilate(
            self.corridor,
            np.ones((3, 7), np.uint8)
        ) > 0

        # Multi-scale Ridge Detection.
        z = g.astype(np.int16)

        ridge = np.zeros_like(z)

        for k in sorted(set(
            max(1, round(w * v / 640))
            for v in (
                (2, 4, 7, 11)
                if full
                else (2, 4, 7)
            )
        )):

            d = np.zeros_like(z)

            d[:, k:-k] = (
                z[:, k:-k]
                - np.maximum(
                    z[:, :-2 * k],
                    z[:, 2 * k:]
                )
            )

            ridge = np.maximum(ridge, d)

        # Top-Hat untuk memperjelas marka jalan.
        top = cv2.morphologyEx(
            g,
            cv2.MORPH_TOPHAT,
            np.ones(
                (1, max(11, round(.035 * w) | 1)),
                np.uint8
            )
        )

        rt = cv2.morphologyEx(
            L.astype(np.uint8),
            cv2.MORPH_TOPHAT,
            np.ones(
                (1, max(11, round(.035 * w) | 1)),
                np.uint8
            )
        )

        occ = (
            (abs(A - 128) > 22)
            | (B > 151)
            | (tex > 48)
        ) & self.vis

        occ = (
            cv2.morphologyEx(
                occ.astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((5, 5), np.uint8)
            )
            if guard
            else np.zeros_like(g)
        )

        # Mask kandidat penghalang independen.
        self.objects = (
            foreground_mask(
                f,
                self.lab,
                self.raw,
                self.corridor,
                prior or {},
                hood
            )
            if guard
            else np.zeros_like(g)
        )

        self.vis &= self.objects == 0

        common = (
            self.vis
            & (occ == 0)
            & (abs(A - 130) < 14)
            & (B > 94)
            & (B < 146)
        )

        self.strong = (
            common
            & (ridge >= 12)
            & (top >= 12)
            & (L > 70)
        )

        white = (
            common
            & (L > 45)
            & (ridge >= 8)
            & (top >= 9)
            & (near | self.strong)
        )

        solid = (
            common
            & (L > 95)
            & (rt > 12)
            & (ridge >= 7)
            & (near | self.strong)
        )

        self.solid = solid.astype(np.uint8) * 255

        self.near = near

        self.paint = white | solid

        self.surface |= (
            self.paint.astype(np.uint8) * 255
        ) & self.corridor

        self.surface = cv2.morphologyEx(
            self.surface,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8)
        )

        self.surface[:round(.91 * h)] &= (
            self.corridor[:round(.91 * h)]
        )

        # Objek tidak boleh menjadi bagian mask aspal.
        self.surface[self.objects > 0] = 0

        # Mask tambahan untuk tanah dan vegetasi.
        self.nonroad = cv2.morphologyEx(
            (
                ((A < 120) & (B > 135))
                | ((B > 148) & (L > 48))
                | ((A > 149) & (B > 141))
            ).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8)
        )

        self.nonroad[self.paint] = 0

        self.mask = (white | solid).astype(np.uint8) * 255

        self.rows = []

        self.double_rows = []

        # Pusat marka dihitung menggunakan prefix sum.
        ys = np.arange(
            round(.49 * h),
            round(.91 * h),
            2
        )

        weights = np.maximum(
            1,
            rt[ys].astype(np.float64)
        )

        pref = np.pad(
            np.cumsum(weights, axis=1),
            ((0, 0), (1, 0))
        )

        moment = np.pad(
            np.cumsum(
                weights * np.arange(w),
                axis=1
            ),
            ((0, 0), (1, 0))
        )

        def row_runs(mask):

            return np.diff(
                np.pad(
                    (mask[ys] > 0).astype(np.int8),
                    ((0, 0), (1, 1))
                ),
                axis=1
            )

        mtrans = row_runs(self.mask)

        strans = row_runs(self.solid) if full else None

        for i, y in enumerate(ys):

            t = float(ty(y, h))

            a = np.flatnonzero(mtrans[i] > 0)

            b = np.flatnonzero(mtrans[i] < 0)

            ok = (
                (a >= 2)
                & (b <= w - 2)
                & (b - a <= max(8, .025 * w))
            )

            a, b = a[ok], b[ok]

            xs = (
                (moment[i, b] - moment[i, a])
                / (pref[i, b] - pref[i, a])
                / w
            )

            self.rows.append((t, xs))

            if full:

                a = np.flatnonzero(strans[i] > 0)

                b = np.flatnonzero(strans[i] < 0)

                ok = (
                    (a >= 2)
                    & (b <= w - 2)
                    & (b - a <= max(8, .025 * w))
                )

                ds = (a[ok] + b[ok] - 1) / (2 * w)

                self.double_rows.append((t, ds))

        self.t = np.array([
            t for t, x in self.rows
        ])

        n = max([
            len(x) for t, x in self.rows
        ] + [1])

        self.x = np.full(
            (len(self.t), n),
            np.inf
        )

        for i, (_, x) in enumerate(self.rows):
            self.x[i, :len(x)] = x

        self._boundary = {}

        self._quality = {}

        self._material = {}

        self.strong_near = cv2.dilate(
            self.strong.astype(np.uint8),
            np.ones((1, 5), np.uint8)
        ) > 0

    # --------------------------------------------------------
    # Pencarian pusat marka terdekat
    # --------------------------------------------------------

    def nearest(self, c):

        err = abs(
            self.x - cx(c, self.t)[:, None]
        )

        j = err.argmin(1)

        i = np.arange(len(j))

        return self.x[i, j], err[i, j]

    def support(self, c, gate=.007):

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
            & self.vis[yy, np.clip(xx, 0, self.w - 1)]
        )

        hit = ok & (err < gate)

        return hit, ok, float(
            hit.sum() / max(1, ok.sum())
        )

    def track(self, d, gate=.014):

        x, err = self.nearest(d['c'])

        ok = err < gate

        c = fit(
            self.t[ok],
            x[ok],
            d['c'],
            iterations=2
        )

        if c is None or dist(c, d['c']) > .026:
            return None

        hit, _, q = self.support(c)

        return mark(c, q=q) if hit.sum() >= 6 else None

    # --------------------------------------------------------
    # Deteksi batas permukaan aspal
    # --------------------------------------------------------

    def boundary(self, side):

        if side in self._boundary:
            return self._boundary[side]

        if len(self.env) < 10:
            return None

        t = self.env[:, 0]

        x = self.env[:, 1 if side == 'L' else 2]

        ok = (x > .012) & (x < .988)

        c = fit(t[ok], x[ok], tol=.023)

        self._boundary[side] = (
            mark(c, 'tepi aspal', True, .45)
            if c is not None
            and self.edge_error(c, side) < .035
            else None
        )

        return self._boundary[side]

    def edge_error(self, c, side):

        if len(self.env) < 8:
            return 1.

        t = self.env[:, 0]

        x = self.env[:, 1 if side == 'L' else 2]

        ok = (
            (x > .012)
            & (x < .988)
            & (t < .72)
            & (t > -.15)
        )

        if ok.sum() < 6:
            return 1.

        return float(
            np.median(
                abs(cx(c, t[ok]) - x[ok])
            )
        )

    def asphalt(self, a, b):

        t = np.linspace(-.10, .65, 15)

        x = np.rint(
            (
                cx(a, t)[:, None]
                + cx(b - a, t)[:, None]
                * np.linspace(.12, .88, 7)
            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(cy(t, self.h)).astype(int)[:, None],
            x.shape
        )

        ok = (x >= 0) & (x < self.w)

        if ok.sum() < 18:
            return 0.

        return float(
            np.mean(
                self.corridor[y[ok], x[ok]] > 0
            )
        )

    def material(self, a, b):

        t = np.linspace(-.08, .65, 15)

        x = np.rint(
            (
                cx(a, t)[:, None]
                + cx(b - a, t)[:, None]
                * np.linspace(.15, .85, 7)
            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(cy(t, self.h)).astype(int)[:, None],
            x.shape
        )

        ok = (x >= 0) & (x < self.w)

        return (
            float(
                np.mean(
                    self.surface[y[ok], x[ok]] > 0
                )
            )
            if ok.sum() >= 18
            else 0.
        )

    # --------------------------------------------------------
    # Kualitas marka aktual
    # --------------------------------------------------------

    def quality(self, c):

        key = tuple(c)

        if key in self._quality:
            return self._quality[key]

        t = self.t

        x = np.rint(cx(c, t) * self.w).astype(int)

        y = np.rint(cy(t, self.h)).astype(int)

        valid = (
            (x >= 3)
            & (x < self.w - 3)
            & (t > -.18)
            & (t < .76)
        )

        x = np.clip(x, 0, self.w - 1)

        valid &= self.vis[y, x]

        hit = valid & self.strong_near[y, x]

        n = int(hit.sum())

        q = n / max(1, valid.sum())

        span = float(
            np.ptp(t[hit])
        ) if n > 1 else 0.

        z = (float(q), n, span)

        self._quality[key] = z

        return z

    # --------------------------------------------------------
    # Validasi material lokal independen dari koridor
    # --------------------------------------------------------

    def local_material(self, a, b):

        key = (tuple(a), tuple(b))

        if key in self._material:
            return self._material[key]

        t = np.linspace(-.08, .65, 18)

        x = np.rint(
            (
                cx(a, t)[:, None]
                + cx(b - a, t)[:, None]
                * np.linspace(.13, .87, 9)
            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(cy(t, self.h)).astype(int)[:, None],
            x.shape
        )

        ok = (
            (x >= 0)
            & (x < self.w)
        )

        ok &= (
            self.objects[
                y,
                np.clip(x, 0, self.w - 1)
            ] == 0
        )

        z = (
            float(
                np.mean(
                    self.raw[y[ok], x[ok]]
                )
            )
            if ok.sum() >= 18
            else 0.
        )

        self._material[key] = z

        return z

    # --------------------------------------------------------
    # Pemeriksaan material bahu jalan
    # --------------------------------------------------------

    def shoulder_material(self, a, b):

        t = np.linspace(-.05, .65, 15)

        x = np.rint(
            (
                cx(a, t)[:, None]
                + cx(b - a, t)[:, None]
                * np.linspace(.2, .8, 7)
            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(cy(t, self.h)).astype(int)[:, None],
            x.shape
        )

        ok = (x >= 0) & (x < self.w)

        ok &= (
            self.objects[
                y,
                np.clip(x, 0, self.w - 1)
            ] == 0
        )

        if ok.sum() < 18:
            return 0.

        z = self.lab[y[ok], x[ok]]

        return float(
            np.mean(
                (z[:, 1] >= 122)
                & (z[:, 1] <= 141)
                & (z[:, 2] >= 105)
                & (z[:, 2] <= 140)
                & (z[:, 0] > 28)
            )
        )

    def strip_material(self, c, side, offset=.035):

        t = np.linspace(-.04, .65, 18)

        x = np.rint(
            (
                cx(c, t)[:, None]
                + side * np.linspace(.012, offset, 5)
            ) * self.w
        ).astype(int)

        y = np.broadcast_to(
            np.rint(cy(t, self.h)).astype(int)[:, None],
            x.shape
        )

        ok = (x >= 0) & (x < self.w)

        ok &= (
            self.objects[
                y,
                np.clip(x, 0, self.w - 1)
            ] == 0
        )

        if ok.sum() < 12:
            return .5

        return float(
            np.mean(
                self.raw[y[ok], x[ok]]
            )
        )

    # --------------------------------------------------------
    # Pemeriksaan marka yang tertutup objek
    # --------------------------------------------------------

    def blocked(self, c, gate=.012):

        x = np.rint(
            cx(c, self.t) * self.w
        ).astype(int)

        y = np.rint(
            cy(self.t, self.h)
        ).astype(int)

        ok = (
            (x >= 0)
            & (x < self.w)
            & (self.t > -.15)
            & (self.t < .76)
        )

        if ok.sum() < 6:
            return 0.

        z = cv2.dilate(
            self.objects,
            np.ones(
                (
                    1,
                    max(3, round(2 * gate * self.w) | 1)
                ),
                np.uint8
            )
        )

        return float(
            np.mean(z[y[ok], x[ok]] > 0)
        )

    def shoulder_chroma(self, a, b, c):

        t = np.linspace(.0, .65, 20)

        y = np.rint(cy(t, self.h)).astype(int)

        x1 = np.rint(
            (cx(a, t) + .5 * cx(b - a, t)) * self.w
        ).astype(int)

        x2 = np.rint(
            (cx(b, t) + .30 * cx(c - b, t)) * self.w
        ).astype(int)

        ok = (
            (x1 >= 0)
            & (x1 < self.w)
            & (x2 >= 0)
            & (x2 < self.w)
        )

        ok &= (
            self.objects[
                y,
                np.clip(x1, 0, self.w - 1)
            ] == 0
        ) & (
            self.objects[
                y,
                np.clip(x2, 0, self.w - 1)
            ] == 0
        )

        if ok.sum() < 7:
            return 99., 99.

        delta = (
            self.lab[y[ok], x1[ok], 1:]
            - self.lab[y[ok], x2[ok], 1:]
        )

        return (
            float(np.median(abs(delta[:, 0]))),
            float(np.median(delta[:, 1]))
        )

    def shoulder_match(self, a, b, c):

        t = np.linspace(.0, .65, 20)

        y = np.rint(cy(t, self.h)).astype(int)

        x1 = np.rint(
            (cx(a, t) + .5 * cx(b - a, t)) * self.w
        ).astype(int)

        x2 = np.rint(
            (cx(b, t) + .30 * cx(c - b, t)) * self.w
        ).astype(int)

        ok = (
            (x1 >= 0)
            & (x1 < self.w)
            & (x2 >= 0)
            & (x2 < self.w)
        )

        if ok.sum() < 7:
            return False

        v = self.lab[y[ok], x1[ok], 1:]

        z = self.lab[y[ok], x2[ok], 1:]

        delta = v - z

        return (
            np.median(delta[:, 1]) < 8
            and np.median(abs(delta[:, 0])) < 7
            and np.mean(
                np.linalg.norm(delta, axis=1) < 14
            ) > .65
        )

    # --------------------------------------------------------
    # Deteksi batas bahu independen
    # --------------------------------------------------------

    def shoulder_edge(self, l, m):

        """
        Mencari tepi bahu berdasarkan transisi material
        di sebelah kiri marka ganda.
        """

        h, w = self.h, self.w

        lc, mc = l['c'], m['c']

        t = self.t

        raw = self.raw.astype(np.float32)

        left = cv2.boxFilter(
            raw,
            -1,
            (9, 3),
            normalize=True,
            anchor=(8, 1)
        )

        right = cv2.boxFilter(
            raw,
            -1,
            (9, 3),
            normalize=True,
            anchor=(0, 1)
        )

        lab = cv2.GaussianBlur(
            self.lab,
            (5, 3),
            0
        )

        points_t = []

        points_x = []

        prev = None

        for u in t[::-1]:

            if not -.10 < u < .69:
                continue

            y = round(cy(u, h))

            xl = float(cx(lc, u) * w)

            gap = float(cx(mc - lc, u) * w)

            if gap < 20:
                continue

            lo = max(5, round(xl - 2.6 * gap))

            hi = min(w - 6, round(xl - .22 * gap))

            if hi <= lo:
                continue

            xs = np.arange(lo, hi)

            inroad = right[y, xs]

            outroad = left[y, xs]

            chrom = np.linalg.norm(
                lab[y, xs + 4, 1:]
                - lab[y, xs - 4, 1:],
                axis=1
            )

            quality = (
                inroad
                - outroad
                + .02 * np.minimum(chrom, 20)
            )

            good = (
                (inroad > .64)
                & (outroad < .48)
                & (quality > .32)
            )

            if prev is not None:

                pu, px, pr = prev

                expected = xl - pr * gap

                quality -= (
                    np.abs(xs - expected)
                    / max(18, .40 * gap)
                    * .5
                )

                good &= (
                    abs(xs - expected)
                    < max(18, .40 * gap)
                )

            if not good.any():
                continue

            j = np.argmax(
                np.where(good, quality, -np.inf)
            )

            x = float(xs[j])

            ratio = (xl - x) / gap

            prev = (u, x, ratio)

            points_t.append(u)

            points_x.append(x / w)

        if len(points_t) < 12 or np.ptp(points_t) < .30:
            return None

        c = fit(
            points_t,
            points_x,
            tol=.022
        )

        if c is None:
            return None

        sg = cx(lc - c, Q)

        lg = cx(mc - lc, Q)

        if (
            np.min(sg) < .026
            or np.min(lg) < .02
            or not .25 < np.median(sg / lg) < 2.6
        ):
            return None

        if (
            self.local_material(c, lc) < .65
            or self.shoulder_material(c, lc) < .73
        ):
            return None

        if not self.shoulder_match(c, lc, mc):
            return None

        inside = self.strip_material(c, 1)

        outside = self.strip_material(c, -1)

        if inside < .60 or inside - outside < .18:
            return None

        return mark(
            c,
            'tepi bahu lokal',
            True,
            min(.85, len(points_t) / max(1, len(t)))
        )

    def border(self, c, side):

        return max(
            0.,
            1 - self.edge_error(
                c,
                'L' if side < 0 else 'R'
            ) / .065
        )

# ============================================================
# PENCARIAN KANDIDAT MARKA
# ============================================================

def candidates(e, prior):

    h, w = e.h, e.w

    seeds = []

    edge = cv2.bitwise_and(
        cv2.Canny(e.eq, 45, 110),
        cv2.dilate(
            e.mask,
            np.ones((3, 3), np.uint8)
        )
    )

    lines = cv2.HoughLinesP(
        edge,
        1,
        np.pi / 180,
        13,
        minLineLength=max(10, round(.035 * h)),
        maxLineGap=10
    )

    if lines is not None:

        for x, y, X, Y in lines.reshape(-1, 4):

            if abs(Y - y) < 8:
                continue

            b = (
                (X - x) / w
                / (ty(Y, h) - ty(y, h))
            )

            if abs(b) < 3:

                seeds.append(
                    np.array([
                        0.,
                        b,
                        x / w - b * ty(y, h)
                    ])
                )

    n, lab, stats, _ = cv2.connectedComponentsWithStats(e.mask)

    for i in np.argsort(-stats[1:, 4])[:40] + 1:

        x, y, ww, hh, area = stats[i]

        if hh < 9:
            continue

        yy, xx = np.where(
            lab[y:y + hh, x:x + ww] == i
        )

        u = np.unique(yy)

        if len(u) < 7:
            continue

        t = ty(u + y, h)

        v = np.array([
            np.median(xx[yy == k]) + x
            for k in u
        ]) / w

        seeds.append(
            np.polyfit(t, v, 2 if len(u) > 12 else 1)
            if len(u) > 12
            else np.r_[0., np.polyfit(t, v, 1)]
        )

    seeds.extend(
        d['c']
        for d in prior.values()
        if d is not None and d['kind'] != 'tepi aspal'
    )

    ranked = []

    for c in seeds:

        if not np.isfinite(c).all() or abs(c[0]) > 2.5:
            continue

        _, r = e.nearest(c)

        score = (
            (r < .023).sum()
            + .4 * (r < .010).sum()
        )

        if score >= 8:
            ranked.append((score, c))

    chosen = []

    out = []

    bins = {}

    for _, c in sorted(ranked, key=lambda a: -a[0]):

        if any(dist(c, d) < .006 for d in chosen):
            continue

        bucket = int(
            np.clip(cx(c, .25) * 10, 0, 9)
        )

        if bins.get(bucket, 0) >= 6:
            continue

        bins[bucket] = bins.get(bucket, 0) + 1

        chosen.append(c)

        for gate in (.020, .010):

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
                hit.sum() >= 6
                and np.ptp(e.t[hit]) > .12
                and not any(
                    dist(c, d['c']) < .007
                    for d in out
                )
            ):

                d = mark(c, q=q)

                d['hits'] = int(hit.sum())

                out.append(d)

        if len(chosen) >= 36:
            break

    out = sorted(out, key=lambda d: -d['hits'])

    selected = []

    bins = {}

    for d in out:

        bucket = int(
            np.clip(cx(d['c'], .25) * 10, 0, 9)
        )

        if bins.get(bucket, 0) >= 4:
            continue

        bins[bucket] = bins.get(bucket, 0) + 1

        selected.append(d)

    return selected[:20], edge

# ============================================================
# VALIDASI GEOMETRI LAJUR
# ============================================================

def ordered(ds, gap=.012):

    return all(
        np.min(
            cx(b['c'] - a['c'], T)
        ) > gap
        for a, b in zip(ds, ds[1:])
    )

def ratio(a, b, c):

    u = cx(b - a, Q)

    v = cx(c - b, Q)

    if min(u.min(), v.min()) < .015:
        return False

    f = u / (u + v)

    return (
        .23 < f.min()
        and f.max() < .77
        and np.ptp(f) < .34
    )

# ============================================================
# VALIDASI MARKA GANDA
# ============================================================

def double_pairs(e, ds):

    # Dua marka fisik harus memiliki dua puncak terang
    # dengan celah yang lebih gelap di antaranya.

    out = []

    L = e.lab[:, :, 0]

    pairs = []

    for u, xs in e.double_rows:

        if not -.10 < u < .78 or len(xs) < 2:
            continue

        y = round(cy(u, e.h))

        a = xs[:-1]

        b = xs[1:]

        i = np.rint(a * e.w).astype(int)

        j = np.rint(b * e.w).astype(int)

        ok = (
            (b - a > max(4 / e.w, .006))
            & (b - a < .043)
            & (
                np.minimum(L[y, i], L[y, j])
                - L[y, (i + j) // 2] >= 12
            )
        )

        if ok.any():
            pairs.append((u, a[ok], b[ok]))

    for d in ds[:16]:

        t = []

        a = []

        b = []

        for u, xs, zs in pairs:

            err = abs(
                (xs + zs) / 2 - cx(d['c'], u)
            )

            j = int(err.argmin())

            if err[j] <= .022:

                t.append(u)

                a.append(xs[j])

                b.append(zs[j])

        if len(t) < 11 or np.ptp(t) < .24:
            continue

        ca = fit(t, a, tol=.006)

        cb = fit(t, b, tol=.006)

        if ca is None or cb is None:
            continue

        g = cx(
            cb - ca,
            np.linspace(0, .65, 15)
        )

        tt = np.array(t)

        if (
            g.min() < .003
            or g.max() > .05
            or np.median(g) < .007
            or np.mean(
                (abs(cx(ca, tt) - a) < .005)
                & (abs(cx(cb, tt) - b) < .005)
            ) < .78
        ):
            continue

        if not any(
            dist(cb, p[0]['c']) < .009
            for p in out
        ):

            d = mark(
                cb,
                'marka ganda',
                True,
                min(.98, len(t) / max(1, .65 * len(e.t)))
            )

            d.update(
                pair_center=(ca + cb) / 2,
                pair_span=float(np.ptp(tt)),
                pair_hits=len(t)
            )

            out.append((d, len(t)))

    return out

def verified_double(e, l):

    if 'pair_center' not in l:
        return False

    b = l['c']

    a = 2 * l['pair_center'] - b

    t = np.linspace(-.08, .68, 34)

    y = np.rint(cy(t, e.h)).astype(int)

    x = np.rint(cx(a, t) * e.w).astype(int)

    z = np.rint(cx(b, t) * e.w).astype(int)

    ok = (
        (x >= 3)
        & (z < e.w - 3)
        & (z > x + 2)
    )

    ok &= (
        e.objects[y, np.clip(x, 0, e.w - 1)] == 0
    ) & (
        e.objects[y, np.clip(z, 0, e.w - 1)] == 0
    )

    if ok.sum() < 14:
        return False

    x, z, y = x[ok], z[ok], y[ok]

    L = e.lab[:, :, 0]

    gap = z - x

    contrast = (
        np.minimum(L[y, x], L[y, z])
        - L[y, (x + z) // 2]
    )

    lo, hi = np.percentile(gap, [10, 90])

    # Pemeriksaan perspektif:
    # Jarak pasangan marka harus bertambah dari atas ke bawah.
    if (
        np.mean(contrast > 25) < .52
        or hi < 1.48 * lo
        or lo > max(10, .017 * e.w)
    ):
        return False

    return True

# ============================================================
# VALIDASI BAHU JALAN
# ============================================================

def shoulder_score(e, s, l):

    c = s['c']

    inside = e.strip_material(c, 1)

    outside = e.strip_material(c, -1)

    return (
        min(
            1.0,
            max(0., inside - outside)
        )
        + .4 * e.local_material(c, l['c'])
    )

def valid_shoulder(e, s, l, m, holding=False):

    a, b, c = (
        s['c'],
        l['c'],
        m['c']
    )

    g = cx(c - b, Q)

    sg = cx(b - a, Q)

    if (
        min(sg.min(), g.min()) < .022
        or not ordered([s, l, m], .009)
    ):
        return False

    r = sg / g

    if (
        not .20 < np.median(r) < 2.7
        or np.ptp(r) > 1.65
    ):
        return False

    raw = e.local_material(a, b)

    strict = e.shoulder_material(a, b)

    if raw < (.62 if holding else .72):
        return False

    inside = e.strip_material(a, 1)

    outside = e.strip_material(a, -1)

    if (
        inside < .60
        or inside - outside < (.15 if holding else .26)
    ):
        return False

    ac, bc = e.shoulder_chroma(a, b, c)

    return (
        (
            strict >= .70
            and ac < 8
            and bc < 12
        )
        or (
            raw > .79
            and strict > .43
            and ac < 9
            and bc < 18
            and inside - outside > .35
        )
    )

# ============================================================
# KLASIFIKASI 2, 3 DAN 4 LAJUR
# ============================================================

def classify(e, ds, prior=None, mode=None):

    out = {}

    scores = {}

    prior = prior or {}

    def put(k, p, z):

        if z > scores.get(k, -1) and valid_model(k, p, e):

            out[k] = p

            scores[k] = z

    def quality(d):
        return e.quality(d['c'])

    ds = [
        d for d in ds
        if quality(d)[1] >= 5
        and quality(d)[2] > .10
    ]

    ds = sorted(
        ds,
        key=lambda d: cx(d['c'], .2)
    )

    edges = [
        e.boundary(k)
        for k in ('L', 'R')
    ]

    def outer(d, side):

        q, n, span = quality(d)

        sgn = 1 if side == 'L' else -1

        inside = e.strip_material(d['c'], sgn)

        outside = e.strip_material(d['c'], -sgn)

        return (
            (
                q >= .27
                and span >= .18
                and n >= 7
                and inside > .48
            )
            or (
                d['kind'] == 'tepi aspal'
                and e.edge_error(d['c'], side) < .025
                and inside > .72
                and inside - outside > .22
            )
        )

    Ls = [
        d for d in ds + ([edges[0]] if edges[0] else [])
        if outer(d, 'L')
    ]

    Rs = [
        d for d in ds + ([edges[1]] if edges[1] else [])
        if outer(d, 'R')
    ]

    cache = {}

    def mat(a, b):

        k = id(a), id(b)

        if k not in cache:

            cache[k] = e.local_material(
                a['c'],
                b['c']
            )

        return cache[k]

    def line_score(d):

        q, n, span = quality(d)

        return (
            2.0 * q
            + 2.8 * n / max(1, len(e.t))
            + .6 * min(1, span / .55)
        ) if d['kind'] != 'tepi aspal' else .25

    def continuity(p, k):

        if mode != k:
            return 0.

        errors = [
            dist(d['c'], prior[r]['c'])
            for r, d in p.items()
            if r in prior
        ]

        return (
            max(-2., .75 - 12 * np.mean(errors))
            if errors
            else 0.
        )

    def balance(a, b, c):

        u = cx(b - a, Q)

        v = cx(c - b, Q)

        return float(
            np.median(
                abs(u / (u + v) - .5)
            )
        )

    skip_cache = {}

    def skipped(a, b):

        key = (id(a), id(b))

        if key in skip_cache:
            return skip_cache[key]

        # Periksa kemungkinan marka nyata yang dilewati.
        ts = np.linspace(.02, .62, 14)

        aa = cx(a['c'], ts)

        bb = cx(b['c'], ts)

        gap = bb - aa

        if np.min(gap) < .025:
            return 0.

        best = 0.

        for d in ds:

            q, n, span = quality(d)

            if q < .55 or span < .28:
                continue

            x = cx(d['c'], ts)

            frac = (x - aa) / gap

            if np.mean(
                (frac > .14)
                & (frac < .86)
                & (x - aa > .018)
                & (bb - x > .018)
            ) >= .75:

                best = max(best, 2.8 * q)

        skip_cache[key] = best

        return best

    pair_cache = {}

    def pair(a, b):

        key = (id(a), id(b))

        if key not in pair_cache:

            g = cx(b['c'] - a['c'], Q)

            pair_cache[key] = bool(
                ordered([a, b], .018)
                and g.min() > .025
                and g.max() < .70
                and mat(a, b) > .60
            )

        return pair_cache[key]

    # --------------------------------------------------------
    # MODE 2: DUA LAJUR
    # --------------------------------------------------------

    for l in Ls:

        for m in ds:

            if not pair(l, m):
                continue

            for r in Rs:

                if (
                    not pair(m, r)
                    or not ratio(l['c'], m['c'], r['c'])
                ):
                    continue

                if (
                    cx(l['c'], .45) < .035
                    and quality(l)[1] < .60 * len(e.t)
                ):
                    continue

                p = {
                    'L': l,
                    'M': m,
                    'R': r
                }

                z = (
                    3
                    + sum(
                        line_score(d)
                        for d in p.values()
                    )
                    + mat(l, m)
                    + mat(m, r)
                    - 5 * balance(l['c'], m['c'], r['c'])
                    - skipped(l, m)
                    - skipped(m, r)
                    + continuity(p, 2)
                )

                put(2, p, z)

            # Mode parsial ketika batas kanan keluar frame.
            g = cx(m['c'] - l['c'], Q)

            left_confirmed = (
                e.strip_material(l['c'], 1)
                - e.strip_material(l['c'], -1) > .18
            ) or (
                'L' in prior
                and 'M' in prior
                and dist(l['c'], prior['L']['c']) < .025
                and dist(m['c'], prior['M']['c']) < .025
            )

            if (
                left_confirmed
                and cx(l['c'], .65) < .53
                and cx(m['c'], .55) > .82
                and np.median(g) < .32
                and quality(m)[0] > .28
                and skipped(l, m) < 1.2
            ):

                p = {
                    'L': l,
                    'M': m
                }

                put(
                    2,
                    p,
                    2
                    + line_score(l)
                    + line_score(m)
                    + mat(l, m)
                    + continuity(p, 2)
                )

    # --------------------------------------------------------
    # MODE 3: BAHU BERASPAL + DUA LAJUR
    # --------------------------------------------------------

    # Mode 3 diperiksa secara independen dari mode 2.
    double = double_pairs(
        e,
        ds + (
            [prior['L']]
            if 'L' in prior
            else []
        )
    )

    for l, n in double:

        if (
            n < max(25, round(.075 * e.h))
            or l['pair_span'] < .34
            or quality(l)[0] < .48
            or not verified_double(e, l)
        ):
            continue

        for m in ds:

            if not pair(l, m):
                continue

            g = cx(
                m['c'] - l['c'],
                Q
            )

            if (
                g.min() < .045
                or not .09 < np.median(g) < .46
            ):
                continue

            if (
                quality(m)[0] < .24
                or quality(m)[2] < .18
            ):
                continue

            # Pastikan terdapat aspal di sebelah kiri marka ganda.
            short = (
                l['c']
                - .24 * (m['c'] - l['c'])
            )

            if e.local_material(short, l['c']) < .49:
                continue

            if e.strip_material(l['c'], 1) < .50:
                continue

            ac, bc = e.shoulder_chroma(
                short,
                l['c'],
                m['c']
            )

            if ac > 12 or bc > 25:
                continue

            if skipped(l, m) > 1.75:
                continue

            shs = [
                e.shoulder_edge(l, m),
                e.boundary('L')
            ]

            shs.extend(
                d for d in Ls
                if e.edge_error(d['c'], 'L') < .040
            )

            shoulders = [
                dict(sh, kind='tepi bahu lokal')
                for sh in shs
                if sh is not None
                and valid_shoulder(e, sh, l, m)
            ]

            sh = max(
                shoulders,
                key=lambda d: shoulder_score(e, d, l),
                default=None
            )

            z = (
                5.6
                + line_score(l)
                + line_score(m)
                + mat(l, m)
                + min(n / 35, 1.6)
            )

            base = dict(
                L=l,
                M=m
            )

            rs = [
                r for r in Rs
                if pair(m, r)
                and ratio(l['c'], m['c'], r['c'])
                and skipped(m, r) < 2.3
            ]

            models = []

            for r in rs:

                models.append((
                    dict(base, R=r),
                    z
                    + line_score(r)
                    + mat(m, r)
                    - 6 * balance(l['c'], m['c'], r['c'])
                ))

            # Batas kanan boleh tidak tersedia
            # jika berada di luar frame atau tertutup objek.
            exp = (
                m['c']
                + (m['c'] - l['c'])
            )

            hidden = (
                cx(exp, .40) > .97
                or e.blocked(exp) > .20
                or (
                    'R' in prior
                    and e.blocked(prior['R']['c']) > .20
                )
            )

            if hidden and (
                e.strip_material(m['c'], 1) > .48
                or cx(m['c'], .35) > .94
            ):

                models.append((base, z + .8))

            for p, z0 in models:

                # Mode 3 parsial tanpa memaksakan overlay bahu.
                put(
                    3,
                    p,
                    z0 + continuity(p, 3)
                )

                if sh is not None:

                    p = dict(p, S=sh)

                    put(
                        3,
                        p,
                        z0
                        + 2.3
                        + shoulder_score(e, sh, l)
                        + continuity(p, 3)
                    )

    # Mode 2 tidak boleh mengambil alih marka ganda yang valid.
    if 3 in out:

        scores[3] = max(
            scores[3],
            scores.get(2, 0) + 2.4
        )

    # --------------------------------------------------------
    # MODE 4: EMPAT LAJUR
    # --------------------------------------------------------

    p, z = four_layout(e)

    if p is not None:

        competing = max(
            scores.values(),
            default=0.
        )

        bonus = (
            1.25
            if all(
                e.quality(p[k]['c'])[1] >= 4
                for k in ('D1', 'D2')
            )
            else 0.
        )

        put(
            4,
            p,
            3
            + sum(
                line_score(p[k])
                for k in ('L', 'M', 'R')
            )
            + mat(p['L'], p['M'])
            + mat(p['M'], p['R'])
            + 1.5
            + bonus
            + continuity(p, 4)
        )

    return out, scores

# ============================================================
# DETEKSI EMPAT LAJUR DAN MARKA PUTUS-PUTUS
# ============================================================

def four_layout(e):

    h, w = e.h, e.w

    L, A, B = e.lab.transpose(2, 0, 1)

    u = L.astype(np.uint8)

    top = cv2.morphologyEx(
        u,
        cv2.MORPH_TOPHAT,
        np.ones(
            (1, max(11, round(.035 * w) | 1)),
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

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)

    eligible = (
        (st[1:, 3] >= .055 * h)
        & (st[1:, 4] >= .00012 * w * h)
    )

    if eligible.sum() < 3:
        return None, -1

    rows = []

    for y in range(round(.52 * h), round(.91 * h)):

        x = np.array([
            (a + b - 1) / (2 * w)
            for a, b in runs(mask[y])
            if a > 1
            and b < w - 1
            and b - a <= max(8, .025 * w)
        ])

        rows.append((
            float(ty(y, h)),
            x
        ))

    t = np.array([
        v for v, _ in rows
    ])

    n = max([
        len(x) for _, x in rows
    ] + [1])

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

        return xx[j, i], r[j, i]

    ds = []

    for i in np.argsort(-st[1:, 4])[:35] + 1:

        x, y, ww, hh, area = st[i]

        if (
            hh < .055 * h
            or area < .00012 * w * h
        ):
            continue

        yy, xs = np.where(
            lab[y:y + hh, x:x + ww] == i
        )

        uy = np.unique(yy)

        ts = ty(uy + y, h)

        X = np.array([
            np.median(xs[yy == j]) + x
            for j in uy
        ]) / w

        if len(ts) < 8:
            continue

        c = np.polyfit(ts, X, 2)

        lo, hi = ts.min(), ts.max()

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

            lo, hi = ts.min(), ts.max()

            c = np.polyfit(ts, X, 2)

            # Huber IRLS robust fitting.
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
                dist(c, d['c']) < .016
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

    # Pemeriksaan pembagi lajur putus-putus.
    def divide(a, b):

        g = cx(b - a, t)

        p = cx((a + b) / 2, t)

        x, r = nearest((a + b) / 2)

        ok = (
            (t > -.23)
            & (t < .76)
            & (g > .045)
            & (p > .03)
            & (p < .97)
        )

        hit = ok & (
            r < np.minimum(
                .018,
                np.maximum(.008, .12 * g)
            )
        )

        iy = np.rint(
            cy(t, h)
        ).astype(int)

        ix = np.rint(
            np.where(
                np.isfinite(x),
                x,
                0
            ) * w
        ).astype(int)

        for j in np.flatnonzero(hit):

            i = ix[j]

            y = iy[j]

            k = max(3, round(w * .007))

            if i < k + 3 or i >= w - k - 3:

                hit[j] = False

                continue

            if (
                not e.near[y, i]
                and not e.raw[
                    y,
                    max(0, i - k):min(w, i + k + 1)
                ].any()
            ):

                hit[j] = False

                continue

            peak = float(L[y, i])

            fl = max(
                np.mean(L[y, i - k - 2:i - k + 1]),
                np.mean(L[y, i + k - 1:i + k + 2])
            )

            if peak < 125 or peak - fl < 30:
                hit[j] = False

        n = hit.sum()

        q = n / max(1, ok.sum())

        if n < max(5, .014 * h) or not .045 < q < .82:
            return None, 0

        ids = np.flatnonzero(hit)

        groups = [
            z for z in np.split(
                ids,
                np.where(
                    np.diff(ids) > max(2, .012 * h)
                )[0] + 1
            )
            if len(z) >= 3
        ]

        if not groups or sum(map(len, groups)) < 5:
            return None, 0

        frac = float(
            np.clip(
                np.median(
                    (
                        x[hit] - cx(a, t[hit])
                    ) / g[hit]
                ),
                .35,
                .65
            )
        )

        c = a + frac * (b - a)

        z = fit(
            t[hit],
            x[hit],
            c,
            tol=.007
        )

        measured = (
            z is not None
            and dist(z, c) < .018
            and ordered([
                mark(a),
                mark(z),
                mark(b)
            ], .012)
        )

        if measured:
            c = z

        return (
            mark(
                c,
                'pembagi putus-putus',
                measured,
                q
            ),
            len(groups)
        )

    best = None

    score = -1

    for l, m, r in combinations(
        sorted(
            ds,
            key=lambda d: cx(d['c'], 0)
        ),
        3
    ):

        a, b, c = [
            d['c']
            for d in (l, m, r)
        ]

        if (
            l['hi'] < .44
            or m['hi'] < .23
            or r['hi'] < .035
            or max(
                l['lo'],
                m['lo'],
                r['lo']
            ) > -.025
        ):
            continue

        if (
            not ordered([l, m, r], .015)
            or not ratio(a, b, c)
            or cx(c - a, .2) < .40
        ):
            continue

        if min(
            e.local_material(a, b),
            e.local_material(b, c)
        ) < .72:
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
            6.6
            + 1.1 * (l['q'] + m['q'] + r['q'])
            + d1['q']
            + d2['q']
            + .22 * min(g1 + g2, 5)
        )

        if s > score:

            best = {
                'L': l,
                'D1': d1,
                'M': m,
                'D2': d2,
                'R': r
            }

            score = s

    return best, score

# ============================================================
# ADAPTIVE EMA SMOOTHING
# ============================================================

ANCHOR = np.array([0., .35, .70])

MATRIX = np.linalg.inv(
    np.column_stack((
        ANCHOR ** 2,
        ANCHOR,
        np.ones(3)
    ))
)

ORDER = {
    2: ['L', 'M', 'R'],
    3: ['S', 'L', 'M', 'R'],
    4: ['L', 'D1', 'M', 'D2', 'R']
}

def ema_gain(alpha, dt):

    # Alpha disesuaikan terhadap FPS sumber.
    return (
        1 - (1 - alpha) ** (max(.001, dt) * 60)
    )

class TemporalFilter:

    def __init__(self, d, method):

        self.x = cx(d['c'], ANCHOR)

        self.age = 0.

        self.last = d.copy()

        self.method = method

        self.q = d['q']

    def update(self, d, dt, alpha, hold=.25):

        self.age += dt

        if d is not None:

            z = cx(d['c'], ANCHOR)

            r = z - self.x

            err = float(np.max(abs(r)))

            if self.method == 'off':

                self.x = z

                self.age = 0.

                self.last = d.copy()

                return dict(d)

            if err < .065:

                gain = (
                    alpha
                    if self.method == 'ema'
                    else float(
                        np.clip(
                            alpha * (
                                .65
                                + .55 * np.clip(d['q'], 0, 1)
                            )
                            + 4 * err,
                            .12,
                            .90
                        )
                    )
                )

                gain = ema_gain(gain, dt)

                self.x += gain * r

                self.age = 0.

                self.last = d.copy()

                self.q += (
                    ema_gain(.25, dt)
                    * (d['q'] - self.q)
                )

                return dict(
                    d,
                    c=MATRIX @ self.x,
                    q_ema=float(self.q)
                )

        # Riwayat hanya digunakan dalam waktu terbatas.
        if self.age > hold or self.method == 'off':
            return None

        return dict(
            self.last,
            c=MATRIX @ self.x,
            actual=False,
            q_ema=float(self.q)
        )

# ============================================================
# EMA BATAS KORIDOR ASPAL
# ============================================================

class RoadEMA:

    def __init__(self):
        self.bounds = None

    def update(self, e, a, dt):

        h, w = e.h, e.w

        road = e.surface.copy()

        if a.smoothing == 'off':
            return road

        valid = e.corridor.any(axis=1)

        left = np.argmax(
            e.corridor > 0,
            axis=1
        )

        right = w - np.argmax(
            e.corridor[:, ::-1] > 0,
            axis=1
        )

        cur = np.column_stack(
            (left, right)
        ).astype(float) / w

        cur[~valid] = np.nan

        if (
            self.bounds is None
            or self.bounds.shape != cur.shape
        ):

            self.bounds = cur.copy()

        else:

            ok = (
                valid
                & np.isfinite(self.bounds).all(axis=1)
            )

            delta = cur[ok] - self.bounds[ok]

            gain = np.clip(
                a.alpha_aspal + 5 * np.abs(delta),
                a.alpha_aspal,
                1
            )

            if a.smoothing == 'ema':

                gain = np.full_like(
                    delta,
                    a.alpha_aspal
                )

            gain = 1 - (1 - gain) ** (dt * 60)

            cur[ok] = (
                self.bounds[ok]
                + gain * delta
            )

            self.bounds = cur.copy()

        # EMA hanya membatasi mask aspal aktual.
        lo = np.maximum(
            left,
            np.ceil(
                np.minimum(
                    cur[:, 0] * w,
                    left + .006 * w
                )
            )
        )

        hi = np.minimum(
            right,
            np.floor(
                np.maximum(
                    cur[:, 1] * w,
                    right - .006 * w
                )
            )
        )

        xx = np.arange(w)[None, :]

        keep = (
            (xx >= lo[:, None])
            & (xx < hi[:, None])
        )

        road[valid] &= (
            keep[valid].astype(np.uint8) * 255
        )

        road |= (
            e.surface
            & (e.paint.astype(np.uint8) * 255)
        )

        return road

# ============================================================
# EMA RASIO LEBAR LAJUR
# ============================================================

class WidthEMA:

    def __init__(self):
        self.value = {}

    def check(self, mode, p, a, dt):

        keys = ORDER[mode]

        if a.smoothing == 'off' or not all(
            k in p and p[k]['actual']
            for k in keys
        ):
            return True

        xs = np.array([
            cx(p[k]['c'], ANCHOR)
            for k in keys
        ])

        gaps = np.diff(xs, axis=0)

        if np.min(gaps) <= 0:
            return False

        z = gaps / np.sum(gaps, axis=0)

        old = self.value.get(mode)

        if old is not None:

            err = float(
                np.max(abs(z - old))
            )

            q = min(
                p[k]['q']
                for k in keys
            )

            if err > .23 and q < .30:
                return False

            gain = ema_gain(
                min(.85, a.alpha_lebar + err),
                dt
            )

            z = old + gain * (z - old)

        self.value[mode] = z

        return True

# ============================================================
# MEMORI REFERENSI JALUR
# ============================================================

class Memory:

    def __init__(self, path):

        self.path = Path(path)

        self.data = []

        try:

            for d in json.loads(
                self.path.read_text(encoding='utf8')
            ):

                v = np.asarray(d['descriptor'])

                r = float(d['ratio'])

                if (
                    v.shape == (144,)
                    and np.isfinite(v).all()
                    and .3 <= r <= .7
                ):

                    self.data.append((v, r))

        except (OSError, ValueError, KeyError, TypeError):
            pass

    def find(self, v):

        if not self.data:
            return None

        a, r = min(
            self.data,
            key=lambda d: np.mean(abs(v - d[0]))
        )

        return (
            r
            if np.mean(abs(v - a)) < .075
            else None
        )

    def save(self, v, r):

        self.data = (
            self.data + [(v, r)]
        )[-150:]

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        tmp = self.path.with_suffix('.tmp')

        tmp.write_text(
            json.dumps([
                dict(
                    descriptor=a.tolist(),
                    ratio=b
                )
                for a, b in self.data
            ]),
            encoding='utf8'
        )

        tmp.replace(self.path)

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
            (v - v.mean()) / max(15., v.std()),
            -3,
            3
        ) / 6 + .5
    ).ravel()

# ============================================================
# VALIDASI MODEL AKHIR
# ============================================================

def valid_model(mode, p, e, occluded=False):

    if mode not in ORDER or not all(
        k in p for k in ('L', 'M')
    ):
        return False

    if (
        mode == 3
        and 'S' not in p
        and not all(k in p for k in ('L', 'M'))
    ):
        return False

    if mode == 4 and not all(
        k in p for k in ORDER[4]
    ):
        return False

    ds = [
        p[k]
        for k in ORDER[mode]
        if k in p
    ]

    if (
        not all(
            np.isfinite(d['c']).all()
            and abs(d['c'][0]) < 2.8
            for d in ds
        )
        or not ordered(ds, .008)
    ):
        return False

    # Gunakan material lokal agar objek tidak merusak
    # seluruh koridor deteksi.
    for a, b in zip(ds, ds[1:]):

        if e.local_material(
            a['c'],
            b['c']
        ) < (.32 if occluded else .58):

            return False

    if mode == 3 and 'S' in p:

        if not valid_shoulder(
            e,
            p['S'],
            p['L'],
            p['M'],
            holding=occluded
        ):
            return False

    if mode in (2, 3):

        g = cx(
            p['M']['c'] - p['L']['c'],
            Q
        )

        if np.median(g) > .48 or g.min() < .02:
            return False

        if 'R' in p and not ratio(
            p['L']['c'],
            p['M']['c'],
            p['R']['c']
        ):
            return False

        if 'R' not in p and not occluded:

            expected = (
                p['M']['c']
                + (p['M']['c'] - p['L']['c'])
            )

            if mode == 3:

                if (
                    cx(expected, .40) < .97
                    and e.blocked(expected) < .20
                ):
                    return False

            elif (
                cx(p['M']['c'], .55) < .79
                or cx(p['L']['c'], .65) > .53
            ):
                return False

    for k in ('L', 'M', 'R'):

        if k not in p:
            continue

        d = p[k]

        if d['kind'] == 'tepi aspal':

            if k == 'M' or (k == 'L' and mode == 3):
                return False

            if e.edge_error(d['c'], k) > .035:
                return False

        elif d['actual'] and mode != 4:

            q, n, span = e.quality(d['c'])

            if n < 4 or (k != 'M' and q < .22):
                return False

    return True

# ============================================================
# DETEKTOR UTAMA
# ============================================================

class LaneDetector:

    def __init__(self, a, fps):

        self.a = a

        self.fps = fps

        self.mem = Memory(a.referensi)

        self.reset()

        self.gray = None

        self.i = 0

        self.ref = None

    def reset(self):

        self.mode = None

        self.votes = []

        self.filters = {}

        self.last = {}

        self.age = 0.

        self.last_scan = -999

        self.last_good = {}

        self.good_age = 99.

        self.failures = 0

        self.road_ema = RoadEMA()

        self.width_ema = WidthEMA()

        self.conf = {
            2: 0.,
            3: 0.,
            4: 0.
        }

        self.double_age = 99.

        self.last_double = None

    def activate(self, mode):

        self.mode = mode

        self.filters = {}

        self.last = {}

        self.last_good = {}

        self.good_age = 99.

        self.age = 0.

        self.failures = 0

        self.width_ema = WidthEMA()

    def detect(self, f):

        self.i += 1

        dt = 1 / self.fps

        self.age += dt

        self.good_age += dt

        self.double_age += dt

        self.ref = None

        g = cv2.resize(
            cv2.cvtColor(
                f,
                cv2.COLOR_BGR2GRAY
            ),
            (64, 36)
        )

        # Reset jika terjadi perubahan adegan besar.
        if (
            self.gray is not None
            and np.mean(cv2.absdiff(g, self.gray)) > 35
        ):
            self.reset()

        self.gray = g

        scan = (
            self.i - self.last_scan >= self.a.interval
            or not self.last
        )

        e = Evidence(
            f,
            not self.a.tanpa_mask_kap,
            self.a.deteksi_objek == 'guard',
            full=scan,
            prior=self.last
        )

        mask = (
            e.mask,
            self.road_ema.update(e, self.a, dt),
            e.raw.astype(np.uint8) * 255,
            e.objects,
            e.nonroad
        )

        obs = {}

        # ----------------------------------------------------
        # Pencarian global secara periodik
        # ----------------------------------------------------

        if scan:

            self.last_scan = self.i

            ds, _ = candidates(
                e,
                self.last
            )

            opts, scores = classify(
                e,
                ds,
                self.last,
                self.mode
            )

            opts = {
                k: v
                for k, v in opts.items()
                if valid_model(k, v, e)
                and (
                    self.a.mode == 'auto'
                    or k == int(self.a.mode)
                )
            }

            # Pertahankan identitas marka ganda
            # ketika bukti sesaat tidak lengkap.
            if 3 in opts:

                self.double_age = 0.

                self.last_double = (
                    opts[3]['L']['c'].copy()
                )

            elif (
                self.mode == 3
                and self.last
                and self.double_age < .80
                and 2 in opts
            ):

                candidate = opts[2]

                compatible = all(
                    k in self.last
                    and dist(
                        candidate[k]['c'],
                        self.last[k]['c']
                    ) < .045
                    for k in ('L', 'M')
                )

                if compatible:

                    opts[3] = dict(
                        candidate,
                        L=dict(
                            candidate['L'],
                            kind='marka ganda'
                        )
                    )

                    scores[3] = scores[2] + .6

                else:

                    opts.pop(2, None)

            raw = (
                max(opts, key=lambda k: scores[k])
                if opts
                else None
            )

            # EMA skor setiap mode.
            top = (
                scores[raw]
                if raw is not None
                else 1.
            )

            for k in ORDER:

                z = (
                    .5 + .5 * min(
                        1,
                        scores[k] / max(top, 1e-6)
                    )
                    if k in opts
                    else 0.
                )

                if k != raw:
                    z *= .45

                gain = (
                    1.
                    if self.a.smoothing == 'off'
                    else self.a.alpha_mode
                )

                self.conf[k] += (
                    gain * (z - self.conf[k])
                )

            self.votes = (
                self.votes + [raw]
            )[-5:]

            if raw == self.mode and raw is not None:

                self.age = 0.

                obs = opts[raw]

            elif raw is not None:

                need = (
                    1
                    if raw == 2 and self.mode is None
                    else (
                        3
                        if raw == 2
                        or raw == 4 and self.mode is not None
                        else 2
                    )
                )

                if raw == 2 and self.mode in (3, 4):
                    need = 4

                if (
                    len(self.votes) >= need
                    and all(
                        k == raw
                        for k in self.votes[-need:]
                    )
                    and (
                        need == 1
                        or self.conf[raw] >= .45
                    )
                ):

                    self.activate(raw)

                    self.votes = []

                    obs = opts[raw]

                elif self.mode in opts:

                    obs = opts[self.mode]

                    self.age = 0.

        if self.mode is None:

            return {}, None, 'validasi marka', mask

        # ----------------------------------------------------
        # Tracking marka berdasarkan piksel aktual
        # ----------------------------------------------------

        for k, d in self.last.items():

            if k in obs:
                continue

            kind = (
                self.filters[k].last['kind']
                if k in self.filters
                else d['kind']
            )

            if kind == 'tepi bahu lokal' and k == 'S':

                if 'L' in self.last and 'M' in self.last:

                    l = obs.get(
                        'L',
                        self.last['L']
                    )

                    m = obs.get(
                        'M',
                        self.last['M']
                    )

                    z = e.boundary('L')

                    if (
                        z is None
                        or not valid_shoulder(e, z, l, m)
                        or dist(z['c'], d['c']) > .035
                    ) and scan:

                        z = e.shoulder_edge(l, m)

                    if (
                        z is not None
                        and dist(z['c'], d['c']) < .035
                        and valid_shoulder(e, z, l, m)
                    ):

                        obs[k] = dict(
                            z,
                            kind='tepi bahu lokal'
                        )

            elif kind == 'tepi aspal' and k in ('S', 'L', 'R'):

                z = e.boundary(
                    'R' if k == 'R' else 'L'
                )

                if (
                    z is not None
                    and dist(z['c'], d['c']) < .045
                ):

                    obs[k] = z

            else:

                gate = (
                    .010
                    if self.mode == 3 and k == 'L'
                    else (
                        .012
                        if k in ('D1', 'D2')
                        else .016
                    )
                )

                z = e.track(d, gate)

                if (
                    z is not None
                    and e.quality(z['c'])[1] >= 4
                ):

                    if self.mode == 3 and k == 'L':
                        z['kind'] = 'marka ganda'

                    obs[k] = z

        # ----------------------------------------------------
        # Pemulihan marka menggunakan referensi
        # ----------------------------------------------------

        v = descriptor(f)

        if (
            self.mode == 2
            and 'L' in obs
            and 'R' in obs
            and 'M' not in obs
        ):

            r = self.mem.find(v)

            if r is not None:

                c = (
                    obs['L']['c']
                    + r * (
                        obs['R']['c']
                        - obs['L']['c']
                    )
                )

                z = e.track(mark(c), .015)

                if z is not None:
                    obs['M'] = z

        # ----------------------------------------------------
        # Adaptive EMA setiap garis
        # ----------------------------------------------------

        result = {}

        for k in ORDER[self.mode]:

            d = obs.get(k)

            if k not in self.filters:

                if d is not None:

                    self.filters[k] = TemporalFilter(
                        d,
                        self.a.smoothing
                    )

                    result[k] = d

            else:

                z = self.filters[k].update(
                    d,
                    dt,
                    self.a.alpha,
                    self.a.hold
                )

                if z is not None:

                    result[k] = z

                elif d is not None and scan:

                    self.filters[k] = TemporalFilter(
                        d,
                        self.a.smoothing
                    )

                    result[k] = d

        # ----------------------------------------------------
        # Pemulihan batas kanan aktual
        # ----------------------------------------------------

        if (
            self.mode in (2, 3)
            and 'R' not in result
            and all(
                k in result
                for k in ('L', 'M')
            )
        ):

            a, b = (
                result['L']['c'],
                result['M']['c']
            )

            r = e.boundary('R')

            if (
                r is not None
                and ratio(a, b, r['c'])
                and ordered(
                    [
                        result['L'],
                        result['M'],
                        r
                    ],
                    .008
                )
                and e.local_material(b, r['c']) >= .78
            ):

                result['R'] = r

                self.filters['R'] = TemporalFilter(
                    r,
                    self.a.smoothing
                )

        # Tolak batas kanan yang keluar koridor.
        if (
            self.mode in (2, 3)
            and 'R' in result
            and 'M' in result
        ):

            if (
                not ordered(
                    [result['M'], result['R']],
                    .008
                )
                or e.local_material(
                    result['M']['c'],
                    result['R']['c']
                ) < (
                    .38
                    if not result['R']['actual']
                    else .55
                )
            ):

                result.pop('R')

                self.filters.pop('R', None)

        # ----------------------------------------------------
        # Occlusion Handling
        # ----------------------------------------------------

        if (
            all(k in obs for k in ('L', 'M'))
            and valid_model(
                self.mode,
                obs,
                e,
                occluded=True
            )
        ):

            self.age = 0.

        if self.age > max(.40, self.a.hold + .10):

            self.reset()

            return {}, None, 'validasi ulang mode', mask

        # Bahu yang tidak valid tidak menghapus
        # lajur kendaraan yang masih terdeteksi.
        if (
            self.mode == 3
            and 'S' in result
            and not valid_model(
                3,
                result,
                e,
                occluded=not result['S']['actual']
            )
        ):

            reduced = {
                k: v
                for k, v in result.items()
                if k != 'S'
            }

            if valid_model(
                3,
                reduced,
                e,
                occluded=any(
                    not d['actual']
                    for d in reduced.values()
                )
            ):

                result = reduced

                self.filters.pop('S', None)

                self.last_scan = -999

        # ----------------------------------------------------
        # Pemulihan lajur yang masih terlihat
        # ----------------------------------------------------

        if not valid_model(
            self.mode,
            result,
            e,
            occluded=any(
                not d['actual']
                for d in result.values()
            )
        ):

            if (
                scan
                and valid_model(self.mode, obs, e)
                and (
                    self.failures >= 2
                    or self.good_age > self.a.hold
                    or not self.last_good
                    or all(
                        dist(
                            d['c'],
                            self.last_good[k]['c']
                        ) < .075
                        for k, d in obs.items()
                        if k in self.last_good
                    )
                )
            ):

                self.filters = {
                    k: TemporalFilter(
                        d,
                        self.a.smoothing
                    )
                    for k, d in obs.items()
                }

                result = obs

            elif (
                self.mode in (2, 3)
                and self.last_good
                and self.good_age <= self.a.hold
                and self.a.smoothing != 'off'
            ):

                partial = {}

                for k1, k2 in [
                    ('L', 'M'),
                    ('M', 'R')
                ]:

                    if not all(
                        k in result
                        and k in self.last_good
                        for k in (k1, k2)
                    ):
                        continue

                    if not all(
                        dist(
                            result[k]['c'],
                            self.last_good[k]['c']
                        ) < .035
                        and e.quality(
                            result[k]['c']
                        )[1] >= 5
                        for k in (k1, k2)
                    ):
                        continue

                    if (
                        not ordered(
                            [result[k1], result[k2]],
                            .018
                        )
                        or e.local_material(
                            result[k1]['c'],
                            result[k2]['c']
                        ) < .60
                    ):
                        continue

                    oldgap = cx(
                        self.last_good[k2]['c']
                        - self.last_good[k1]['c'],
                        Q
                    )

                    newgap = cx(
                        result[k2]['c']
                        - result[k1]['c'],
                        Q
                    )

                    if np.median(abs(newgap - oldgap)) > .035:
                        continue

                    partial.update({
                        k1: result[k1],
                        k2: result[k2]
                    })

                self.last_scan = -999

                if partial:

                    result = partial

                elif (
                    valid_model(
                        self.mode,
                        self.last_good,
                        e,
                        occluded=True
                    )
                    and sum(
                        e.quality(d['c'])[1] >= 5
                        for d in self.last_good.values()
                    ) >= 2
                ):

                    result = {
                        k: dict(d, actual=False)
                        for k, d in self.last_good.items()
                    }

                else:

                    self.failures += 1

                    self.last = {}

                    self.filters = {}

                    if self.failures >= 3:
                        self.reset()

                    return (
                        {},
                        None,
                        'validasi ulang geometri',
                        mask
                    )

            else:

                self.last_scan = -999

                if (
                    self.a.smoothing != 'off'
                    and self.good_age <= self.a.hold
                    and self.last_good
                    and valid_model(
                        self.mode,
                        self.last_good,
                        e,
                        occluded=True
                    )
                    and sum(
                        e.quality(d['c'])[1] >= 5
                        for d in self.last_good.values()
                    ) >= 2
                ):

                    result = {
                        k: dict(d, actual=False)
                        for k, d in self.last_good.items()
                    }

                else:

                    self.failures += 1

                    self.last = {}

                    self.filters = {}

                    if self.failures >= 3:
                        self.reset()

                    return (
                        {},
                        None,
                        'validasi ulang geometri',
                        mask
                    )

        # ----------------------------------------------------
        # Validasi rasio lebar lajur dengan EMA
        # ----------------------------------------------------

        if (
            valid_model(self.mode, obs, e)
            and not self.width_ema.check(
                self.mode,
                obs,
                self.a,
                dt
            )
        ):

            self.last = {}

            self.filters = {}

            return {}, None, 'validasi ulang lebar', mask

        self.last = result

        self.failures = 0

        # Riwayat hanya diperbarui oleh batas terukur.
        if (
            valid_model(
                self.mode,
                result,
                e,
                occluded=True
            )
            and all(
                d['actual']
                for d in result.values()
            )
        ):

            core = all(
                k in result
                and e.quality(
                    result[k]['c']
                )[1] >= 6
                for k in ('L', 'M')
            )

            if core:

                self.last_good = {
                    k: d.copy()
                    for k, d in result.items()
                }

                self.good_age = 0.

        # Referensi hanya dari mode 2 yang valid.
        if self.mode == 2 and all(
            k in obs
            and obs[k]['actual']
            and obs[k]['q'] > .35
            for k in ('L', 'M', 'R')
        ):

            a, b, c = [
                obs[k]['c']
                for k in ('L', 'M', 'R')
            ]

            r = float(
                np.median(
                    cx(b - a, Q) / cx(c - a, Q)
                )
            )

            if .3 <= r <= .7:
                self.ref = (v, r)

        # ----------------------------------------------------
        # Status hasil deteksi
        # ----------------------------------------------------

        status = {
            2: '2 lajur',
            3: '3 area - bahu',
            4: '4 lajur'
        }[self.mode]

        if any(
            not d['actual']
            for d in result.values()
        ):

            status += ' / estimasi'

        if (
            np.count_nonzero(
                e.objects[y0(e.h):]
            ) > .001 * e.h * e.w
        ):

            status += ' / penghalang'

        if self.mode == 3 and 'S' not in result:

            status += ' / batas bahu belum valid'

        if 'L' not in result:

            status += ' / kiri belum valid'

        if 'R' not in result:

            status += ' / kanan belum valid'

        return result, self.mode, status, mask

# ============================================================
# OVERLAY PROTECTION
# ============================================================

def overlay_mask(
    road,
    p,
    mode,
    enabled=True,
    raw=None,
    objects=None,
    nonroad=None
):

    # Mask objek tidak boleh terisi kembali oleh overlay.
    if objects is None:
        objects = np.zeros_like(road)

    safe = cv2.bitwise_not(objects)

    if nonroad is not None:
        safe &= cv2.bitwise_not(nonroad)

    if not enabled or mode not in ORDER:
        return road & safe

    h, w = road.shape

    keys = [
        k for k in ORDER[mode]
        if k in p
    ]

    if len(keys) < 2:
        return road & safe

    poly = np.zeros_like(road)

    cv2.fillPoly(
        poly,
        [
            np.vstack((
                points(p[keys[0]], h, w),
                points(p[keys[-1]], h, w)[::-1]
            ))
        ],
        255
    )

    base = road.copy()

    if raw is not None:
        base |= raw & poly

    base &= poly & safe

    # Mengisi celah internal pendek akibat bayangan.
    kx = max(3, round(.12 * w) | 1)

    ky = max(3, round(.10 * h) | 1)

    filled = cv2.morphologyEx(
        base,
        cv2.MORPH_CLOSE,
        np.ones((1, kx), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    filled = cv2.morphologyEx(
        filled,
        cv2.MORPH_CLOSE,
        np.ones((ky, 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Mask penghalang diterapkan lagi setelah pengisian overlay.
    return (base | filled) & poly & safe

# ============================================================
# KOORDINAT MARKA
# ============================================================

def points(d, h, w, t=T):

    return np.rint(
        np.column_stack((
            cx(d['c'], t) * w,
            cy(t, h)
        ))
    ).astype(np.int32)

def coords(d, h, w, hood, road=None):

    vis = visible(h, w, hood)

    if road is not None:

        vis &= cv2.resize(
            road,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

    return [
        [int(x), int(y)]
        for x, y in points(
            d,
            h,
            w,
            np.linspace(.03, .96, 9)
        )
        if 0 <= x < w
        and 0 <= y < h
        and vis[y, x]
    ]

# ============================================================
# VISUALISASI HASIL DETEKSI
# ============================================================

def draw(f, p, mode, status, mask, a, original=None):

    h, w = f.shape[:2]

    oh, ow = original or (h, w)

    hood = not a.tanpa_mask_kap

    vis = visible(h, w, hood)

    road = cv2.resize(
        mask[1],
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    objects = (
        cv2.resize(
            mask[3],
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )
        if len(mask) > 3
        else np.zeros_like(road)
    )

    nonroad = (
        cv2.resize(
            mask[4],
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )
        if len(mask) > 4
        else None
    )

    vis &= overlay_mask(
        road,
        p,
        mode,
        a.overlay_objek == 'isi',
        cv2.resize(
            mask[2],
            (w, h),
            interpolation=cv2.INTER_NEAREST
        ),
        objects,
        nonroad
    )

    out = f.copy()

    scale = w / 1280

    if a.debug_aspal:

        out[road > 0] = cv2.addWeighted(
            out,
            .5,
            np.full_like(out, (0, 200, 0)),
            .5,
            0
        )[road > 0]

    if a.debug:

        out[
            cv2.resize(
                mask[0],
                (w, h),
                interpolation=cv2.INTER_NEAREST
            ) > 0
        ] = (0, 0, 255)

        # Mask penghalang ditampilkan biru.
        out[objects > 0] = (255, 80, 0)

    # Fungsi penulisan label.
    def text(
        msg,
        x,
        y,
        col=(255, 255, 255),
        size=.75,
        th=2,
        center=False
    ):

        fs = max(.30, size * scale)

        th = max(1, round(th * scale))

        (tw, hh), base = cv2.getTextSize(
            msg,
            0,
            fs,
            th
        )

        if center:
            x -= tw / 2

        cv2.putText(
            out,
            msg,
            (
                int(np.clip(x, 2, max(2, w - tw - 2))),
                int(np.clip(y, hh + 2, h - base - 2))
            ),
            0,
            fs,
            col,
            th,
            cv2.LINE_AA
        )

    if mode is not None:

        # Pembagian area mode 4.
        if mode == 4:

            regions = [
                ('L', 'D1', GREEN, 'KIRI 1'),
                ('D1', 'M', GREEN, 'KIRI 2'),
                ('M', 'D2', RED, 'KANAN 1'),
                ('D2', 'R', RED, 'KANAN 2')
            ]

            keys = ORDER[4]

        else:

            regions = [
                ('L', 'M', GREEN, 'JALUR KIRI'),
                ('M', 'R', RED, 'JALUR KANAN')
            ]

            keys = ['L', 'M', 'R']

        if mode == 3 and not a.tanpa_bahu:

            regions.insert(
                0,
                ('S', 'L', ORANGE, 'BAHU JALAN')
            )

            keys = ['S'] + keys

        if not a.tampil_semua:

            regions = [
                r for r in regions
                if r[2] == GREEN
            ]

            keys = [
                k for k in keys
                if k in ('L', 'D1', 'M')
            ]

        layer = out.copy()

        area = np.zeros((h, w), np.uint8)

        labels = []

        for l, r, c, msg in regions:

            if l not in p or r not in p:
                continue

            poly = np.vstack((
                points(p[l], h, w),
                points(p[r], h, w)[::-1]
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

            for t in (.46, .32, .18, .60):

                x1 = max(
                    0,
                    cx(p[l]['c'], t) * w
                )

                x2 = min(
                    w - 1,
                    cx(p[r]['c'], t) * w
                )

                x = round((x1 + x2) / 2)

                y = round(cy(t, h))

                tw = cv2.getTextSize(
                    msg,
                    0,
                    max(.3, .85 * scale),
                    max(1, round(3 * scale))
                )[0][0]

                if (
                    x2 - x1 > tw + 8
                    and 0 <= x < w
                    and vis[y, x]
                ):

                    labels.append((msg, x, y))

                    break

        # Overlay transparan dengan mask final.
        cv2.copyTo(
            cv2.addWeighted(
                out,
                1 - a.opacity,
                layer,
                a.opacity,
                0
            ),
            area & vis,
            out
        )

        layer = out.copy()

        ct = []

        for k in keys:

            if k not in p:
                continue

            d = p[k]

            col = COL[k]

            cv2.polylines(
                layer,
                [points(d, h, w)],
                False,
                col,
                max(2, round(4 * scale)),
                cv2.LINE_AA
            )

            if not a.tanpa_koordinat:

                for ox, oy in coords(
                    d,
                    oh,
                    ow,
                    hood,
                    mask[1]
                ):

                    x = round(ox * w / ow)

                    y = round(oy * h / oh)

                    if (
                        0 <= x < w
                        and 0 <= y < h
                        and vis[y, x]
                    ):

                        cv2.circle(
                            layer,
                            (x, y),
                            max(2, round(4 * scale)),
                            col,
                            -1,
                            cv2.LINE_AA
                        )

                        ct.append((
                            f'{ox},{oy}',
                            x + 7,
                            y - 4,
                            col
                        ))

        # Garis marka tetap terlihat meskipun mask material
        # memiliki celah kecil.
        paint = cv2.resize(
            mask[0],
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        paint = cv2.dilate(
            paint,
            np.ones((5, 5), np.uint8)
        )

        # Garis tidak boleh menimpa mask penghalang.
        line_vis = (
            (vis | paint)
            & visible(h, w, hood)
            & cv2.bitwise_not(objects)
        )

        cv2.copyTo(layer, line_vis, out)

        for msg, x, y in labels:

            text(
                msg,
                x,
                y,
                size=.85,
                th=3,
                center=True
            )

        for msg, x, y, col in ct:

            text(msg, x, y, col, .49)

    if a.tampil_roi:

        cv2.line(
            out,
            (0, y0(h)),
            (w - 1, y0(h)),
            COL['R'],
            2
        )

    text(
        'Status: ' + status,
        .08 * w,
        .06 * h
    )

    return out

# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description=TITLE
    )

    # Konfigurasi sumber dan output.
    for k, v in [
        ('source', 'video_jalan.mp4'),
        ('save', ''),
        ('koordinat', ''),
        ('referensi', 'referensi_jalur.json')
    ]:

        ap.add_argument(
            '--' + k,
            default=v
        )

    # Konfigurasi performa.
    for k, v in [
        ('lebar', 640),
        ('interval', 5),
        ('thread', 4),
        ('preview-lebar', 800)
    ]:

        ap.add_argument(
            '--' + k,
            type=int,
            default=v
        )

    # Konfigurasi EMA dan overlay.
    for k, v in [
        ('mulai', 0.),
        ('durasi', 0.),
        ('warmup', 0.),
        ('alpha', .35),
        ('alpha-aspal', .35),
        ('alpha-lebar', .25),
        ('alpha-mode', .45),
        ('opacity', .75),
        ('hold', .35)
    ]:

        ap.add_argument(
            '--' + k,
            type=float,
            default=v
        )

    for k in (
        'tanpa-tampil',
        'tanpa-koordinat',
        'tampil-roi',
        'tanpa-mask-kap',
        'tanpa-bahu',
        'debug',
        'debug-aspal'
    ):

        ap.add_argument(
            '--' + k,
            action='store_true'
        )

    group = ap.add_mutually_exclusive_group()

    group.add_argument(
        '--tampil-semua',
        dest='tampil_semua',
        action='store_true'
    )

    group.add_argument(
        '--hanya-kiri',
        dest='tampil_semua',
        action='store_false'
    )

    ap.set_defaults(tampil_semua=True)

    ap.add_argument(
        '--smoothing',
        choices=[
            'adaptive-ema',
            'ema',
            'off'
        ],
        default='adaptive-ema'
    )

    ap.add_argument(
        '--mode',
        choices=[
            'auto',
            '2',
            '3',
            '4'
        ],
        default='auto'
    )

    ap.add_argument(
        '--deteksi-objek',
        choices=[
            'guard',
            'off'
        ],
        default='guard'
    )

    ap.add_argument(
        '--overlay-objek',
        choices=[
            'isi',
            'ketat'
        ],
        default='isi'
    )

    a = ap.parse_args()

    # Validasi parameter.
    if (
        min(a.lebar, a.preview_lebar) < 320
        or min(a.interval, a.thread) < 1
        or min(a.mulai, a.durasi, a.warmup) < 0
        or not 0 <= a.hold <= .8
        or not 0 <= a.opacity <= 1
        or not all(
            0 < x <= 1
            for x in (
                a.alpha,
                a.alpha_aspal,
                a.alpha_lebar,
                a.alpha_mode
            )
        )
    ):

        ap.error('Parameter tidak valid')

    # Deteksi jenis sumber.
    photo = Path(a.source).suffix.lower() in (
        '.jpg',
        '.jpeg',
        '.png',
        '.bmp',
        '.webp',
        '.tif',
        '.tiff'
    )

    cam = a.source.isdigit()

    if (photo or cam) and a.mulai:

        ap.error('--mulai hanya untuk video')

    # Webcam tidak menggunakan mask kap kendaraan bawaan.
    if cam:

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

    if len(set(paths)) != len(paths):

        ap.error('Nama file harus berbeda')

    cv2.setNumThreads(a.thread)

    cap = None

    writer = None

    jf = None

    total = 0

    paused = False

    start = time.monotonic()

    try:

        # ----------------------------------------------------
        # Buka foto, video, atau webcam
        # ----------------------------------------------------

        if photo:

            f = cv2.imread(a.source)

            fps = 30.

            idx = target = 0

            if f is None:

                raise RuntimeError(
                    'Foto tidak dapat dibuka'
                )

        else:

            cap = cv2.VideoCapture(
                int(a.source)
                if cam
                else a.source
            )

            if not cap.isOpened():

                raise RuntimeError(
                    'Sumber tidak dapat dibuka'
                )

            if cam:

                cap.set(
                    cv2.CAP_PROP_BUFFERSIZE,
                    1
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            fps = (
                fps
                if 1 < fps < 241
                else 30.
            )

            target = round(a.mulai * fps)

            idx = max(
                0,
                target - round(a.warmup * fps)
            )

            if idx:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    idx
                )

        d = LaneDetector(a, fps)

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
                'w',
                encoding='utf8'
            )

        if not a.tanpa_tampil:

            cv2.namedWindow(
                TITLE,
                cv2.WINDOW_NORMAL
            )

        print(
            TITLE,
            '| FPS sumber:',
            fps,
            '| mulai proses',
            flush=True
        )

        # ----------------------------------------------------
        # Loop pemrosesan
        # ----------------------------------------------------

        while (
            not a.durasi
            or total < round(a.durasi * fps)
        ):

            if not photo:

                ok, f = cap.read()

                if not ok:
                    break

            # Deteksi dilakukan pada resolusi pemrosesan.
            small = resize(
                f,
                a.lebar
            )

            p, mode, status, mask = d.detect(small)

            if photo:

                for _ in range(3 * a.interval):

                    p, mode, status, mask = d.detect(small)

            if idx < target:

                idx += 1

                continue

            h, w = f.shape[:2]

            out = None

            # ------------------------------------------------
            # Simpan video/foto dengan resolusi asli
            # ------------------------------------------------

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

                    if not cv2.imwrite(a.save, out):

                        raise RuntimeError(
                            'Gagal menyimpan foto'
                        )

                else:

                    if writer is None:

                        writer = cv2.VideoWriter(
                            a.save,
                            cv2.VideoWriter_fourcc(*'mp4v'),
                            fps,
                            (w, h)
                        )

                        if not writer.isOpened():

                            raise RuntimeError(
                                'Gagal membuka VideoWriter'
                            )

                    writer.write(out)

            # ------------------------------------------------
            # Simpan koordinat JSONL
            # ------------------------------------------------

            if jf:

                lines = {
                    k: dict(
                        jenis=z['kind'],
                        aktual=z['actual'],
                        dukungan=float(z['q']),
                        dukungan_ema=float(
                            z.get('q_ema', z['q'])
                        ),
                        titik=coords(
                            z,
                            h,
                            w,
                            not a.tanpa_mask_kap,
                            mask[1]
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
                            skor_mode=d.conf,
                            piksel_penghalang=int(
                                np.count_nonzero(mask[3])
                            ),
                            resolusi_mask=[
                                small.shape[1],
                                small.shape[0]
                            ],
                            garis=lines
                        )
                    ) + '\n'
                )

            total += 1

            idx += 1

            stop = False

            # Informasi performa.
            if total == 1 or total % 60 == 0:

                print(
                    'Frame:',
                    total,
                    '| FPS proses:',
                    round(
                        total / max(
                            .01,
                            time.monotonic() - start
                        ),
                        1
                    ),
                    '|',
                    status,
                    flush=True
                )

            # ------------------------------------------------
            # Preview dan kontrol keyboard
            # ------------------------------------------------

            if not a.tanpa_tampil:

                while True:

                    cv2.imshow(
                        TITLE,
                        resize(
                            out,
                            min(w, a.preview_lebar)
                        )
                        if out is not None
                        else draw(
                            resize(
                                f,
                                min(w, a.preview_lebar)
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
                        30 if paused or photo else 1
                    ) & 255

                    if (
                        k in (ord('q'), 27)
                        or cv2.getWindowProperty(
                            TITLE,
                            cv2.WND_PROP_VISIBLE
                        ) < 1
                    ):

                        stop = True

                        break

                    if k in (ord('p'), 32):

                        paused = not paused

                    if k == ord('c'):

                        a.tanpa_koordinat = (
                            not a.tanpa_koordinat
                        )

                    if k == ord('k'):

                        a.tampil_semua = (
                            not a.tampil_semua
                        )

                    if k == ord('b'):

                        a.tanpa_bahu = (
                            not a.tanpa_bahu
                        )

                    if k == ord('r'):

                        a.tampil_roi = (
                            not a.tampil_roi
                        )

                    if k == ord('d'):

                        a.debug = not a.debug

                    if k == ord('a'):

                        a.debug_aspal = (
                            not a.debug_aspal
                        )

                    if k == ord('v'):

                        if d.ref is not None:

                            d.mem.save(*d.ref)

                            print(
                                'Referensi tersimpan',
                                flush=True
                            )

                        else:

                            print(
                                'Referensi belum valid',
                                flush=True
                            )

                    if k in map(ord, 'ckbrda'):

                        out = None

                    if not paused and not photo:

                        break

            if stop or photo:

                break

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
        'Selesai. Frame:',
        total
    )

# ============================================================
# EKSEKUSI PROGRAM
# ============================================================

if __name__ == '__main__':

    main()