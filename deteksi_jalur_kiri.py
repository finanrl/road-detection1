"""
Cara pakai:
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --tampil-semua
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --mulai 55 --durasi 20 --tampil-semua
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --save hasil.mp4 --tanpa-tampil
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --koordinat hasil.jsonl --tanpa-tampil
  python deteksi_jalur_kiri.py --source video_jalan.mp4 --kalibrasi --tampil-semua
  python deteksi_jalur_kiri.py --source 0
  python deteksi_jalur_kiri.py --source foto.jpg --save hasil.jpg

Tombol saat jendela tampil:
  q = keluar                   | p atau spasi = pause / lanjut
  d = mode debug (mask marka)  | c = titik x,y on/off
  r = garis ROI on/off         | k = sembunyikan / tampilkan tepi kanan jalur

Metode:
  Marka dideteksi dari top-hat luminansi (putih; kuning jika --kuning).
  Setiap garis dimodelkan sebagai parabola  x = a + b*u + c*u^2  (u = jarak vertikal
  ternormalisasi) dan dilacak dengan mencari marka di sekitar prediksi (track-before-detect).
  Koefisien a, b, c dihaluskan dengan alpha-beta. Arah belok dihitung dari kelengkungan c
  di tepi jauh ROI, dengan median temporal dan histeresis.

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
LEBAR_PROSES = 640
NAMA_GARIS = ("tepi_kiri", "tengah", "tepi_kanan")

# --- ROI & Sumbu Acuan (rasio tinggi frame)
ROI_ATAS = 0.54                      # batas atas ROI, cukup jauh untuk melihat tikungan
ROI_TINGGI = 1.0 - ROI_ATAS
Y_BAWAH = 0.84                       # batas bawah ROI (di atas kap / motor)
Y_REF = 0.74                         # pusat sumbu u;  u = (y - Y_REF*h) / h
Y_VP = 0.50                          # perkiraan titik hilang, dipakai saat inisialisasi
N_TITIK = 9                          # jumlah baris untuk keluaran JSON dan titik gambar
POSISI_MOBIL = 0.50                  # posisi pusat mobil pada bagian bawah frame (rasio lebar)

# --- Marka
KW_TOPHAT = 17                       # lebar elemen struktur horizontal (pada lebar 640)
TH_PUTIH = 24                        # kontras top-hat minimum untuk marka putih
S_PUTIH_MAX = 55                     # saturasi maksimum marka putih (pasir/tanah lolos di 85)
YEL_H = (14, 36)                     # rentang hue marka kuning (skala OpenCV 0-180)
YEL_S_MIN = 90
YEL_V_MIN = 110
TH_KUNING = 10
KUNING_AKTIF = False                 # diatur oleh --kuning (pagar kuning memicu false positive)

# --- Pelacakan
HW_BASE = 0.030                      # setengah lebar jendela pencarian (rasio lebar frame)
MIN_TITIK = 10                       # jumlah titik minimum untuk fit
MIN_SPAN = 0.12                      # rentang vertikal minimum fit (rasio tinggi)
GATE = 0.05                          # simpangan maksimum di Y_REF terhadap prediksi (rasio lebar)
JALUR_MIN = 0.14                     # jarak minimum antar garis yang valid (rasio lebar)
JALUR_MAX = 0.50                     # jarak maksimum antar garis yang valid (rasio lebar)
LEBAR_TIPIKAL = 0.28                 # perkiraan lebar satu jalur (rasio lebar), dipakai sebagai prior
ALPHA = 0.30                         # gain posisi (alpha-beta)
BETA = 0.05                          # gain kecepatan (alpha-beta)
LAM_C = 0.15                         # regularisasi kelengkungan (agar lurus di jalan lurus)
MAKS_COAST = 40                      # frame tanpa ukuran sebelum garis direset
REDAM_COAST = 0.85                   # peredaman kecepatan saat coasting
WARMUP_DETIK = 3.0                   # pemanasan sebelum --mulai agar garis sudah terkunci

# --- Belok (kelengkungan dinormalisasi lebar frame)
BELOK_MASUK = 0.016                  # ambang masuk status belok (noise jalan lurus ~ +-0.01)
BELOK_KELUAR = 0.008                 # ambang keluar (histeresis)
BELOK_JENDELA = 21                   # panjang jendela median temporal (~0.35 s pada 60 fps)
BOBOT_BELOK = {"tepi_kiri": 0.8, "tengah": 1.0, "tepi_kanan": 0.25}

# --- Warna (BGR)
WARNA_JALUR_KIRI = (0, 200, 0)
WARNA_JALUR_KANAN = (0, 0, 255)
WARNA_PERAN = {
    "tepi_kiri": (0, 255, 255),      # kuning  : tepi kiri jalur kiri
    "tengah": (255, 0, 255),         # magenta : pemisah jalur kiri | kanan
    "tepi_kanan": (255, 255, 0),     # cyan    : tepi luar jalur kanan
}
WARNA_ROI = (255, 255, 0)
WARNA_MASK = (0, 0, 255)
ALPHA_ISI = 0.45

U_ATAS = ROI_ATAS - Y_REF
U_ATAS_SQ = U_ATAS * U_ATAS
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
JUDUL = "Deteksi Jalur (Track-before-detect + Parabola)"
KALIB_JUDUL = "Kalibrasi garis (klik)"
KALIB_SKALA = 2
KALIB_NAMA = [
    ("tepi_kiri", "TEPI KIRI (kuning)", WARNA_PERAN["tepi_kiri"]),
    ("tengah", "PEMISAH KIRI|KANAN (magenta)", WARNA_PERAN["tengah"]),
    ("tepi_kanan", "TEPI KANAN (cyan)", WARNA_PERAN["tepi_kanan"]),
]


# ============================================================
#   1. DETEKSI MARKA (TOP-HAT LUMINANSI + SATURASI)
# ============================================================
def mask_marka(roi_bgr, w):
    """Mask marka putih (dan kuning bila diaktifkan) dari kontras lokal.
    Mengembalikan (mask uint8 0/255, respons top-hat)."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    L = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]

    kw = int(round(KW_TOPHAT * w / LEBAR_PROSES)) | 1
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    top = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, se)

    m_bool = (top >= TH_PUTIH) & (S <= S_PUTIH_MAX)
    if KUNING_AKTIF:
        kuning = ((H >= YEL_H[0]) & (H <= YEL_H[1]) & (S >= YEL_S_MIN)
                  & (V >= YEL_V_MIN) & (top >= TH_KUNING))
        m_bool = m_bool | kuning

    m = np.where(m_bool, 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m, top


# ============================================================
#   2. MODEL PARABOLA & PENCARIAN DI SEKITAR PREDIKSI
# ============================================================
def u_dari_y(y, h):
    return (np.asarray(y, dtype=np.float64) - Y_REF * h) / h


def x_dari_koef(th, y, h):
    u = u_dari_y(y, h)
    return th[0] + th[1] * u + th[2] * u * u


def cari_titik(mask, top, th, y0, y1, h, w, skala=1.0):
    """Untuk setiap baris ROI, ambil run marka terdekat dari prediksi lalu pusatnya (berbobot top-hat)."""
    rows = np.arange(y0 + 2, y1, 2)
    xc_all = x_dari_koef(th, rows, h)
    maks_run = max(6, int(0.035 * w))
    tinggi = float(y1 - y0)
    ys, xs, ws = [], [], []
    for y, xc in zip(rows, xc_all):
        r = int(y - y0)
        if r < 0 or r >= mask.shape[0]:
            continue
        frac = (y - y0) / tinggi
        hw = HW_BASE * w * skala * (0.6 + 0.4 * frac)
        a = int(max(0, np.floor(xc - hw)))
        b = int(min(w, np.ceil(xc + hw) + 1))
        if b <= a:
            continue
        seg = mask[r, a:b] > 0
        if not seg.any():
            continue
        idx = np.flatnonzero(seg)
        j = int(idx[np.argmin(np.abs(idx + a - xc))])
        lo = hi = j
        while lo > 0 and seg[lo - 1]:
            lo -= 1
        while hi < seg.size - 1 and seg[hi + 1]:
            hi += 1
        if hi - lo + 1 > maks_run:
            continue
        xr = np.arange(lo, hi + 1) + a
        wt = top[r, xr].astype(np.float64) + 1.0
        ys.append(float(y))
        xs.append(float(np.sum(xr * wt) / np.sum(wt)))
        ws.append(float(np.mean(wt)))
    if len(ys) < MIN_TITIK:
        return None
    return np.array(ys), np.array(xs), np.array(ws)


def fit_parabola(ys, xs, wt, h):
    """Fit parabola berbobot dengan Huber-IRLS dan regularisasi ridge pada c.
    Mengembalikan (th = [a, b, c], jumlah inlier)."""
    u = u_dari_y(ys, h)
    phi = np.stack([np.ones_like(u), u, u * u], axis=1)
    base = wt / max(1e-9, float(np.median(wt)))
    lam = LAM_C * float(np.sum(base * u ** 4)) + 1e-9
    W = base.copy()
    th = None
    s = 2.0
    for _ in range(4):
        A = phi.T @ (phi * W[:, None])
        A[2, 2] += lam
        A[0, 0] += 1e-6
        A[1, 1] += 1e-6
        bvec = phi.T @ (W * xs)
        th = np.linalg.solve(A, bvec)
        r = xs - phi @ th
        s = max(2.0, 1.4826 * float(np.median(np.abs(r))))
        k = 1.5 * s
        ar = np.abs(r)
        W = base * np.where(ar <= k, 1.0, k / np.maximum(ar, 1e-9))
    inl = int(np.sum(np.abs(xs - phi @ th) <= 2.5 * s))
    return th, inl


# ============================================================
#   3. TRACKER GARIS (ALPHA-BETA PADA KOEFISIEN)
# ============================================================
class Garis:
    def __init__(self, nama):
        self.nama = nama
        self.reset()

    def reset(self):
        self.th = None
        self.v = np.zeros(3)
        self.hilang = 0
        self.status = "hilang"

    def langkah(self, mask, top, h, w, y0, y1, skala=1.0):
        th_p = self.th + self.v
        pts = cari_titik(mask, top, th_p, y0, y1, h, w, skala)
        if pts is not None:
            ys, xs, wt = pts
            if (ys.max() - ys.min()) >= MIN_SPAN * h:
                th_m, inl = fit_parabola(ys, xs, wt, h)
                if inl >= MIN_TITIK:
                    dev = abs(float(x_dari_koef(th_m, Y_REF * h, h))
                              - float(x_dari_koef(th_p, Y_REF * h, h)))
                    if dev <= GATE * w:
                        e = th_m - th_p
                        self.th = th_p + ALPHA * e
                        self.v = self.v + BETA * e
                        self.hilang = 0
                        self.status = "deteksi"
                        return
        # tidak ada ukuran yang layak: pakai prediksi, kecepatan diredam
        self.hilang += 1
        self.th = th_p
        self.v = self.v * REDAM_COAST
        self.status = "perkiraan"
        if self.hilang > MAKS_COAST:
            self.reset()


# ============================================================
#   4. INISIALISASI
# ============================================================
def th_dari_titik_bawah(x_bawah, h, w):
    """Garis awal lurus: melalui titik bawah (y = 0.81h) dan titik hilang (0.5w, Y_VP*h)."""
    u_b = 0.81 - Y_REF
    u_vp = Y_VP - Y_REF
    b = (0.5 * w - x_bawah) / (u_vp - u_b)
    a = x_bawah - b * u_b
    return np.array([a, b, 0.0])


def cari_puncak(hist, w):
    mx = float(hist.max())
    res = []
    for x in range(3, len(hist) - 3):
        v = float(hist[x])
        if v < max(2.0, 0.12 * mx):
            continue
        if v < hist[x - 3:x + 4].max():
            continue
        if res and x - res[-1][0] < 0.08 * w:
            if v > res[-1][1]:
                res[-1] = (x, v)
            continue
        res.append((x, v))
    return res


def pilih_dengan_prior(kand, x_harap, w, sigma=0.07):
    """Pilih puncak dengan tinggi histogram besar dan posisi dekat x_harap (prior lebar jalur)."""
    def skor(t):
        return t[1] * np.exp(-0.5 * ((t[0] - x_harap) / (sigma * w)) ** 2)
    return max(kand, key=skor)


def init_garis(p, mask, y0, y1, h, w):
    ya = int(0.78 * h) - y0
    yb = int(Y_BAWAH * h) - y0
    band = mask[ya:yb] > 0
    hist = band.sum(axis=0).astype(np.float64)
    if hist.max() < 3:
        return
    hist = np.convolve(hist, np.ones(5) / 5.0, mode="same")
    pk = cari_puncak(hist, w)
    if not pk:
        return

    kiri = p.garis["tepi_kiri"]
    tengah = p.garis["tengah"]
    kanan = p.garis["tepi_kanan"]
    yb_ref = 0.81 * h

    def sisi_dari(xa, lo, hi):
        kand = [t for t in pk if lo * w <= t[0] - xa <= hi * w]
        return pilih_dengan_prior(kand, xa + LEBAR_TIPIKAL * w, w) if kand else None

    if kiri.th is None and tengah.th is None:
        terbaik, skor = None, -1e9
        for xa, va in pk:
            if xa >= 0.55 * w:
                continue
            c = sisi_dari(xa, JALUR_MIN, JALUR_MAX)
            if c is not None:
                sk = va + c[1] - 50.0 * abs(c[0] - xa - LEBAR_TIPIKAL * w) / w
                if sk > skor:
                    terbaik, skor = (xa, c[0]), sk
        if terbaik is not None:
            kiri.th = th_dari_titik_bawah(terbaik[0], h, w)
            tengah.th = th_dari_titik_bawah(terbaik[1], h, w)
        else:
            tunggal = max(pk, key=lambda t: t[1])[0]
            if tunggal < 0.45 * w:
                kiri.th = th_dari_titik_bawah(tunggal, h, w)
            else:
                tengah.th = th_dari_titik_bawah(tunggal, h, w)
        kiri.v[:] = 0
        tengah.v[:] = 0

    elif tengah.th is None and kiri.th is not None:
        xk = float(x_dari_koef(kiri.th, yb_ref, h))
        c = sisi_dari(xk, JALUR_MIN, JALUR_MAX)
        if c is not None:
            tengah.th = th_dari_titik_bawah(c[0], h, w)
        else:
            # marka tengah tertutup: perkiraan dari tepi kiri + lebar jalur tipikal
            tengah.th = kiri.th + np.array([LEBAR_TIPIKAL * w, 0.0, 0.0])
            tengah.status = "perkiraan"
        tengah.v[:] = 0

    elif kiri.th is None and tengah.th is not None:
        xt = float(x_dari_koef(tengah.th, yb_ref, h))
        kand = [t for t in pk if xt - JALUR_MAX * w <= t[0] <= xt - JALUR_MIN * w]
        if kand:
            c = pilih_dengan_prior(kand, xt - LEBAR_TIPIKAL * w, w)
            kiri.th = th_dari_titik_bawah(c[0], h, w)
            kiri.v[:] = 0

    if kanan.th is None and tengah.th is not None:
        xt = float(x_dari_koef(tengah.th, yb_ref, h))
        c = sisi_dari(xt, JALUR_MIN, JALUR_MAX)
        if c is not None:
            kanan.th = th_dari_titik_bawah(c[0], h, w)
            kanan.v[:] = 0


# ============================================================
#   5. KONSISTENSI ANTAR GARIS (URUTAN & PERAN)
# ============================================================
def cek_urutan(p, h, w):
    """Garis tidak boleh bersilang: tepi_kiri < tengah < tepi_kanan pada Y_REF."""
    yr = Y_REF * h
    kiri = p.garis["tepi_kiri"]
    tengah = p.garis["tengah"]
    kanan = p.garis["tepi_kanan"]
    if kiri.th is not None and tengah.th is not None:
        sela = float(x_dari_koef(tengah.th, yr, h) - x_dari_koef(kiri.th, yr, h))
        if not (0.7 * JALUR_MIN * w <= sela <= 1.2 * JALUR_MAX * w):
            (kiri if kiri.hilang > tengah.hilang else tengah).reset()
    if tengah.th is not None and kanan.th is not None:
        sela = float(x_dari_koef(kanan.th, yr, h) - x_dari_koef(tengah.th, yr, h))
        if not (0.7 * JALUR_MIN * w <= sela <= 1.2 * JALUR_MAX * w):
            kanan.reset()


def atur_ulang_peran(p, h, w):
    """Peran ditentukan urutan posisi di bawah ROI terhadap pusat mobil:
    tepi_kiri = garis terdekat di kiri pusat, tengah = terdekat di kanan pusat,
    tepi_kanan = berikutnya. Hanya dijalankan bila peran saat ini melanggar urutan,
    agar tidak berkedip. Tepi kiri yang tidak bermarka tidak dipaksakan."""
    yb = 0.81 * h
    xc = POSISI_MOBIL * w
    ada = [(p.garis[n], float(x_dari_koef(p.garis[n].th, yb, h)))
           for n in NAMA_GARIS if p.garis[n].th is not None]
    if len(ada) < 2:
        return
    kiri = p.garis["tepi_kiri"]
    tengah = p.garis["tengah"]
    xk = float(x_dari_koef(kiri.th, yb, h)) if kiri.th is not None else None
    xt = float(x_dari_koef(tengah.th, yb, h)) if tengah.th is not None else None
    salah = (xk is not None and xk >= xc) or (xt is not None and xt < xc)
    if not salah:
        return

    simpan = {id(g): (g.th.copy(), g.v.copy(), g.hilang, g.status) for g, _ in ada}
    urut = sorted(ada, key=lambda t: t[1])
    kiri_list = [g for g, x in urut if x < xc]
    kanan_list = [g for g, x in urut if x >= xc]
    tujuan = {
        "tepi_kiri": kiri_list[-1] if kiri_list else None,
        "tengah": kanan_list[0] if kanan_list else None,
        "tepi_kanan": kanan_list[1] if len(kanan_list) > 1 else None,
    }
    for nama in NAMA_GARIS:
        g_dst = p.garis[nama]
        src_g = tujuan[nama]
        if src_g is None:
            g_dst.reset()
        else:
            th, v, hil, st = simpan[id(src_g)]
            g_dst.th, g_dst.v, g_dst.hilang, g_dst.status = th, v, hil, st


# ============================================================
#   6. DETEKSI ARAH BELOK DARI KELENGKUNGAN
# ============================================================
def hitung_bend(p, w):
    """Simpangan tepi jauh ROI dari garis singgung di Y_REF, dinormalisasi lebar frame.
    Positif = membelok ke kanan, negatif = membelok ke kiri."""
    nilai, bobot = [], []
    for nama, b in BOBOT_BELOK.items():
        g = p.garis[nama]
        if g.th is None:
            continue
        if g.status != "deteksi":
            b *= 0.5
        nilai.append(float(g.th[2]) * U_ATAS_SQ / w)
        bobot.append(b)
    if not nilai:
        return None
    return float(np.average(nilai, weights=bobot))


def update_belok(p, bend):
    if bend is None:
        return
    p.bend_hist.append(bend)
    p.bend_s = float(np.median(p.bend_hist))
    b = p.bend_s
    if p.arah_belok == "LURUS":
        if b >= BELOK_MASUK:
            p.arah_belok = "BELOK KANAN"
        elif b <= -BELOK_MASUK:
            p.arah_belok = "BELOK KIRI"
    elif p.arah_belok == "BELOK KANAN":
        if b <= -BELOK_MASUK:
            p.arah_belok = "BELOK KIRI"
        elif abs(b) < BELOK_KELUAR:
            p.arah_belok = "LURUS"
    else:
        if b >= BELOK_MASUK:
            p.arah_belok = "BELOK KANAN"
        elif abs(b) < BELOK_KELUAR:
            p.arah_belok = "LURUS"


# ============================================================
#   7. PELACAK & ANALISIS PER FRAME
# ============================================================
class Pelacak:
    def __init__(self):
        self.garis = {nama: Garis(nama) for nama in NAMA_GARIS}
        self.bend_hist = deque(maxlen=BELOK_JENDELA)
        self.bend_s = 0.0
        self.arah_belok = "LURUS"
        self.frame = 0
        self.hanya_kiri = True          # True: hanya tepi kiri & pemisah tengah yang tampil
        self.tampil_koordinat = True
        self.tampil_roi = False


def analisis(frame, p):
    h, w = frame.shape[:2]
    p.frame += 1
    y0 = int(round(ROI_ATAS * h))
    y1 = int(round(Y_BAWAH * h))
    roi = frame[y0:y1]
    mask, top = mask_marka(roi, w)

    if any(p.garis[n].th is None for n in NAMA_GARIS):
        init_garis(p, mask, y0, y1, h, w)

    for nama in NAMA_GARIS:
        g = p.garis[nama]
        if g.th is not None:
            g.langkah(mask, top, h, w, y0, y1)

    cek_urutan(p, h, w)
    atur_ulang_peran(p, h, w)
    cek_urutan(p, h, w)
    update_belok(p, hitung_bend(p, w))

    yd = np.arange(y0, y1, 2, dtype=np.float64)
    ys_s = np.linspace(ROI_ATAS, Y_BAWAH, N_TITIK) * h
    garis = {}
    for nama in NAMA_GARIS:
        g = p.garis[nama]
        if g.th is None:
            garis[nama] = None
        else:
            garis[nama] = {
                "status": g.status,
                "dense": x_dari_koef(g.th, yd, h),
                "sampel": x_dari_koef(g.th, ys_s, h),
            }

    stat_inti = [garis[n]["status"] for n in ("tepi_kiri", "tengah") if garis[n] is not None]
    if len(stat_inti) == 2 and all(s == "deteksi" for s in stat_inti):
        status = "normal"
    elif not stat_inti:
        status = "hilang"
    else:
        status = "perkiraan"

    return {
        "frame": p.frame,
        "arah_belok": p.arah_belok,
        "bend": p.bend_s,
        "status": status,
        "y0": y0,
        "y1": y1,
        "y_dense": yd,
        "y_sampel": ys_s,
        "garis": garis,
        "mask": mask,
    }


# ============================================================
#   8. VISUALISASI
# ============================================================
def tulis_teks(img, teks, org, fs, warna, tebal=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, teks, org, font, fs, (0, 0, 0), tebal + 2, cv2.LINE_AA)
    cv2.putText(img, teks, org, font, fs, warna, tebal, cv2.LINE_AA)


def tulis_label(img, teks, x, y, s):
    h, w = img.shape[:2]
    fs = 0.5 * s
    (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    x = int(np.clip(x - tw / 2, 4, w - tw - 4))
    y = int(np.clip(y + th / 2, th + 4, h - 4))
    tulis_teks(img, teks, (x, y), fs, (255, 255, 255))


def lapis_poligon(img, poly, warna, alpha=ALPHA_ISI):
    """Isi poligon dengan warna semi-transparan (hanya di dalam poligon)."""
    m8 = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m8, [poly], 255)
    if not m8.any():
        return
    warna_img = np.empty_like(img)
    warna_img[:] = warna
    campur = cv2.addWeighted(img, 1 - alpha, warna_img, alpha, 0)
    cv2.copyTo(campur, m8, img)


def gambar_indikator_belok(img, arah_belok, s, y_top_px):
    """Indikator arah belok di pojok kiri atas, dengan kotak latar."""
    x1 = int(8 * s)
    y1 = y_top_px
    bw = int(195 * s)
    bh = int(30 * s)
    if arah_belok == "BELOK KIRI":
        bg = (0, 140, 255)
        teks = "<< BELOK KIRI"
    elif arah_belok == "BELOK KANAN":
        bg = (0, 180, 255)
        teks = "BELOK KANAN >>"
    else:
        bg = (45, 110, 45)
        teks = "^ JALAN LURUS"
    cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), bg, -1)
    cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), (255, 255, 255), 1)
    tulis_teks(img, teks, (x1 + int(10 * s), y1 + int(21 * s)), 0.52 * s, (255, 255, 255), 2)
    return y1 + bh + int(8 * s)


def gambar_titik(img, daftar, lv, s):
    """Titik sampel x,y pada tiap baris, dengan label koordinat."""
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


def gambar_legenda(img, s, y_mulai, hanya=False):
    if hanya:
        items = [("Jalur kiri (hijau)", WARNA_JALUR_KIRI),
                 ("Tepi kiri jalur kiri (kuning)", WARNA_PERAN["tepi_kiri"]),
                 ("Pemisah kiri | kanan (magenta)", WARNA_PERAN["tengah"])]
    else:
        items = [("Jalur kiri (hijau)", WARNA_JALUR_KIRI),
                 ("Tepi kiri jalur kiri (kuning)", WARNA_PERAN["tepi_kiri"]),
                 ("Pemisah kiri | kanan (magenta)", WARNA_PERAN["tengah"]),
                 ("Jalur kanan (merah)", WARNA_JALUR_KANAN),
                 ("Tepi luar kanan (cyan)", WARNA_PERAN["tepi_kanan"])]
    kotak = max(7, int(round(10 * s)))
    x = int(8 * s)
    for k, (teks, warna) in enumerate(items):
        y = int(y_mulai + (18 * k) * s)
        cv2.rectangle(img, (x, y), (x + kotak, y + kotak), warna, -1)
        cv2.rectangle(img, (x, y), (x + kotak, y + kotak), (255, 255, 255), 1)
        tulis_teks(img, teks, (x + kotak + int(6 * s), y + kotak), 0.42 * s, (255, 255, 255), 1)


def gambar(frame, hasil, p, debug=False):
    h, w = frame.shape[:2]
    s = w / 640.0
    out = frame.copy()
    yd = hasil["y_dense"]
    ys_s = hasil["y_sampel"]
    y0, y1 = hasil["y0"], hasil["y1"]
    G = hasil["garis"]
    hanya = p.hanya_kiri
    kiri = G["tepi_kiri"]
    tengah = G["tengah"]
    kanan = G["tepi_kanan"]

    def poligon(a, b):
        ax = np.clip(np.round(a), -w, 2 * w)
        bx = np.clip(np.round(b), -w, 2 * w)
        return np.vstack([np.stack([ax, yd], axis=1),
                          np.stack([bx, yd], axis=1)[::-1]]).astype(np.int32)

    if kiri is not None and tengah is not None:
        lapis_poligon(out, poligon(kiri["dense"], tengah["dense"]), WARNA_JALUR_KIRI)
    if not hanya and tengah is not None and kanan is not None:
        lapis_poligon(out, poligon(tengah["dense"], kanan["dense"]), WARNA_JALUR_KANAN, alpha=0.30)

    if debug:
        region = out[y0:y1]
        sel = hasil["mask"] > 0
        merah = np.zeros_like(region)
        merah[:] = WARNA_MASK
        campur = cv2.addWeighted(region, 0.4, merah, 0.6, 0)
        region[sel] = campur[sel]

    if p.tampil_roi:
        cv2.rectangle(out, (0, y0), (w - 1, h - 1), WARNA_ROI, 1, cv2.LINE_AA)
        persen = 100.0 * (h - y0) / h
        tulis_teks(out, f"ROI {persen:.0f}% bawah: y={y0}..{h}",
                   (int(6 * s), h - int(6 * s)), 0.36 * s, WARNA_ROI, 1)

    tebal = max(2, int(round(w / 200)))
    for nama in NAMA_GARIS:
        g = G[nama]
        if g is None or (nama == "tepi_kanan" and hanya):
            continue
        pts = np.stack([np.clip(np.round(g["dense"]), -w, 2 * w), yd], axis=1).astype(np.int32)
        cv2.polylines(out, [pts], False, WARNA_PERAN[nama],
                      tebal + 1 if nama != "tepi_kanan" else tebal, cv2.LINE_AA)

    k2 = max(0, N_TITIK - 3)
    kk = N_TITIK - 1
    if kiri is not None and tengah is not None:
        tulis_label(out, "JALUR KIRI", (kiri["sampel"][k2] + tengah["sampel"][k2]) / 2, ys_s[k2], s)
    if not hanya and tengah is not None and kanan is not None:
        tulis_label(out, "JALUR KANAN", (tengah["sampel"][kk] + kanan["sampel"][kk]) / 2, ys_s[kk], s)

    if p.tampil_koordinat:
        daftar = []
        for nama in NAMA_GARIS:
            g = G[nama]
            if g is None or (nama == "tepi_kanan" and hanya):
                continue
            sisi = -1 if nama == "tepi_kiri" else 1
            daftar.append((g["sampel"], WARNA_PERAN[nama], sisi))
        gambar_titik(out, daftar, ys_s, s)

    teks = f"Status: {hasil['status']}  |  belok: {hasil['bend']:+.3f}"
    if hanya:
        teks += "  |  hanya jalur kiri"
    tulis_teks(out, teks, (int(8 * s), int(22 * s)), 0.48 * s, (255, 255, 255))

    y_setelah = gambar_indikator_belok(out, hasil["arah_belok"], s, int(30 * s))
    gambar_legenda(out, s, y_setelah, hanya)
    return out


def ke_json(hasil, waktu):
    garis_json = {}
    for nama, info in hasil["garis"].items():
        if info is None:
            garis_json[nama] = None
            continue
        garis_json[nama] = {
            "status": info["status"],
            "titik": [{"x": int(round(x)), "y": int(round(y))}
                      for x, y in zip(info["sampel"], hasil["y_sampel"])],
        }
    return {"frame": hasil["frame"], "waktu": round(waktu, 3), "jumlah_jalur": 2,
            "arah_belok": hasil["arah_belok"], "status": hasil["status"], "garis": garis_json}


def ubah_lebar(frame, lebar):
    h0, w0 = frame.shape[:2]
    if w0 == lebar:
        return frame
    return cv2.resize(frame, (lebar, int(round(h0 * lebar / w0))), interpolation=cv2.INTER_AREA)


# ============================================================
#   9. KALIBRASI MANUAL (KLIK TITIK PADA GARIS)
# ============================================================
def kalibrasi(frame, p):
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
        if cv2.getWindowProperty(KALIB_JUDUL, cv2.WND_PROP_VISIBLE) < 1 or key == ord("q"):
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


def terapkan_kalibrasi(hasil_klik, p, h):
    """Titik klik dipasang sebagai parabola awal tiap garis (kecepatan nol)."""
    terpasang = []
    for kode, pts_k in hasil_klik.items():
        if not pts_k or len(pts_k) < 2:
            continue
        xs = np.array([q[0] for q in pts_k], dtype=np.float64)
        ys = np.array([q[1] for q in pts_k], dtype=np.float64)
        th, _ = fit_parabola(ys, xs, np.ones(len(xs)), h)
        g = p.garis[kode]
        g.reset()
        g.th = th
        g.v[:] = 0
        g.status = "deteksi"
        terpasang.append(kode)
    return terpasang


def kalibrasi_dari_frame(frame, p):
    h, w = frame.shape[:2]
    hasil = kalibrasi(frame, p)
    if hasil is None:
        print("Kalibrasi dibatalkan: memakai deteksi otomatis.")
        return
    terpasang = terapkan_kalibrasi(hasil, p, h)
    if terpasang:
        print("Kalibrasi diterapkan untuk:", ", ".join(terpasang))


# ============================================================
#   10. I/O: FOTO, VIDEO, KAMERA, TOMBOL
# ============================================================
def proses_foto(path, args, p):
    frame = cv2.imread(path)
    if frame is None:
        print("Tidak bisa membuka foto:", path)
        return
    frame = ubah_lebar(frame, args.lebar)
    if args.kalibrasi and not args.tanpa_tampil:
        kalibrasi_dari_frame(frame, p)
    for _ in range(15):
        hasil = analisis(frame, p)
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
    return None


def tombol_layar(w, h):
    s = w / 640.0
    bw, bh = int(140 * s), int(24 * s)
    pad = int(6 * s)
    x2 = w - pad
    x1 = x2 - bw
    return {"jeda": (x1, pad, x2, pad + bh),
            "kanan": (x1, 2 * pad + bh, x2, 2 * pad + 2 * bh)}


def tombol_terkena(ix, iy, w, h):
    for nama, (x1, y1, x2, y2) in tombol_layar(w, h).items():
        if x1 <= ix <= x2 and y1 <= iy <= y2:
            return nama
    return None


def gambar_tombol(img, p, jeda):
    h, w = img.shape[:2]
    s = w / 640.0
    kotak = tombol_layar(w, h)
    daftar = (
        ("jeda", "LANJUT (p)" if jeda else "PAUSE (p)", (0, 0, 200) if jeda else (40, 40, 40)),
        ("kanan", "TAMPIL KANAN (k)" if p.hanya_kiri else "SEMBUNYI KANAN (k)",
         (0, 120, 0) if p.hanya_kiri else (40, 40, 40)),
    )
    for nama, teks, latar in daftar:
        x1, y1, x2, y2 = kotak[nama]
        cv2.rectangle(img, (x1, y1), (x2, y2), latar, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
        fs = 0.45 * s
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        tulis_teks(img, teks, (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2),
                   fs, (255, 255, 255), 1)


def tampilkan(img, kontrol, p, jeda):
    tayang = img.copy()
    h, w = tayang.shape[:2]
    kontrol.ukuran = (w, h)
    gambar_tombol(tayang, p, jeda)
    cv2.imshow(JUDUL, tayang)


class Kontrol:
    def __init__(self):
        self.ukuran = (640, 480)
        self.klik = None

    def saat_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        ix, iy = self._ke_frame(x, y)
        self.klik = tombol_terkena(ix, iy, *self.ukuran)

    def _ke_frame(self, x, y):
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
    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        print("Tidak bisa membuka sumber:", args.source)
        return
    pembaca = None
    if is_cam:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        pembaca = PembacaTerbaru(cap)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 < fps <= 240.0):
        fps = 30.0

    mulai_pem, n_pemanasan = 0.0, 0
    if args.mulai > 0 and not is_cam:
        mulai_pem = max(0.0, args.mulai - WARMUP_DETIK)
        cap.set(cv2.CAP_PROP_POS_MSEC, mulai_pem * 1000.0)
        n_pemanasan = int(round((args.mulai - mulai_pem) * fps))

    frame_pertama = None
    if args.kalibrasi and not args.tanpa_tampil:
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
    n_status = {"normal": 0, "perkiraan": 0, "hilang": 0}
    n_belok = {"LURUS": 0, "BELOK KIRI": 0, "BELOK KANAN": 0}
    t_mulai = time.perf_counter()
    jeda = False
    frame_tampil = None
    hasil_tampil = None
    gambar_ulang = False

    while True:
        if jeda:
            key = cv2.waitKey(30) & 0xFF
            aksi = tangani_tombol(key, p, args)
            klik = kontrol.ambil_klik()
            if klik == "jeda":
                aksi = "jeda"
            elif klik == "kanan":
                p.hanya_kiri = not p.hanya_kiri
            if key != 255 or klik is not None:
                gambar_ulang = True
            if aksi == "keluar":
                break
            if aksi == "jeda":
                jeda = False
                t_mulai = time.perf_counter() - (idx - n_pemanasan) / fps
                continue
            if gambar_ulang and hasil_tampil is not None:
                out = gambar(frame_tampil, hasil_tampil, p, args.debug)
                if not args.tanpa_tampil:
                    tampilkan(out, kontrol, p, jeda=True)
                gambar_ulang = False
            continue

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
        hasil = analisis(frame, p)
        if idx <= n_pemanasan:
            continue

        out = gambar(frame, hasil, p, args.debug)
        n_status[hasil["status"]] += 1
        n_belok[hasil["arah_belok"]] += 1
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
            if not is_cam:
                tunggu = (idx - n_pemanasan) / fps - (time.perf_counter() - t_mulai)
                if tunggu > 0:
                    time.sleep(tunggu)
            key = cv2.waitKey(1) & 0xFF
            aksi = tangani_tombol(key, p, args)
            klik = kontrol.ambil_klik()
        if klik == "jeda":
            aksi = "jeda"
        elif klik == "kanan":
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

    print(f"Frame diproses: {tersimpan} | status normal/perkiraan/hilang: "
          f"{n_status['normal']}/{n_status['perkiraan']}/{n_status['hilang']}")
    print(f"Arah belok: lurus {n_belok['LURUS']} | kiri {n_belok['BELOK KIRI']} | "
          f"kanan {n_belok['BELOK KANAN']}")
    if args.save and tersimpan:
        print("Video hasil tersimpan:", args.save)
    if args.koordinat:
        print("Koordinat tersimpan:", args.koordinat)


def main():
    ap = argparse.ArgumentParser(
        description="Deteksi jalur kiri (track-before-detect, parabola, alpha-beta).")
    ap.add_argument("--source", default="video_jalan.mp4")
    ap.add_argument("--lebar", type=int, default=LEBAR_PROSES)
    ap.add_argument("--mulai", type=float, default=0.0)
    ap.add_argument("--durasi", type=float, default=0.0)
    ap.add_argument("--save", default="")
    ap.add_argument("--koordinat", default="")
    ap.add_argument("--tanpa-tampil", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--tanpa-koordinat", action="store_true")
    ap.add_argument("--tampil-roi", action="store_true")
    ap.add_argument("--tampil-semua", action="store_true")
    ap.add_argument("--kalibrasi", action="store_true")
    ap.add_argument("--kuning", action="store_true", help="aktifkan deteksi marka kuning")
    args = ap.parse_args()

    global KUNING_AKTIF
    KUNING_AKTIF = args.kuning

    p = Pelacak()
    p.tampil_koordinat = not args.tanpa_koordinat
    p.tampil_roi = args.tampil_roi
    p.hanya_kiri = not args.tampil_semua
    if args.source.lower().endswith(IMAGE_EXT):
        proses_foto(args.source, args, p)
    else:
        proses_video(args, p)


if __name__ == "__main__":
    main()