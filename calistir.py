"""
CNC tornada iş mili (Spindle), taret (Turret) ve el tespitiyle
operatör müdahalesi (temas) olaylarının zaman damgalı kaydı.

Ne yapar?
  1. Videonun her 2. karesini 960 piksel genişliğe küçültür.
  2. YOLO26s modeli (transfer öğrenmeyle ince ayar yapılmış) iş milini ve tareti kutular.
  3. MediaPipe el modeli elin 21 noktasını bulur; parmak uçları kullanılır.
  4. Kural tabanlı olay mantığı: parmak ucu kutunun %10 genişletilmiş bölgesine
     girerse "temas" başlar. Temas en az 4 sn sürerse OLAY (operatör müdahalesi) olarak
     kaydedilir. 1,5 sn'den uzun kopukluk temas süresini bitirir. Nesne bir an görülemezse
     (ör. el üstünü örttüğünde) son kutusu 3 sn boyunca korunur.

Kullanım (ayrıntılar readme.txt içinde):
  python calistir.py                         -> video/test_videosu.mp4 işlenir
  python calistir.py --kaynak baska.mp4
  python calistir.py --max-sn 20             -> yalnızca ilk 20 saniye (hızlı deneme)
  python calistir.py --goster                -> işlerken pencerede gösterir (q ile çıkış)
  python calistir.py --kaynak 0              -> canlı kamera (0, 1, ...)

Çıktılar (cikti/ klasörü):
  <video>_islenmis.mp4         kutular, el iskeleti, temas süreleri ve olaylar çizili video
  <video>_olaylar.csv          zaman damgalı olay kayıtları (Excel ile açılabilir)
  <video>_zaman_cizelgesi.png  tespit / temas / olay zaman çizelgesi
"""

import argparse
import contextlib
import csv
import math
import os
import sys
import time
from pathlib import Path

# MediaPipe'ın uzun bilgi mesajlarını azalt (içe aktarmadan önce ayarlanmalı)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# Türkçe karakterler her konsolda/dosyada sorunsuz yazılsın
for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KLASOR = Path(__file__).resolve().parent
YOLO_MODEL = Path("model") / "spindle_turret_yolo26s.pt"
EL_MODEL = Path("model") / "hand_landmarker.task"
VARSAYILAN_VIDEO = Path("video") / "test_videosu.mp4"
CIKTI_KLASORU = Path("cikti")

# --- Olay mantığı parametreleri ---
PAD = 0.10        # kutu her yönde %10 genişletilir (temas bölgesi)
MIN_SN = 4.0      # en az bu kadar süren temas = OLAY
BOSLUK_SN = 1.5   # bundan uzun kopukluk temas süresini bitirir
TUT_SN = 3.0      # nesne görülemezse son kutu bu kadar korunur

# --- Model parametreleri ---
GORUNTU_BOYU = 960   # eğitimdeki imgsz ile aynı
YOLO_CONF = 0.40     # kutu güven eşiği
GENISLIK = 960       # işlenen karenin genişliği (piksel)

UCLAR = (4, 8, 12, 16, 20)   # MediaPipe parmak ucu noktaları
ADLAR = {0: "Spindle", 1: "Turret"}
RENK = {0: (255, 90, 40), 1: (60, 60, 255)}   # BGR: Spindle mavi, Turret kırmızı
BAGLANTI = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
            (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
            (18, 19), (19, 20), (0, 17)]


def genislet(b):
    """Normalize kutuyu (x1, y1, x2, y2) her yönde PAD kadar büyütür."""
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return (max(0.0, x1 - PAD * w), max(0.0, y1 - PAD * h),
            min(1.0, x2 + PAD * w), min(1.0, y2 + PAD * h))


def dk(sn):
    """Saniyeyi 'dakika:saniye.ondalık' biçimine çevirir."""
    return f"{int(sn // 60)}:{sn % 60:04.1f}"


def sure_yazi(sn):
    sn = int(round(sn))
    return f"{sn // 60} dk {sn % 60:02d} sn" if sn >= 60 else f"{sn} sn"


class OlayTakipci:
    """Kutuları ve parmak uçlarını alır, temas süresini sayar, olay üretir."""

    def __init__(self):
        self.son_kutu = {}
        self.durum = {c: {"basla": None, "son": None} for c in ADLAR}
        self.olaylar = []   # (nesne, baslangic_sn, bitis_sn, sure_sn)
        self.kayit = []     # zaman çizelgesi için: (t, {sinif: (kutu_var, temas)})

    def _kapat(self, c):
        d = self.durum[c]
        if d["basla"] is None:
            return
        sure = d["son"] - d["basla"]
        if sure >= MIN_SN:
            self.olaylar.append((ADLAR[c], d["basla"], d["son"], sure))
        d["basla"] = d["son"] = None

    def guncelle(self, t, yeni_kutular, uclar):
        for c, b in yeni_kutular.items():
            self.son_kutu[c] = (b, t)
        aktif = {c: b for c, (b, tg) in self.son_kutu.items() if t - tg <= TUT_SN}
        cizim, satir = [], {}
        for c in ADLAR:
            b = aktif.get(c)
            d = self.durum[c]
            if b is None:
                satir[c] = (False, False)
                if d["basla"] is not None and t - d["son"] > BOSLUK_SN:
                    self._kapat(c)
                continue
            z = genislet(b)
            temas = any(z[0] <= x <= z[2] and z[1] <= y <= z[3] for x, y in uclar)
            satir[c] = (True, temas)
            if temas:
                if d["basla"] is None:
                    d["basla"] = t
                d["son"] = t
            elif d["basla"] is not None and t - d["son"] > BOSLUK_SN:
                self._kapat(c)
            sure = (t - d["basla"]) if d["basla"] is not None else None
            cizim.append((c, b, z, sure))
        self.kayit.append((t, satir))
        return cizim

    def bitir(self):
        for c in ADLAR:
            self._kapat(c)


def yolo_kutular(model, kare, cihaz):
    """Her sınıf için en güvenilir kutuyu (normalize x1, y1, x2, y2) döndürür."""
    ek = {"device": cihaz} if cihaz else {}
    r = model.predict(kare, imgsz=GORUNTU_BOYU, conf=YOLO_CONF, verbose=False, **ek)[0]
    en_iyi = {}
    for b in r.boxes:
        c = int(b.cls[0])
        g = float(b.conf[0])
        if c not in en_iyi or g > en_iyi[c][0]:
            en_iyi[c] = (g, tuple(b.xyxyn[0].tolist()))
    return {c: v[1] for c, v in en_iyi.items()}


def yazi(kare, metin, xy, olcek, renk, kalin=2):
    """Okunabilirlik için siyah kenarlı yazı (OpenCV yazısı yalnızca ASCII destekler)."""
    cv2.putText(kare, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), kalin + 3, cv2.LINE_AA)
    cv2.putText(kare, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def ciz(kare, el_noktalari, cizim, t, olay_sayisi):
    H, W = kare.shape[:2]
    for nok in el_noktalari:
        for a, b in BAGLANTI:
            cv2.line(kare, nok[a], nok[b], (0, 255, 0), 2, cv2.LINE_AA)
        for x, y in nok:
            cv2.circle(kare, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)
    for c, b, z, sure in cizim:
        cv2.rectangle(kare, (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H)), RENK[c], 2)
        cv2.rectangle(kare, (int(z[0] * W), int(z[1] * H)), (int(z[2] * W), int(z[3] * H)), (0, 255, 255), 1)
        metin = ADLAR[c]
        renk = (255, 255, 255)
        if sure is not None:
            olay = sure >= MIN_SN
            metin += f"  temas {sure:.1f} sn" + ("  OLAY" if olay else "")
            renk = (0, 0, 255) if olay else (0, 255, 255)
        yazi(kare, metin, (int(z[0] * W) + 2, max(56, int(z[1] * H) - 8)), 0.6, renk)
    # üst bilgi şeridi
    serit = kare[0:34].copy()
    cv2.rectangle(serit, (0, 0), (W, 34), (0, 0, 0), -1)
    cv2.addWeighted(serit, 0.55, kare[0:34], 0.45, 0, kare[0:34])
    yazi(kare, dk(t), (10, 24), 0.7, (255, 255, 255))
    sag = "Olaylar  Spindle: {}   Turret: {}".format(olay_sayisi.get("Spindle", 0), olay_sayisi.get("Turret", 0))
    (tw, _), _ = cv2.getTextSize(sag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    yazi(kare, sag, (W - tw - 10, 23), 0.6, (255, 255, 255))


def zaman_cizelgesi(takipci, sure_sn, yol, baslik):
    """Kutu görünürlüğü, temas ve olayları iki şeritte gösteren PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    def araliklar(zamanlar, durumlar, adim):
        """Ardışık True değerlerini (başlangıç, genişlik) aralıklarına çevirir."""
        out, bas, onceki = [], None, None
        for t, d in zip(zamanlar, durumlar):
            if d and bas is None:
                bas = t
            if not d and bas is not None:
                out.append((bas, onceki - bas + adim))
                bas = None
            onceki = t
        if bas is not None:
            out.append((bas, onceki - bas + adim))
        return out

    zamanlar = [t for t, _ in takipci.kayit]
    adim = (zamanlar[1] - zamanlar[0]) if len(zamanlar) > 1 else 0.07
    fig, ax = plt.subplots(figsize=(12, 3.0), dpi=130)
    seritler = {1: 1.0, 0: 0.0}   # Turret üstte, Spindle altta
    renkler = {0: "#2a5bd7", 1: "#d0342c"}
    for c, y in seritler.items():
        kutu = [s[c][0] for _, s in takipci.kayit]
        temas = [s[c][1] for _, s in takipci.kayit]
        ax.broken_barh(araliklar(zamanlar, kutu, adim), (y - 0.30, 0.60), facecolors="#e6e6e6")
        ax.broken_barh(araliklar(zamanlar, temas, adim), (y - 0.30, 0.60), facecolors=renkler[c], alpha=0.35)
        olay = [(b, s - b) for ad, b, s, _ in takipci.olaylar if ad == ADLAR[c]]
        ax.broken_barh(olay, (y - 0.14, 0.28), facecolors=renkler[c])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Spindle\n(iş mili)", "Turret\n(taret)"])
    ax.set_xlim(0, max(sure_sn, 1))
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Video zamanı (sn)")
    ax.set_title(baslik, fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(facecolor="#e6e6e6", label="Nesne kutusu var"),
                       Patch(facecolor="#888888", alpha=0.45, label="Parmak ucu bölgede (temas)"),
                       Patch(facecolor="#444444", label=f"Olay (temas ≥ {MIN_SN:.0f} sn)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(yol)
    plt.close(fig)


@contextlib.contextmanager
def sessiz_stderr():
    """MediaPipe/LiteRT'nin yerel kodundan gelen INFO/WARNING satırlarını geçici olarak gizler."""
    try:
        sys.stderr.flush()
        eski = os.dup(2)
        bos = os.open(os.devnull, os.O_WRONLY)
        os.dup2(bos, 2)
        os.close(bos)
    except Exception:
        eski = None
    try:
        yield
    finally:
        if eski is not None:
            try:
                sys.stderr.flush()
            except Exception:
                pass
            os.dup2(eski, 2)
            os.close(eski)


def goreli(p):
    """Klasör içindeki yolları göreli (ASCII) tutar; OpenCV'nin Windows'ta Türkçe karakterli
    klasör yollarında yaşadığı sorunları önler."""
    p = Path(p).resolve()
    try:
        return p.relative_to(KLASOR)
    except ValueError:
        return p


def main():
    ap = argparse.ArgumentParser(description="İş mili / taret / el tespitiyle operatör müdahalesi tanıma")
    ap.add_argument("--kaynak", default=None,
                    help="video yolu ya da kamera numarası (0, 1...). Varsayılan: video/test_videosu.mp4")
    ap.add_argument("--goster", action="store_true", help="işlerken pencerede göster (q ile çıkış)")
    ap.add_argument("--max-sn", type=float, default=None, help="yalnızca ilk N saniyeyi işle")
    ap.add_argument("--atla", type=int, default=2, help="video dosyasında her N. kareyi işle (varsayılan 2)")
    ap.add_argument("--yolo-atla", type=int, default=1, help="YOLO'yu her N işlenen karede bir çalıştır")
    ap.add_argument("--cihaz", default="", help="'cpu' ya da GPU numarası ('0'). Boş: otomatik")
    a = ap.parse_args()

    # Kullanıcının verdiği yolu, klasöre geçmeden önce çözümle
    canli = a.kaynak is not None and a.kaynak.isdigit()
    if canli:
        kaynak = int(a.kaynak)
        ad = f"kamera_{a.kaynak}"
    else:
        kaynak_yol = Path(a.kaynak).resolve() if a.kaynak else KLASOR / VARSAYILAN_VIDEO
        if not kaynak_yol.is_file():
            sys.exit(f"HATA: Video bulunamadı: {kaynak_yol}")
        kaynak = str(goreli(kaynak_yol))
        ad = kaynak_yol.stem
    os.chdir(KLASOR)

    for p in (YOLO_MODEL, EL_MODEL):
        if not p.is_file():
            sys.exit(f"HATA: Model dosyası eksik: {KLASOR / p}")

    CIKTI_KLASORU.mkdir(exist_ok=True)
    video_cikti = CIKTI_KLASORU / f"{ad}_islenmis.mp4"
    csv_cikti = CIKTI_KLASORU / f"{ad}_olaylar.csv"
    png_cikti = CIKTI_KLASORU / f"{ad}_zaman_cizelgesi.png"

    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        sys.exit(f"HATA: Kaynak açılamadı: {kaynak}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W, H = GENISLIK, int(round(H0 * GENISLIK / W0))
    toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not canli else 0
    video_sn = toplam_kare / fps if toplam_kare else 0
    hedef_sn = min(video_sn, a.max_sn) if (a.max_sn and video_sn) else (a.max_sn or video_sn)
    atla = 1 if canli else max(1, a.atla)
    beklenen = math.ceil(hedef_sn * fps / atla) if hedef_sn else 0

    cikis_fps = fps if canli else fps / atla
    yaz = cv2.VideoWriter(str(video_cikti), cv2.VideoWriter_fourcc(*"mp4v"), cikis_fps, (W, H))
    if not yaz.isOpened():   # mp4 yazılamazsa AVI'ye geç
        video_cikti = video_cikti.with_suffix(".avi")
        yaz = cv2.VideoWriter(str(video_cikti), cv2.VideoWriter_fourcc(*"MJPG"), cikis_fps, (W, H))

    try:
        import torch
        cihaz_adi = (f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() and a.cihaz != "cpu"
                     else "CPU")
    except Exception:
        cihaz_adi = "CPU"

    print("=" * 64)
    print(" İş mili / taret / el tespitiyle operatör müdahalesi tanıma")
    print("=" * 64)
    print(f" Kaynak   : {kaynak}" + (f"  ({W0}x{H0}, {fps:.0f} fps, süre {dk(video_sn)})" if video_sn else ""))
    print(f" İşleme   : her {atla}. kare, {W}x{H}, YOLO imgsz={GORUNTU_BOYU}, conf={YOLO_CONF}")
    print(f" Cihaz    : {cihaz_adi}")
    print(f" Kural    : parmak ucu kutu bölgesinde >= {MIN_SN:.0f} sn -> OLAY")
    print("-" * 64)

    yolo = YOLO(str(YOLO_MODEL))
    el_secenek = vision.HandLandmarkerOptions(
        # Model dosyası bellekten verilir: Windows'ta Türkçe karakterli klasör yollarında da çalışır
        base_options=mp_python.BaseOptions(model_asset_buffer=EL_MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    takipci = OlayTakipci()
    olay_sayisi = {}
    i = -1
    islenen = 0
    son_ts = -1
    t = son_t = 0.0
    t0 = time.perf_counter()
    son_rapor = t_ilk = t0
    with sessiz_stderr():
        lm = vision.HandLandmarker.create_from_options(el_secenek)
    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                break
            i += 1
            if i % atla:
                continue
            t = (time.perf_counter() - t0) if canli else i / fps
            if a.max_sn and t > a.max_sn:
                break
            kare = cv2.resize(kare, (W, H))
            islenen += 1

            yeni = yolo_kutular(yolo, kare, a.cihaz) if (islenen - 1) % a.yolo_atla == 0 else {}

            ts = max(int(t * 1000), son_ts + 1)   # MediaPipe artan zaman damgası ister
            son_ts = ts
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            gorsel = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if islenen == 1:
                with sessiz_stderr():   # ilk karede basılan teknik uyarıları gizle
                    sonuc = lm.detect_for_video(gorsel, ts)
            else:
                sonuc = lm.detect_for_video(gorsel, ts)
            el_noktalari, uclar = [], []
            for el in (sonuc.hand_landmarks or []):
                el_noktalari.append([(int(p.x * W), int(p.y * H)) for p in el])
                uclar += [(el[k].x, el[k].y) for k in UCLAR]

            cizim = takipci.guncelle(t, yeni, uclar)
            son_t = t
            olay_sayisi = {}   # kapanmış olaylar + 4 sn'yi geçmiş, sürmekte olan temaslar
            for o in takipci.olaylar:
                olay_sayisi[o[0]] = olay_sayisi.get(o[0], 0) + 1
            for c, d in takipci.durum.items():
                if d["basla"] is not None and d["son"] - d["basla"] >= MIN_SN:
                    olay_sayisi[ADLAR[c]] = olay_sayisi.get(ADLAR[c], 0) + 1
            ciz(kare, el_noktalari, cizim, t, olay_sayisi)
            yaz.write(kare)
            if a.goster:
                cv2.imshow("Islenen video (cikmak icin q)", kare)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            simdi = time.perf_counter()
            if islenen == 1:   # ilk kare modelleri ısıttığı için hız hesabına katılmaz
                t_ilk = son_rapor = simdi
            elif simdi - son_rapor >= 2.0:
                son_rapor = simdi
                hiz = (islenen - 1) / max(simdi - t_ilk, 1e-6)
                if beklenen:
                    oran = min(islenen / beklenen, 1.0)
                    kalan = max(beklenen - islenen, 0) / max(hiz, 1e-6)
                    print(f"\r İşleniyor: %{oran * 100:5.1f} | video {dk(t)} / {dk(hedef_sn)} | "
                          f"{hiz:4.1f} kare/sn | kalan ~{sure_yazi(kalan)}      ", end="", flush=True)
                else:
                    print(f"\r İşleniyor: {dk(t)} | {hiz:4.1f} kare/sn      ", end="", flush=True)
    finally:
        with sessiz_stderr():
            lm.close()

    takipci.bitir()
    gecen = time.perf_counter() - t0
    cap.release()
    yaz.release()
    if a.goster:
        cv2.destroyAllWindows()
    print("\r" + " " * 90 + "\r", end="")

    # --- Olay kayıtları (CSV; ';' ayırıcı ve ondalık virgül: Türkçe Excel'de doğrudan açılır) ---
    with open(csv_cikti, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["no", "nesne", "baslangic", "bitis", "sure_sn", "baslangic_sn", "bitis_sn"])
        for k, (nesne, b, s, sure) in enumerate(takipci.olaylar, 1):
            w.writerow([k, nesne, dk(b), dk(s), f"{sure:.1f}".replace(".", ","),
                        f"{b:.2f}".replace(".", ","), f"{s:.2f}".replace(".", ",")])

    if takipci.kayit:
        try:
            zaman_cizelgesi(takipci, son_t, png_cikti,
                            f"{ad}: nesne tespiti, temas ve olaylar (0:00 – {dk(son_t)})")
        except Exception as e:   # çizelge çizilemese de ana sonuçlar kaybolmasın
            png_cikti = None
            print(f" Uyarı: zaman çizelgesi çizilemedi ({e})")
    else:
        png_cikti = None

    print(f"--- OLAYLAR (temas >= {MIN_SN:.1f} sn) ---")
    if not takipci.olaylar:
        print(" (olay yok)")
    for k, (nesne, b, s, sure) in enumerate(takipci.olaylar, 1):
        print(f" {k:2d}. {nesne:8s} {dk(b):>7s} - {dk(s):>7s}  ({sure:.1f} sn)")
    print("-" * 64)
    print(f" {len(takipci.olaylar)} olay | {islenen} kare işlendi | ortalama {islenen / max(gecen, 1e-6):.1f} kare/sn"
          f" | süre {sure_yazi(gecen)}")
    print(" Çıktılar:")
    for p in (video_cikti, csv_cikti, png_cikti):
        if p is not None:
            print(f"   {KLASOR / p}")


if __name__ == "__main__":
    main()
