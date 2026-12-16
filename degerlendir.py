"""
Modelin test seti üzerindeki başarısını ölçer.

Test seti: eğitimde HİÇ kullanılmamış test videosundan (video/test_videosu.mp4) eşit aralıklarla
(~1,9 sn) alınmış 72 kare. Her karede iş mili (Spindle) ve taret (Turret) kutuları elle
düzeltilmiş etiketlerdir (YOLO formatı, test_seti/labels/).

Raporlanan ölçütler (sınıf bazında):
  * Kesinlik (Precision), Duyarlılık (Recall), mAP@0.5, mAP@0.5:0.95  -> Ultralytics doğrulaması
  * Çalışma eşiğinde (conf >= 0.40, IoU >= 0.5) doğru / yanlış / kaçan kutu sayıları
    -> calistir.py'nin kullandığı eşikle gerçek davranış

Kullanım:
  python degerlendir.py
  python degerlendir.py --cihaz cpu
Çıktılar: cikti/degerlendirme/ (metrikler.txt, karışıklık matrisi, PR eğrisi, örnek tahminler)
"""

import argparse
import os
import sys
from pathlib import Path

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KLASOR = Path(__file__).resolve().parent
MODEL = KLASOR / "model" / "spindle_turret_yolo26s.pt"
VERI = KLASOR / "test_seti" / "test.yaml"
CIKTI = KLASOR / "cikti" / "degerlendirme"
GORUNTU_BOYU = 960
CALISMA_CONF = 0.40
IOU_ESIK = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def etiket_oku(yol):
    """YOLO formatındaki etiket dosyasını {sınıf: [(x1, y1, x2, y2), ...]} olarak okur."""
    kutular = {}
    if yol.is_file():
        for satir in yol.read_text().splitlines():
            q = satir.split()
            if len(q) >= 5:
                c, x, y, w, h = int(q[0]), *map(float, q[1:5])
                kutular.setdefault(c, []).append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return kutular


def calisma_esigi(model, cihaz):
    """conf >= CALISMA_CONF tahminleri, IoU >= IOU_ESIK ile etiketlerle açgözlü eşleştirir."""
    sayac = {c: {"TP": 0, "FP": 0, "FN": 0} for c in model.names}
    resimler = sorted((KLASOR / "test_seti" / "images").glob("*.jpg"))
    ek = {"device": cihaz} if cihaz else {}
    for r in model.predict([str(p) for p in resimler], imgsz=GORUNTU_BOYU, conf=CALISMA_CONF,
                           verbose=False, stream=True, **ek):
        gercek = etiket_oku(KLASOR / "test_seti" / "labels" / (Path(r.path).stem + ".txt"))
        for c in model.names:
            tahmin = sorted(((float(b.conf[0]), tuple(b.xyxyn[0].tolist()))
                             for b in r.boxes if int(b.cls[0]) == c), reverse=True)
            kalan = list(gercek.get(c, []))
            for _, kutu in tahmin:
                en_iyi = max(range(len(kalan)), key=lambda k: iou(kutu, kalan[k]), default=None)
                if en_iyi is not None and iou(kutu, kalan[en_iyi]) >= IOU_ESIK:
                    sayac[c]["TP"] += 1
                    kalan.pop(en_iyi)
                else:
                    sayac[c]["FP"] += 1
            sayac[c]["FN"] += len(kalan)
    return sayac, len(resimler)


def main():
    ap = argparse.ArgumentParser(description="Test seti değerlendirmesi")
    ap.add_argument("--cihaz", default="", help="'cpu' ya da GPU numarası ('0'). Boş: otomatik")
    a = ap.parse_args()

    for p in (MODEL, VERI):
        if not p.is_file():
            sys.exit(f"HATA: Dosya bulunamadı: {p}")
    os.chdir(KLASOR)
    from ultralytics import YOLO

    model = YOLO(str(MODEL))
    ek = {"device": a.cihaz} if a.cihaz else {}
    r = model.val(data=str(VERI), split="test", imgsz=GORUNTU_BOYU, batch=8, workers=0, plots=True,
                  project=str(CIKTI.parent), name=CIKTI.name, exist_ok=True, verbose=False, **ek)
    sayac, n_resim = calisma_esigi(model, a.cihaz)

    satirlar = []
    satirlar.append("=" * 72)
    satirlar.append(f" TEST SETİ: {n_resim} kare, eğitimde hiç kullanılmamış videodan; imgsz={GORUNTU_BOYU}")
    satirlar.append("=" * 72)
    satirlar.append(f" {'Sınıf':<10}{'Kesinlik (P)':>14}{'Duyarlılık (R)':>16}{'mAP@0.5':>10}{'mAP@0.5:0.95':>14}")
    satirlar.append(f" {'Tümü':<10}{r.box.mp:>14.3f}{r.box.mr:>16.3f}{r.box.map50:>10.3f}{r.box.map:>14.3f}")
    for k, c in enumerate(r.box.ap_class_index):
        satirlar.append(f" {model.names[int(c)]:<10}{r.box.p[k]:>14.3f}{r.box.r[k]:>16.3f}"
                        f"{r.box.ap50[k]:>10.3f}{r.box.ap[k]:>14.3f}")
    satirlar.append(" Not: P ve R, Ultralytics'in F1'i en yükselten güven eşiğinde verdiği değerlerdir.")
    satirlar.append("")
    satirlar.append(f" ÇALIŞMA EŞİĞİNDE (calistir.py ile aynı: conf >= {CALISMA_CONF:.2f}, IoU >= {IOU_ESIK})")
    satirlar.append(f" {'Sınıf':<10}{'Doğru (TP)':>12}{'Yanlış (FP)':>13}{'Kaçan (FN)':>12}{'Kesinlik':>10}{'Duyarlılık':>12}")
    toplam = {"TP": 0, "FP": 0, "FN": 0}
    for c, s in sayac.items():
        for k in toplam:
            toplam[k] += s[k]
        p = s["TP"] / max(s["TP"] + s["FP"], 1)
        rr = s["TP"] / max(s["TP"] + s["FN"], 1)
        satirlar.append(f" {model.names[c]:<10}{s['TP']:>12d}{s['FP']:>13d}{s['FN']:>12d}{p:>10.3f}{rr:>12.3f}")
    p = toplam["TP"] / max(toplam["TP"] + toplam["FP"], 1)
    rr = toplam["TP"] / max(toplam["TP"] + toplam["FN"], 1)
    satirlar.append(f" {'Tümü':<10}{toplam['TP']:>12d}{toplam['FP']:>13d}{toplam['FN']:>12d}{p:>10.3f}{rr:>12.3f}")
    satirlar.append("=" * 72)

    metin = "\n".join(satirlar)
    print("\n" + metin)
    CIKTI.mkdir(parents=True, exist_ok=True)
    (CIKTI / "metrikler.txt").write_text(metin + "\n", encoding="utf-8-sig")
    print(f" Grafikler ve metrikler: {CIKTI}")


if __name__ == "__main__":
    main()
