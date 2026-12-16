"""
Modelin nasıl eğitildiğini gösteren eğitim kodu (BİLGİ AMAÇLI).

Eğitim verisi (sahada çekilen 1.215 etiketli fotoğraf) firmanın izniyle toplandığı ve
yalnızca bu proje için kullanılabildiği için pakete eklenmemiştir. Bu yüzden bu dosya
veri olmadan çalışmaz; eğitilmiş model model/spindle_turret_yolo26s.pt olarak hazırdır.

Kullanılan ayarlar, eğitimin kendi kaydıyla (sonuclar/args.yaml) birebir aynıdır.
Burada yalnızca Ultralytics varsayılanından farklı olanlar yazılmıştır.

Veri bölme (sahne bazlı, sızıntıyı önlemek için):
  Fotoğraflar çekim zamanına göre 54 "sahne"ye ayrıldı; aynı sahnenin kareleri hep aynı
  kümeye gitti -> eğitim 1.032 / doğrulama 64 / fotoğraf-test 119.
  Asıl başarı ölçümü ise hiç kullanılmamış ayrı bir videodan yapıldı (bkz. ../degerlendir.py).
"""

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26s.pt")   # COCO üzerinde ön-eğitimli ağırlıklar (transfer öğrenme)
    model.train(
        data="veri.yaml",        # 2 sınıf: 0 Spindle (iş mili), 1 Turret (taret)
        epochs=50,
        imgsz=960,               # varsayılan 640; proje tanımındaki gibi 960
        batch=6,
        workers=0,
        fliplr=0.0,              # yatay çevirme kapalı (sabit kamera açısı: iş mili her karede solda)
        seed=0,
        # Diğer her şey varsayılan: optimizer=auto (AdamW seçildi, lr0≈0.0017),
        # mosaic=1.0 (son 10 epoch kapalı), HSV renk oynatma, ölçek ±%50, kaydırma ±%10,
        # rastgele silme 0.4, karışık hassasiyet (AMP).
    )
