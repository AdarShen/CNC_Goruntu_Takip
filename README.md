# CNC Tornada İş Mili, Taret ve El Tespitiyle Operatör Müdahalesi Tanıma

Derin Öğrenme dersi proje kodu.

## 1. Bu Kod Ne Yapar?

Tezgâhın üstündeki kameradan çekilmiş bir CNC torna videosunu kare kare işler:

- **YOLO26s** nesne tespit modeli (COCO ön-eğitimli ağırlıklardan transfer öğrenmeyle ince ayar yapıldı) iş milini (`Spindle`) ve tareti (`Turret`) kutular.
- **MediaPipe** el modeli operatörün elindeki 21 noktayı bulur; parmak uçları kullanılır.
- **Kural tabanlı olay mantığı** bu ikisini birleştirir:
  - Parmak ucu, kutunun her yönde %10 genişletilmiş bölgesine girerse **temas** başlar.
  - Temas en az **4 sn** sürerse **OLAY** (operatör müdahalesi) olarak zaman damgasıyla kaydedilir.
  - **1,5 sn**'den uzun kopukluk temas süresini bitirir.
  - El nesneyi örttüğü için nesne bir an görülemezse son kutusu **3 sn** korunur.

Pakette işlenmemiş (ham) bir test videosu vardır: `video/test_videosu.mp4`. Bu video eğitimde **hiç** kullanılmadı; modelin görmediği veri üzerinde nasıl çalıştığını gösterir.

## 2. Klasör İçeriği

```text
CNC_Goruntu_Takip/
├── README.md                    # Bu dosya
├── requirements.txt             # Gerekli Python paketleri (sürümleri sabitlenmiş)
├── calistir.py                  # ANA KOD: videoyu işler, olayları kaydeder
├── degerlendir.py               # Test seti başarı ölçümü (mAP@0.5, kesinlik, duyarlılık)
├── model/
│   ├── spindle_turret_yolo26s.pt   # Eğittiğimiz YOLO26s modeli (2 sınıf)
│   └── hand_landmarker.task        # MediaPipe'ın hazır el modeli
├── video/
│   └── test_videosu.mp4            # Ham test videosu (1920x1080, 30 fps, 2 dk 14 sn, sesli)
├── test_seti/
│   ├── images/  labels/            # Test videosundan ~1,9 sn arayla alınmış 72 kare ve
│   │                               # elle düzeltilmiş kutu etiketleri (YOLO formatı)
│   └── test.yaml
├── egitim/
│   ├── egit.py                     # Modeli eğitirken kullandığımız kod (bilgi amaçlı, veri pakette yok)
│   ├── veri.yaml                   # Eğitim veri tanımı örneği
│   └── sonuclar/                   # Eğitimin kendi kayıtları: args.yaml, results.csv, results.png, labels.jpg
└── cikti/                          # (Kod çalışınca oluşur)
```

## 3. Kurulum

> Bir kez yapılır, ~5–10 dk sürer, internet gerekir.

**Gerekli:** 64-bit Python 3.10, 3.11, 3.12 veya 3.13  
*(Geliştirme: Windows + Python 3.10; paket ayrıca Linux'ta Python 3.10 ile, yalnız işlemciyle baştan sona denendi. Python 3.14 ve 32-bit Python desteklenmez; kullanılan paketlerin bu sürümler için kurulum dosyası yok.)*

### Windows (Komut İstemi / cmd)

Bu klasörün içinde:

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Bilgisayarda birden fazla Python varsa ilk satır yerine örneğin:

```cmd
py -3.10 -m venv venv
```

### macOS (Apple Silicon) / Linux

Bu klasörün içinde:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### İsteğe Bağlı: NVIDIA GPU Desteği (Windows/Linux)

NVIDIA ekran kartı varsa işlem çok hızlanır. Kurulumdan sonra şunu da çalıştırın:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

Ekran kartı olmadan da her şey çalışır; yalnızca daha uzun sürer.

## 4. Çalıştırma

Sanal ortam etkinken (komut satırının başında `(venv)` yazar), bu klasörün içinde:

### a) Test videosunu işle (ana adım)

```bash
python calistir.py
```

Ekranda ilerleme ve kalan süre görünür. Bitince olay listesi yazdırılır ve `cikti/` klasörüne şu dosyalar yazılır:

- `cikti/test_videosu_islenmis.mp4` — işlenmiş video (izlemek için açın)
- `cikti/test_videosu_olaylar.csv` — zaman damgalı olay kayıtları (Excel'de açılır)
- `cikti/test_videosu_zaman_cizelgesi.png` — tespit / temas / olay zaman çizelgesi

**İşlenmiş videoda görülenler:**

- **Mavi kutu:** iş mili (`Spindle`) — **Kırmızı kutu:** taret (`Turret`)
- **Sarı ince çerçeve:** temas bölgesi (kutu + %10)
- **Yeşil çizgiler / kırmızı noktalar:** elin iskeleti (MediaPipe)
- **`"temas 2.3 sn"` (sarı):** parmak ucu bölgede, süre sayılıyor
- **`"OLAY"` (kırmızı):** temas 4 sn'yi geçti, müdahale olarak kaydedildi
- Sol üstte video zamanı, sağ üstte o ana kadar kaydedilen olay sayıları

### b) Test seti başarı ölçümü

```bash
python degerlendir.py
```

Sınıf bazında kesinlik (P), duyarlılık (R), `mAP@0.5` ve `mAP@0.5:0.95` yazdırılır; ayrıca `calistir.py`'nin kullandığı güven eşiğinde (`0.40`) doğru / yanlış / kaçan kutu sayıları verilir. Grafikler (karışıklık matrisi, PR eğrisi, örnek tahminler) `cikti/degerlendirme/` klasörüne kaydedilir.

### Hızlı Deneme ve Diğer Seçenekler

Yalnızca ilk 20 saniye (~1–2 dk):

```bash
python calistir.py --max-sn 20
```

Diğer seçenekler:

```bash
python calistir.py --goster              # İşlerken pencerede de gösterir (q: çıkış)
python calistir.py --atla 3              # Her 3. kareyi işler (daha hızlı)
python calistir.py --kaynak baska.mp4    # Başka bir video
python calistir.py --kaynak 0            # Canlı kamera (0, 1, ...)
python calistir.py --cihaz cpu           # Ekran kartı olsa da işlemciyi kullan
python calistir.py --help                # Tüm seçenekler
```

## 5. Beklenen Sonuçlar ve Süre

### a) `python calistir.py` (test videosunun tamamı, 2012 kare işlenir)

Bizim çalıştırmamızda çıkan olay listesi:

| No | Nesne | Başlangıç | Bitiş | Süre |
|---:|-------|----------:|------:|-----:|
| 1 | Spindle | 0:00.1 | 0:05.8 | 5.7 sn |
| 2 | Turret | 0:06.0 | 1:10.3 | 64.3 sn |
| 3 | Spindle | 1:18.1 | 1:37.2 | 19.1 sn |
| 4 | Turret | 1:37.1 | 1:51.1 | 14.0 sn |
| 5 | Turret | 1:58.1 | 2:02.3 | 4.2 sn |
| 6 | Turret | 2:04.3 | 2:14.1 | 9.8 sn |

Farklı donanımda (özellikle GPU'da) sayısal küçük farklar yüzünden olay sınırları bir-iki kare (~0,1 sn) kayabilir.

**Bilinen sınır:** El tareti neredeyse tamamen örttüğünde taret kutusu bulunamıyor. Kayıp 3 sn'yi aşarsa (videoda ~1:10–1:15 ve ~2:02–2:04) temas sayımı kesiliyor; bu yüzden 2. olay erken bitiyor, 5. ve 6. olaylar ikiye bölünüyor.

**Süre:** Yalnız işlemciyle (CPU), 2 çekirdekli bir sanal makinede ~14 dk sürdü (2,4 kare/sn). Güncel dizüstü işlemcilerinde genellikle daha kısa sürer; NVIDIA ekran kartıyla çok daha hızlıdır. İlerleme satırı kalan süreyi gösterir.

### b) `python degerlendir.py` (72 test karesi, 144 kutu; ~1–2 dk)

| Sınıf | Kesinlik (P) | Duyarlılık (R) | mAP@0.5 | mAP@0.5:0.95 |
|-------|-------------:|---------------:|--------:|-------------:|
| **Tümü** | **0.986** | **0.963** | **0.975** | **0.883** |
| Spindle | 0.973 | 0.990 | 0.995 | 0.987 |
| Turret | 1.000 | 0.936 | 0.955 | 0.778 |

Çalışma eşiğinde (`conf >= 0.40`): **136 doğru, 0 yanlış, 8 kaçan kutu** (Spindle 2, Turret 6 kaçan). Kaçan 8 kutunun hepsinde el, nesnenin büyük kısmını örtüyor.

## 6. Sorun Giderme

- **`"python tanınmıyor"` / `"'python' is not recognized"`:**  
  Python kurulu değil ya da PATH'e eklenmemiş. `python.org`'dan 64-bit Python 3.10–3.13 kurarken *"Add python.exe to PATH"* kutusunu işaretleyin ya da `py -3.10` kullanın.
- **PowerShell'de `"venv\Scripts\activate ... running scripts is disabled"` hatası:**  
  Komut İstemi'ni (`cmd`) kullanın ya da PowerShell'de önce şunu yazın:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```
- **`pip install` mediapipe / numpy / torch için `"No matching distribution"` diyor:**  
  Python sürümü uygun değil (3.14 ya da 32-bit). 64-bit Python 3.10–3.13 ile yeni bir `venv` oluşturun.
- **`torch` içe aktarılırken `"DLL load failed"` / `"WinError 126"` (`c10.dll` vb.):**  
  Microsoft Visual C++ Redistributable (x64) eksik. Microsoft'un resmi sayfasından *"Latest supported Visual C++ Redistributable"* (`vc_redist.x64.exe`) kurun.
- **İşlenmiş video bazı oynatıcılarda açılmıyor:**  
  Video MPEG-4 (`mp4v`) olarak yazılır; Windows Filmler ve TV ile VLC açar. Tarayıcılar bu biçimi oynatmayabilir; VLC kullanın.
- **Çok yavaş:**  
  Ekran kartı yoksa normaldir; `--atla 3` ile işlenen kare sayısı azalır ya da `--max-sn 60` ile videonun bir kısmı işlenir. NVIDIA kartı varsa 3. bölümdeki isteğe bağlı komutla GPU sürümünü kurun.
- **İlk çalıştırma:**  
  İlk çalıştırmada Ultralytics bir ayar dosyası oluşturur ve `degerlendir.py` grafik için küçük bir yazı tipi dosyası indirebilir; bunlar normaldir.

## 7. Notlar

- Eğitim verisi (sahada çekilmiş 1.215 etiketli fotoğraf) firmanın izniyle toplandı ve yalnızca bu proje için kullanılabildiği için pakete eklenmedi. Eğitilmiş model pakette hazırdır; eğitimin nasıl yapıldığı `egitim/egit.py` ve `egitim/sonuclar/` içindedir.
- Test seti etiketleri, test karelerine modelin ön-etiketleri alınıp AnyLabeling'de elle düzeltilerek hazırlandı (72 karede 144 kutu).
- `hand_landmarker.task`, Google MediaPipe'ın hazır el noktası modelidir (Apache 2.0).
