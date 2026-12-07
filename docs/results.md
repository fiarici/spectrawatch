# Sonuçlar

Bu dosyadaki her sayı `experiments/` altındaki bir deneye bağlıdır.
Tablolar şu komutlarla yeniden üretilebilir:

```
python scripts/train_xgb.py                                   # E001, E002
python scripts/train_cnn.py                                   # E003, E004
python scripts/analyze_predictions.py E004                    # kat x sınıf tablosu
python scripts/compare_experiments.py E001 E002 E003 E004     # testler, sınıf ve SNR tabloları
```

## Deney düzeni

- **Veri:** Noisy Drone RF v2'den 980 örneklik alt küme: 7 sınıf x 7 blok x 20 ardışık örnek
  (`scripts/download_subset.py`, ayrıntılar `docs/datasets.md`).
- **Girdi:** `dsp.spectrogram()`: %50 örtüşmeli Hann STFT, doğrusal güçte 4x8 havuzlama,
  medyan normalizasyonu, 256 x 256 (`config/spectrogram.json`).
- **Bölmeler** (`scripts/make_splits.py`), her ikisinde de her kat ve her sınıf için 100 train / 20 val / 20 test:
  - **Rastgele:** örnekler sınıf içinde karıştırılır (yazarların yöntemi). 7 kat, kat no = tohum.
  - **Blok:** bir bloğun 20 örneği hep aynı tarafta. 7 kat, her blok bir kez test.
- **Komşu maruziyeti:** test örneklerinin ±1 numaralı komşusu rastgele bölmede **%91,1**
  oranında eğitimde, blok bölmede **%0** (`scripts/make_splits.py` çıktısı).
- **Modeller:**
  - `features+xgb`: 34 el yapımı öznitelik (`spectrawatch/features.py`) + XGBoost,
    val ile erken durdurma.
  - `small_cnn`: 61.111 parametreli CNN (`spectrawatch/models/cnn.py`), 30 epoch,
    AdamW, kosinüs öğrenme oranı, en iyi val macro-F1 epoch'u seçilir. Veri artırma yok.
  - Model seçimi hiçbir zaman test setine bakmaz.

## Ana sonuç

| exp_id | Model | Bölme | Doğruluk (ort ± std, 7 kat) | macro-F1 |
|---|---|---|---|---|
| E001 | features+xgb | rastgele | 0,7010 ± 0,0318 | 0,7027 ± 0,0306 |
| E002 | features+xgb | blok | 0,6255 ± 0,1011 | 0,6195 ± 0,1044 |
| E003 | small_cnn | rastgele | 0,7673 ± 0,0222 | 0,7744 ± 0,0195 |
| E004 | small_cnn | blok | 0,7469 ± 0,0477 | 0,7505 ± 0,0573 |

İstatistiksel karşılaştırmalar (`compare_experiments.py`):

| Karşılaştırma | Fark | Test | p |
|---|---|---|---|
| XGBoost: rastgele - blok (E001 - E002) | +7,6 puan | Welch | 0,100 |
| CNN: rastgele - blok (E003 - E004) | +2,0 puan | Welch | 0,333 |
| Rastgele bölmede: CNN - XGBoost (E003 - E001) | +6,6 puan, 7/7 katta | eşleştirilmiş t | 0,0002 |
| Blok bölmede: CNN - XGBoost (E004 - E002) | +12,1 puan, 7/7 katta | eşleştirilmiş t | 0,0039 |

## Bulgular

**1. Rastgele bölmenin iyimserliği modele bağlı.**
XGBoost'ta rastgele bölme blok bölmeden 7,6 puan yüksek ve kat oynamasını üç kat dar
gösteriyor (std 3,2'ye karşı 10,1 puan). CNN'de fark 2,0 puana iniyor ve anlamlı değil.
Komşu sızıntısı her test örneğinin %91'inde mümkün olsa da sonuca etkisi modele göre değişti.
Tek bir modelle yapılan karşılaştırma bu etkiyi abartabilir ya da gizleyebilir.

**2. CNN, kaydın görmediği bölümlerine çok daha iyi genelleşiyor.**
Blok bölmede CNN, XGBoost'tan 12,1 puan iyi ve 7 katın hepsinde önde. Bloklar arası
oynama yarıya iniyor (std 10,1'den 4,8 puana).

**3. Noise sınıfı: yanlış alarm riski XGBoost'ta büyük, CNN'de küçük.**
Blok bölmede Noise doğruluğu XGBoost'ta 0,51 ve bloktan bloğa 0,05 ile 0,90 arasında
değişiyor. CNN'de 0,83 (0,50–1,00). Noise sınıfı "ortamda verici yok" demek olduğu için
bu, sahadaki yanlış alarm oranıyla doğrudan ilişkili.

**4. CNN'de hata türü değişiyor: yanlış alarmdan kaçırılan tespite.**
E004 karmaşıklık matrisinde vericilerin önemli bir kısmı Noise olarak tahmin ediliyor
(DJI: 140'tan 37, FutabaT14: 140'tan 39). XGBoost gürültüyü verici sanıyordu, CNN bazı
vericileri gürültü sanıyor. Bir tespit sisteminde bu iki hatanın bedeli farklı.

**5. FutabaT14 en zayıf sınıf ve 5. blokta çöküyor.**
Blok bölmede FutabaT14 doğruluğu iki modelde de 0,56. CNN'de 5. test bloğunda 20 örneğin
hiçbiri doğru değil (`experiments/analysis/E004_fold_class.csv`). Bu blokta iki ölü
çerçeveli örnek var (4171, 4175), ama bu tek başına 20 hatayı açıklamıyor. İncelenecek.

**6. −12 dB'nin altında iki model de şans seviyesine yakın.**

| SNR (Noise hariç) | XGBoost blok (E002) | CNN blok (E004) |
|---|---|---|
| −20 … −12 dB | 0,21 | 0,19 |
| −10 … −2 dB | 0,58 | 0,70 |
| 0 … 8 dB | 0,75 | 0,82 |
| 10 … 18 dB | 0,79 | 0,93 |
| 20 … 30 dB | 0,84 | 0,94 |

CNN'in üstünlüğü orta ve yüksek SNR'da. En düşük aralıkta spektrogramda sinyal gözle de
seçilemiyordu (`reports/figures/model_input_grid.png`). Bu, girdinin bir sınırı olabilir.

## Sınırlamalar

- Veri setinin %5,5'i kullanıldı (980 / 17.744 örnek). Kat başına test seti 140 örnek,
  yani tek bir katın doğruluğu yaklaşık ±4 puan örneklem gürültüsü taşıyor. Kat x sınıf
  tablosundaki her hücre 20 örnek.
- Her verici tek bir cihazdan kaydedilmiş. Model, verici modelini değil o tek cihazı
  öğreniyor olabilir.
- Yazarların sonucuyla (VGG11, ~%94) doğrudan karşılaştırılamaz: farklı model boyutu,
  farklı girdi çözünürlüğü, veri setinin tamamına karşı alt küme.
- Rastgele bölmenin kat sayısı (7) küçük, iki bölme arasındaki farkların p değerleri
  bu yüzden temkinli okunmalı.

## Sıradaki deneyler

- Sentetik kanal artırma (gürültü, frekans kayması, girişim) ve ablasyon. Soru: düşük SNR
  bölgesi iyileşir mi?
- FutabaT14'ün 5. bloğu ve Noise'a kaçan vericiler için hata analizi (Grad-CAM).
