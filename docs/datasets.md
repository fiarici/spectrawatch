# Veri Seti: Noisy Drone RF Signal Classification v2

## Kaynak ve lisans
- Kaggle: sgluege/noisy-drone-rf-signal-classification-v2
- Yazarlar: Glüge, Nyfeler, Aghaebrahimian, Ramagnano, Schüpbach (ZHAW)
- Makale: "Robust Low-Cost Drone Detection and Classification Using Convolutional
  Neural Networks in Low SNR Environments", IEEE Journal of Radio Frequency
  Identification, vol. 8, pp. 821-830, 2024. doi: 10.1109/JRFID.2024.3487303
- Lisans: CC BY 4.0 (atıf zorunlu)

## Format
- Toplam ~17,7 bin dosya, 148,88 GB. Kaggle tek dosyaları .zip olarak veriyor.
- Dosya adı: `IQdata_sample{X}_target{Y}_snr{Z}.pt`
- İçerik (torch sözlüğü): `x_iq` -> [2, 1048576] float32 (1. satır I, 2. satır Q),
  `y` -> sınıf, `snr` -> SNR (dB)
- Örnekleme hızı 14 MHz (56 MHz'de kaydedilip indirgenmiş). Bir örnek = 2^20
  karmaşık değer ≈ 74,9 ms
- Ek dosyalar: `class_stats.csv` (sınıf adları ve sayıları), `SNR_stats.csv`

## Sınıflar
| target | sınıf | adet | örnek no aralığı |
|---|---|---|---|
| 0 | DJI | 1280 | 0–1279 |
| 1 | FutabaT14 | 3472 | 1280–4751 |
| 2 | FutabaT7 | 801 | 4752–5552 |
| 3 | Graupner | 801 | 5553–6353 |
| 4 | Noise | 8872 | 8872–17743 |
| 5 | Taranis | 1663 | 6354–8016 |
| 6 | Turnigy | 855 | 8017–8871 |

- Sınıf numaraları alfabetik sırayla verilmiş, örnek numaraları ise başka bir sırayla.
- **DJI dışındaki 5 verici RC kumandası.** Görev "drone tipi" değil, "drone/kumanda
  RF bağlantısını tanıma ve gürültüden ayırt etme".
- Her sınıf kesintisiz bir örnek numarası aralığı kaplıyor.

## Nasıl üretilmiş (makaleden)
- Her verici yankısız odada en az 1 dakika kaydedilmiş, örtüşmeyen 2^20'lik
  vektörlere bölünmüş. Sadece enerji eşiğini geçen vektörler tutulmuş.
- Verici sinyalleri %50 laboratuvar gürültüsü (Bluetooth, Wi-Fi, amplifikatör),
  %50 Gauss gürültüsü ile karıştırılmış. SNR -20 ile +30 dB arasında, 2 dB adımlarla.
- Noise sınıfı iki gürültünün birbiriyle karıştırılmasıyla üretilmiş. Bu sınıfta
  SNR etiketinin bir "sinyal" anlamı yok.

## Yazarların değerlendirmesi
- `train_test_split(stratify=targets)` ile örnek bazında rastgele bölme, gruplama yok.
  "5-fold" aslında 5 kez tekrarlanan rastgele bölme.
- Raporlanan sonuç (VGG11_BN): test doğruluğu ~%94,2, dengeli doğruluk ~%92,8.

## Spektrogram gözlemleri
Görsel: `reports/figures/spectrogram_grid.png` (Hann penceresi, n_fft = hop = 1024,
çift taraflı spektrum)

1. **Frekans atlama:** Tüm vericiler kısa patlamalar halinde, her seferinde farklı
   frekansta yayın yapıyor. Sınıflar patlama şekliyle (genişlik, süre, sıklık)
   ayrışıyor.
2. **Seyreklik:** 75 ms'de 1–5 patlama var. Kısa pencerelerin çoğu patlama içermez,
   yani etiket gürültüsü riski var. Pencere boyu ile karar gecikmesi arasında
   bir denge gerekiyor.
3. **İki gürültü türü gözle ayırt edilebiliyor.** Laboratuvar gürültülü örneklerde
   0 MHz'de yatay bir çizgi var (DC/LO sızıntısı olabilir).
4. **Ölü çerçeveler:** Bazı örneklerde tüm frekanslarda gücün neredeyse sıfıra düştüğü
   kısa zaman dilimleri var (koyu dikey şeritler). İlk ızgarada Turnigy'de görüldü,
   ama aşağıdaki analize göre bu sınıfa özgü değil.
5. Bazı vericiler -10 dB'de hâlâ seçilebiliyor, bazıları neredeyse görünmüyor.

## Alt küme analizi (980 örnek, `scripts/inspect_subset.py`)
Görsel: `reports/figures/model_input_grid.png` (dsp.spectrogram() çıktısı, modelin göreceği girdi)

**Ölü çerçeve** = toplam gücü, örneğin ortanca çerçeve gücünün 30 dB altına düşen
zaman dilimi (2048 çerçeveden). En az bir ölü çerçevesi olan örneklerin oranı:

| DJI | FutabaT14 | FutabaT7 | Graupner | Noise | Taranis | Turnigy |
|---|---|---|---|---|---|---|
| %7,1 | %5,0 | %9,3 | %7,1 | %2,1 | %6,4 | %5,7 |

- **Turnigy hipotezi çürüdü:** Ölü çerçeveler tüm verici sınıflarında benzer oranda var.
  Vericileri birbirinden ayırmak için kısayol olamaz.
- **Zayıf bir ipucu kalıyor:** Noise sınıfında oran daha düşük. Model ölü çerçeveyi
  "verici var" ipucu olarak kullanabilir. Hata analizinde kontrol edilecek.
- **Kümelenme yok:** Ölü çerçeveli örnekler ardışık numaralarda kümelenmiyor
  (±5 komşuluk oranı rastgele dağılımdan ayırt edilemiyor, permütasyon testi p ≈ 0,44).
  Bu, komşu örnekler arası sızıntı hipotezini ne destekliyor ne çürütüyor.

## Açık sorular
- Ardışık örnek numaraları kayıtta zamanca komşu mu? Komşuysa rastgele bölme
  sızıntı yaratır. Rastgele bölme ile blok bölme karşılaştırılarak test edilecek.
- Gürültü türü (laboratuvar / Gauss) örnek bazında öğrenilebilir mi? Dosyada bu bilgi yok.

## Projedeki kararlar
- Veri boyutu nedeniyle alt küme kullanılacak. Seçim deterministik, script ile yapılıyor
  (`scripts/download_samples.py`).
- Dosya listesi `scripts/list_files.py` ile üretiliyor (`data/file_list.csv`).
