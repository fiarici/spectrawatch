\# Veri Seti: Noisy Drone RF Signal Classification v2



\## Kaynak ve lisans

\- Kaggle: sgluege/noisy-drone-rf-signal-classification-v2

\- Yazarlar: Glüge, Nyfeler, Aghaebrahimian, Ramagnano, Schüpbach (ZHAW)

\- Makale: "Robust Low-Cost Drone Detection and Classification Using Convolutional

&#x20; Neural Networks in Low SNR Environments", IEEE Journal of Radio Frequency

&#x20; Identification, vol. 8, pp. 821-830, 2024. doi: 10.1109/JRFID.2024.3487303

\- Lisans: CC BY 4.0 (atıf zorunlu)



\## Format

\- Toplam \~17,7 bin dosya, 148,88 GB. Kaggle tek dosyaları .zip olarak veriyor.

\- Dosya adı: `IQdata\\\_sample{X}\\\_target{Y}\\\_snr{Z}.pt`

\- İçerik (torch sözlüğü): `x\\\_iq` -> \[2, 1048576] float32 (1. satır I, 2. satır Q),

&#x20; `y` -> sınıf, `snr` -> SNR (dB)

\- Örnekleme hızı 14 MHz (56 MHz'de kaydedilip indirgenmiş). Bir örnek = 2^20

&#x20; karmaşık değer ≈ 74,9 ms

\- Ek dosyalar: `class\\\_stats.csv` (sınıf adları ve sayıları), `SNR\\\_stats.csv`



\## Sınıflar

| target | sınıf | adet | örnek no aralığı |

|---|---|---|---|

| 0 | DJI | 1280 | 0–1279 |

| 1 | FutabaT14 | 3472 | 1280–4751 |

| 2 | FutabaT7 | 801 | 4752–5552 |

| 3 | Graupner | 801 | 5553–6353 |

| 4 | Noise | 8872 | 8872–17743 |

| 5 | Taranis | 1663 | 6354–8016 |

| 6 | Turnigy | 855 | 8017–8871 |



\- Sınıf numaraları alfabetik sırayla verilmiş, örnek numaraları ise başka bir sırayla.

\- \*\*DJI dışındaki 5 verici RC kumandası.\*\* Görev "drone tipi" değil, "drone/kumanda

&#x20; RF bağlantısını tanıma ve gürültüden ayırt etme".

\- Her sınıf kesintisiz bir örnek numarası aralığı kaplıyor.



\## Nasıl üretilmiş (makaleden)

\- Her verici yankısız odada en az 1 dakika kaydedilmiş, örtüşmeyen 2^20'lik

&#x20; vektörlere bölünmüş. Sadece enerji eşiğini geçen vektörler tutulmuş.

\- Verici sinyalleri %50 laboratuvar gürültüsü (Bluetooth, Wi-Fi, amplifikatör),

&#x20; %50 Gauss gürültüsü ile karıştırılmış. SNR -20 ile +30 dB arasında, 2 dB adımlarla.

\- Noise sınıfı iki gürültünün birbiriyle karıştırılmasıyla üretilmiş. Bu sınıfta

&#x20; SNR etiketinin bir "sinyal" anlamı yok.



\## Yazarların değerlendirmesi

\- `train\\\_test\\\_split(stratify=targets)` ile örnek bazında rastgele bölme, gruplama yok.

&#x20; "5-fold" aslında 5 kez tekrarlanan rastgele bölme.

\- Raporlanan sonuç (VGG11\_BN): test doğruluğu \~%94,2, dengeli doğruluk \~%92,8.



\## Spektrogram gözlemleri

Görsel: `reports/figures/spectrogram\\\_grid.png` (Hann penceresi, n\_fft = hop = 1024,

çift taraflı spektrum)

1\. \*\*Frekans atlama:\*\* Tüm vericiler kısa patlamalar halinde, her seferinde farklı

&#x20;  frekansta yayın yapıyor. Sınıflar patlama şekliyle (genişlik, süre, sıklık)

&#x20;  ayrışıyor.

2\. \*\*Seyreklik:\*\* 75 ms'de 1–5 patlama var. Kısa pencerelerin çoğu patlama içermez,

&#x20;  yani etiket gürültüsü riski var. Pencere boyu ile karar gecikmesi arasında

&#x20;  bir denge gerekiyor.

3\. \*\*İki gürültü türü gözle ayırt edilebiliyor.\*\* Laboratuvar gürültülü örneklerde

&#x20;  0 MHz'de yatay bir çizgi var (DC/LO sızıntısı olabilir).

4\. \*\*Turnigy'de tüm frekanslarda koyu dikey şeritler\*\* var (kayıt kesintisi olabilir).

&#x20;  Sadece bu sınıfta varsa kısayol öğrenmesi riski oluşturur. Kontrol edilecek.

5\. Bazı vericiler -10 dB'de hâlâ seçilebiliyor, bazıları neredeyse görünmüyor.



\## Açık sorular

\- Ardışık örnek numaraları kayıtta zamanca komşu mu? Komşuysa rastgele bölme

&#x20; sızıntı yaratır. Rastgele bölme ile blok bölme karşılaştırılarak test edilecek.

\- Koyu şeritler başka sınıflarda da var mı?

\- Gürültü türü (laboratuvar / Gauss) örnek bazında öğrenilebilir mi? Dosyada bu bilgi yok.



\## Projedeki kararlar

\- Veri boyutu nedeniyle alt küme kullanılacak. Seçim deterministik, script ile yapılıyor

&#x20; (`scripts/download\\\_samples.py`).

\- Dosya listesi `scripts/list\\\_files.py` ile üretiliyor (`data/file\\\_list.csv`).

