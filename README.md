# Sıtma Hücresi Sınıflandırma
NIH ince kan yayması hücre görüntülerini *enfekte / enfekte değil* olarak sınıflandırır.
**Eğitim amaçlıdır, klinik karar aracı değildir.**

## Veri
- Kaynak: https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html (`cell_images.zip`, 353.452.851 bayt)
- SHA256: `0a949556b2414159b5100192609805376654c4266d8d187be9b1922fad43c668`
- Not defterleri arşivi kendisi indirir ve sağlamayı doğrular. Elle indirmek için:
  `curl -fL -o cell_images.zip https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip`
- 27.558 görüntü, 200 hasta. `C47P8` hastası iki mikroskopla çekildiği için arşivde iki kodla geçer; tek hasta sayılır.

## Çalıştırma (Google Colab)
Dosyaları **sırayla** açıp `Çalışma zamanı → Tümünü çalıştır` deyin. Sonuçlar Drive'da
`malaria-cell-classification` klasöründe birikir. Bağlantı koparsa yeniden çalıştırın: biten deneyler atlanır.

| Sıra | Not defteri | İş | GPU |
|---|---|---|---|
| 1 | `01_veri_hazirlama.ipynb` | Veri denetimi, hasta bazlı bölme, HOG+SVM | Gerekmez |
| 2 | `02_sinir_aglari.ipynb` | 10 sinir ağı | L4 |
| 3 | `03_ozgun_model_ve_ablasyon.ipynb` | SitmaNet sürümleri, Optuna araması, 3 tohum, ablasyonlar | L4 |
| 4 | `04_hibrit_test_ve_aciklama.ipynb` | Hibrit, tek seferlik test, açıklanabilirlik, zorlayıcı görevler | L4 |

## Kurulum (yerel)
Python 3.13 önerilir. Bu klasörde:

    python -m venv ortam
    source ortam/bin/activate
    pip install -r requirements.txt

## Komut satırından veri, eğitim ve değerlendirme
    python kod/veri_hazirlama.py              # indirir, SHA256 doğrular, açar, denetler
    python kod/veri_hazirlama.py --kontrol    # kayıtlı bölmelerin yeniden üretilebildiğini sınar
    PROJE_DIR=. python kod/baslangic_modeli.py               # HOG + HSV + SVM
    PROJE_DIR=. python kod/egit.py EfficientNetB0 --tohum 42 # tek model eğitimi
    PROJE_DIR=. python kod/egit.py SitmaNet --ara            # arama + eğitim

Veri varsayılan olarak `veri/` klasörüne iner; `VERI_DIR` ile değiştirilebilir. Bütün deneyler ve test değerlendirmesi
için 01–04 not defterleri aynı `PROJE_DIR` ile sırayla çalıştırılır.

## Tahmin
`en_iyi_model/` klasörü hazırdır. CPU yeterlidir, eğitim verisi gerekmez:

    python predict.py hucre.png

## Kaynak kod (`kod/`)
`veri_hazirlama.py` indirme, denetim, bölme · `baslangic_modeli.py` HOG + SVM · `egit.py` tek model eğitimi · `ortak.py` veri yükleme, eğitim, kayıt · `modeller.py` modeller ve SitmaNet · `arama.py` Optuna · `degerlendirme.py` istatistik, hibrit, bozulmalar ·
`aciklama.py` Grad-CAM, IG, attention rollout · `ek_analiz_gurultu.py` gürültü çözümlemesi · `predict.py` tahmin.
03 ve 04 gereken modülleri içlerinde taşır. Deney ayarları, eğitim geçmişleri ve Optuna denemeleri `logs/` klasöründedir.

## Değerlendirme
Test sonuçlarını 04 not defteri üretir; model ve tohum başına bir satır `results.csv` dosyasındadır. Ana sonuçlar (test, macro F1, üç tohum):

| Model | Macro F1 | Parametre |
|---|---|---|
| Hibrit (SitmaNet + EfficientNetB0) | 0,9762 ± 0,0021 | 4.196.888 |
| EfficientNetB0 | 0,9759 ± 0,0017 | 4.052.133 |
| SitmaNet (özgün) | 0,9596 ± 0,0015 | 144.755 |
| HOG + HSV + SVM (tek tohum) | 0,8790 | 1.813 |

Gürültü çözümlemesi: `python kod/ek_analiz_gurultu.py . <açılmış veri klasörü>`

## Ortam
Sonuçlar Google Colab'da NVIDIA L4 ile alındı: Python 3.13.18, TensorFlow 2.22.0, Keras 3.15.1, scikit-learn 1.6.1, NumPy 2.4.6.
