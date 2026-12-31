"""SitmaNet'te gürültü duyarlılığının kaynağı.
500 doğrulama görüntüsünde BoyaAyirma çıkışındaki kanal grupları ayrı ayrı gürültülü sürümle değiştirilir.
Kullanım:  python ek_analiz_gurultu.py <proje klasörü> <açılmış veri klasörü>"""
import os
import sys

import keras
import numpy as np
import pandas as pd

import degerlendirme as d
import modeller  # noqa: F401  (özel katmanları kaydeder)
import ortak as o

proje, veri = sys.argv[1:3]
b = pd.read_csv(os.path.join(proje, 'splits', 'split_hasta.csv'))
v = b[b.split == 'val'].groupby('sinif').sample(250, random_state=42)
X = np.stack([o.kare_yukle(os.path.join(veri, p)) for p in v.dosya])
y = v.etiket.values
model = keras.models.load_model(os.path.join(proje, 'en_iyi_model', 'SitmaNet_opt.keras'), compile=False)
boya = model.get_layer('boya_ayirma')
kalan = keras.Model([boya.output[0], boya.output[1]], model.output)


def tahmin(ozellik, maske):
    return np.concatenate([np.asarray(kalan([ozellik[i:i + 100], maske[i:i + 100]], training=False))
                           for i in range(0, len(ozellik), 100)])[:, 1]


def yaz(ad, p):
    print(f'{ad:22s} macro F1 = {o.macro_f1(y, p):.4f} | enfekte tahmin oranı = {(p >= .5).mean():.3f}')


f0, m0 = [np.asarray(t) for t in boya(X.astype(np.float32))]
f1, m1 = [np.asarray(t) for t in boya(d.bozuk_kume(X, 'Gaussian gürültü', 1).astype(np.float32))]
yaz('Yok', tahmin(f0, m0))
yaz('Yalnız RGB kanalları', tahmin(np.concatenate([f0[..., :3], f1[..., 3:]], -1), m0))
yaz('Yalnız boya kanalları', tahmin(np.concatenate([f1[..., :3], f0[..., 3:]], -1), m0))
yaz('Yalnız hücre maskesi', tahmin(f0, m1))
yaz('Hepsi', tahmin(f1, m1))
