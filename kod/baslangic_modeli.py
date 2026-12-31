"""Klasik başlangıç modeli: HOG + HSV histogramı + doğrusal SVM. C yalnızca doğrulama macro F1 ile seçilir.

Kullanım:  python kod/baslangic_modeli.py [split_hasta.csv | split_rastgele.csv]"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from veri_hazirlama import ACIK, SEED, SPL


def oznitelik(yol, n=64):
    with Image.open(yol) as im:
        a = np.asarray(im.convert('RGB').resize((n, n), Image.BILINEAR), dtype=np.float32) / 255.
    h = hog(a @ np.array([0.299, 0.587, 0.114], dtype=np.float32), orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), feature_vector=True)
    hsv, m = rgb2hsv(a), a.sum(-1) > 0.05        # siyah arka plan histograma katılmaz
    return np.concatenate([h, *[np.histogram(hsv[..., k][m], 16, (0, 1))[0] / max(m.sum(), 1) for k in range(3)]]).astype(np.float32)


def main():
    b = pd.read_csv(os.path.join(SPL, sys.argv[1] if len(sys.argv) > 1 else 'split_hasta.csv'))
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(oznitelik, [os.path.join(ACIK, p) for p in b.dosya])))
    y, tr, va, te = b.etiket.values, *[(b.split == s).values for s in ('train', 'val', 'test')]
    kur = lambda C: make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=5000, random_state=SEED)).fit(X[tr], y[tr])
    sonuc = []
    for C in (0.001, 0.01, 0.1, 1.0):
        m = kur(C)
        sonuc.append((f1_score(y[va], m.predict(X[va]), average='macro'), C, m))
        print(f'C={C}: doğrulama macro F1 = {sonuc[-1][0]:.4f}', flush=True)
    f, C, m = max(sonuc, key=lambda t: t[0])
    print(f'Seçilen C={C} | test macro F1 = {f1_score(y[te], m.predict(X[te]), average="macro"):.4f}'
          f' | test ROC AUC = {roc_auc_score(y[te], m.decision_function(X[te])):.4f}')


if __name__ == '__main__':
    main()
