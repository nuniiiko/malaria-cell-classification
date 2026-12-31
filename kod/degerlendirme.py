"""Test değerlendirmesi, istatistik, kalibrasyon, topluluk ve zorlayıcı görev işlevleri."""
import io

import numpy as np
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import ortak as o


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ topluluk (yalnızca doğrulama kümesiyle öğrenilir)
def agirlik_sec(y, a, b):
    w = np.linspace(0, 1, 21)
    f = np.array([o.macro_f1(y, k * a + (1 - k) * b) for k in w])
    en_iyi = np.flatnonzero(f >= f.max() - 1e-12)
    return float(w[en_iyi[np.argmin(np.abs(w[en_iyi] - 0.5))]])      # eşitlikte dengeli ağırlık


def yigin_ogren(y, a, b):
    return LogisticRegression(C=1.0).fit(np.c_[logit(a), logit(b)], y)


def birlestir(yontem, a, b, parametre=None):
    if yontem == 'ortalama':
        return (a + b) / 2
    if yontem == 'agirlikli':
        return parametre * a + (1 - parametre) * b
    return parametre.predict_proba(np.c_[logit(a), logit(b)])[:, 1]


def birlestirme_karsilastir(y, a, b, hasta):
    """Yöntemleri doğrulama kümesi içinde hasta bazlı 5 katla karşılaştırır (öğrenilen yöntem kendi verisinde puanlanmaz)."""
    dis = {k: np.zeros(len(y)) for k in ['ortalama', 'agirlikli', 'ogrenilmis']}
    for tr, te in GroupKFold(min(5, len(set(hasta)))).split(a, y, hasta):
        dis['ortalama'][te] = birlestir('ortalama', a[te], b[te])
        dis['agirlikli'][te] = birlestir('agirlikli', a[te], b[te], agirlik_sec(y[tr], a[tr], b[tr]))
        dis['ogrenilmis'][te] = birlestir('ogrenilmis', a[te], b[te], yigin_ogren(y[tr], a[tr], b[tr]))
    return {k: o.macro_f1(y, v) for k, v in dis.items()}


def parametre_ogren(yontem, y, a, b):
    return {'ortalama': lambda: None, 'agirlikli': lambda: agirlik_sec(y, a, b),
            'ogrenilmis': lambda: yigin_ogren(y, a, b)}[yontem]()


# ------------------------------------------------------------------ eşik, kalibrasyon, istatistik
def esik_sec(y, p, tolerans=0.002):
    """Macro F1'i en iyiden en çok `tolerans` düşük eşikler içinde duyarlılığı en yüksek olanı seçer.
    Gerekçe: enfekte hücreyi kaçırmak, yanlış alarmdan klinik olarak daha pahalıdır."""
    e = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f = np.array([o.macro_f1(y, p, k) for k in e])
    uygun = e[f >= f.max() - tolerans]
    return float(max(uygun, key=lambda k: (np.mean(p[y == 1] >= k), k)))


def ece(y, p, n=15):
    """En yüksek sınıf olasılığı üzerinden, 15 eşit aralıklı bölme. (ECE, [güven, doğruluk, adet])"""
    guven, dogru = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) == y)
    b = np.clip((guven * n).astype(int), 0, n - 1)
    s = [(guven[b == k].mean(), dogru[b == k].mean(), int((b == k).sum())) for k in range(n) if (b == k).any()]
    return float(sum(abs(g - d) * c for g, d, c in s) / len(y)), s


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def sicaklik_ogren(y, p):
    z = logit(p)
    def nll(t):
        q = np.clip(sigmoid(z / t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 10), method='bounded').x)


def bootstrap(y, p, esik=0.5, n=1000, hasta=None, tohum=42):
    """Yüzde 95 yüzdelik güven aralığı. hasta verilirse hastalar yeniden örneklenir (kümeli bootstrap)."""
    r = np.random.default_rng(tohum)
    gruplar = [np.flatnonzero(hasta == h) for h in np.unique(hasta)] if hasta is not None else None
    d = []
    while len(d) < n:
        i = (np.concatenate([gruplar[k] for k in r.integers(0, len(gruplar), len(gruplar))])
             if gruplar else r.integers(0, len(y), len(y)))
        if len(np.unique(y[i])) == 2:
            d.append(o.olcutler(y[i], p[i], esik))
    return {k: tuple(np.percentile([x[k] for x in d], [2.5, 97.5])) for k in d[0] if k != 'kacirilan_enfekte'}


def mcnemar(y, t1, t2):
    """Kesin (binom) McNemar testi."""
    a, b = int(((t1 == y) & (t2 != y)).sum()), int(((t1 != y) & (t2 == y)).sum())
    return dict(yalniz_1_dogru=a, yalniz_2_dogru=b, p=float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0)


# ------------------------------------------------------------------ zorlayıcı görev 1: bozulmalar
def boz(im, tur, s, r):
    """im: uint8 HxWx3; s: 1..3 şiddet. Bozulma yalnızca hücre piksellerinde kalır (siyah arka plan korunur)."""
    maske = (im.sum(-1, keepdims=True) > 30)
    x = im.astype(np.float32)
    if tur == 'Gaussian gürültü':
        x = x + r.normal(0, [8, 16, 32][s - 1], x.shape)
    elif tur == 'Bulanıklık':
        x = np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur([1, 2, 3][s - 1])), np.float32)
    elif tur == 'JPEG':
        b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=[40, 20, 8][s - 1])
        x = np.asarray(Image.open(b), np.float32)
    elif tur == 'Pozlama':
        x = x * [0.8, 0.65, 0.5][s - 1]
    elif tur == 'Boya solması':          # modaliteye özgü: optik yoğunluk azalır
        x = 256 * np.exp(np.log((x + 1) / 256) * [0.75, 0.5, 0.3][s - 1]) - 1
    return np.where(maske, np.clip(x, 0, 255), im).astype(np.uint8)


BOZULMALAR = ['Gaussian gürültü', 'Bulanıklık', 'JPEG', 'Pozlama', 'Boya solması']


def bozuk_kume(X, tur, s):
    r = np.random.default_rng(o.SEED + s)
    return np.stack([boz(im, tur, s, r) for im in X])


# ------------------------------------------------------------------ zorlayıcı görev 2: seçici tahmin
def kapsama_egrisi(y, p):
    guven, hata = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) != y)
    s = np.argsort(-guven, kind='stable')
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(hata[s]) / n


def red_esigi(y, p, hedef_hata=0.02):
    """Doğrulamada hata oranını hedefin altına indiren en düşük güven eşiği (en geniş kapsama)."""
    guven, hata = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) != y)
    for e in np.arange(0.50, 1.0, 0.005):
        if (guven >= e).any() and hata[guven >= e].mean() <= hedef_hata:
            return float(e)
    return 0.995
