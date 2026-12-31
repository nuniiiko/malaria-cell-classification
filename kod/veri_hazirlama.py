"""Veri hazırlama: indirme, SHA256 doğrulama, açma, denetim, eşleme CSV kontrolü ve bölmeler (tohum 42).

Kullanım:
    python kod/veri_hazirlama.py              # indirir, açar, denetler; splits/ yoksa bölmeleri üretir
    python kod/veri_hazirlama.py --kontrol    # bölmeleri yeniden üretip splits/ altındakilerle karşılaştırır
Klasörler PROJE_DIR ve VERI_DIR ortam değişkenleriyle değiştirilebilir.
Yakın kopya taraması (pHash) 01 not defterindedir; farklı hastalar arasında kopya bulunmadığı için grup = hastadır."""
import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

KOK = 'https://data.lhncbc.nlm.nih.gov/public/Malaria/'
SHA256 = '0a949556b2414159b5100192609805376654c4266d8d187be9b1922fad43c668'
ESLEME = ['patientid_cellmapping_parasitized.csv', 'patientid_cellmapping_uninfected.csv']
SINIFLAR = ['Uninfected', 'Parasitized']
BEKLENEN = 13779
SEED = 42
PROJE = os.environ.get('PROJE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERI = os.environ.get('VERI_DIR', os.path.join(PROJE, 'veri'))
ACIK = os.path.join(VERI, 'acik')
SPL = os.path.join(PROJE, 'splits')


def indir(ad):
    hedef = os.path.join(VERI, ad)
    if not os.path.exists(hedef):
        print('İndiriliyor:', KOK + ad)
        istek = urllib.request.Request(KOK + ad, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(istek, timeout=60) as r, open(hedef + '.part', 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        os.replace(hedef + '.part', hedef)
    return hedef


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, 'rb') as f:
        for parca in iter(lambda: f.read(1 << 20), b''):
            h.update(parca)
    return h.hexdigest()


def hasta_kodu(ad):
    """C47P8thinOriginalOlympusCX21 ve C47P8thin_Original_Motic aynı hastadır: yalnızca C..P.. kısmı alınır."""
    return re.match(r'C\d+[AB]?(?:P\d+)?', ad).group(0)


def listele():
    kayit, ayiklanan = [], []
    for etiket, sinif in enumerate(SINIFLAR):
        klasor = os.path.join(ACIK, 'cell_images', sinif)
        for ad in sorted(os.listdir(klasor)):
            yol = os.path.join(klasor, ad)
            if not ad.lower().endswith('.png'):
                ayiklanan.append(f'{sinif}/{ad}')
                continue
            with Image.open(yol) as im:
                im.verify()                      # bozuk dosyada hata verir
            kayit.append((os.path.relpath(yol, ACIK), sinif, etiket, hasta_kodu(ad)))
    df = pd.DataFrame(kayit, columns=['dosya', 'sinif', 'etiket', 'hasta'])
    df['grup'] = df.hasta
    return df, ayiklanan


def esleme_kontrol(df):
    """Dosya adından çıkarılan hasta kodunu resmî eşleme CSV dosyalarıyla karşılaştırır."""
    csv.field_size_limit(sys.maxsize)
    kod = {}
    for ad in ESLEME:
        with open(os.path.join(VERI, ad), encoding='utf-8') as f:
            for satir in f:
                hasta, _, liste = satir.partition(',')
                for dosya in re.findall(r"[\w.\-]+\.png", liste):
                    kod[dosya] = hasta
    adlar = df.dosya.map(os.path.basename)
    bulunan = adlar.isin(kod)
    uyan = [hasta_kodu(kod[a]) == h for a, h in zip(adlar[bulunan], df.hasta[bulunan])]
    print(f'Eşleme CSV: {bulunan.sum()} / {len(df)} görüntü bulundu, hasta kodu uyuşan {sum(uyan)}')


def hasta_bolmesi(df):
    y, g, n = df.etiket.values, df.grup.values, len(df)
    puan = lambda i: abs(len(i) / n - 0.15) + abs(y[i].mean() - 0.5)
    aday = []
    for tv, te in StratifiedGroupKFold(7, shuffle=True, random_state=SEED).split(df, y, g):
        for _, va in StratifiedGroupKFold(6, shuffle=True, random_state=SEED).split(tv, y[tv], g[tv]):
            aday.append((puan(te) + puan(tv[va]), len(aday), tv[va], te))
    _, _, va, te = min(aday, key=lambda a: a[:2])
    split = np.full(n, 'train', dtype=object)
    split[va], split[te] = 'val', 'test'
    d = df.assign(split=split)
    assert (d.groupby('grup').split.nunique() == 1).all(), 'Aynı hasta iki kümede!'
    return d


def rastgele_bolme(df):
    tv, te = train_test_split(df.index, test_size=0.15, stratify=df.etiket, random_state=SEED)
    _, va = train_test_split(tv, test_size=0.15 / 0.85, stratify=df.etiket[tv], random_state=SEED)
    d = df.assign(split='train')
    d.loc[va, 'split'], d.loc[te, 'split'] = 'val', 'test'
    return d


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--kontrol', action='store_true')
    s = a.parse_args()
    os.makedirs(VERI, exist_ok=True)
    arsiv = indir('cell_images.zip')
    assert sha256(arsiv) == SHA256, 'SHA256 uyuşmuyor; arşivi silip yeniden indirin'
    print('SHA256 doğrulandı')
    for ad in ESLEME:
        indir(ad)
    if not os.path.isdir(os.path.join(ACIK, 'cell_images')):
        with zipfile.ZipFile(arsiv) as z:
            z.extractall(ACIK)
    df, ayiklanan = listele()
    print(f'Görüntü: {len(df)} | hasta: {df.hasta.nunique()} | ayıklanan: {ayiklanan}')
    assert (df.sinif.value_counts() == BEKLENEN).all(), 'Sınıf sayıları atama dosyasından farklı'
    esleme_kontrol(df)
    os.makedirs(SPL, exist_ok=True)
    for ad, d in (('split_hasta.csv', hasta_bolmesi(df)), ('split_rastgele.csv', rastgele_bolme(df))):
        yol = os.path.join(SPL, ad)
        if os.path.exists(yol):
            k = pd.read_csv(yol).set_index('dosya').split
            ayni = (k.loc[d.dosya].values == d.split.values).mean()
            print(f'{ad}: kayıtlı liste korunuyor' + (f'; yeniden üretilenle uyum %{100 * ayni:.1f}' if s.kontrol else ''))
        else:
            d.to_csv(yol, index=False)
            print(f'{ad} yazıldı:', d.split.value_counts().to_dict())


if __name__ == '__main__':
    main()
