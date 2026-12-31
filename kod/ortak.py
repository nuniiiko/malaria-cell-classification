"""Ortak yollar, veri yükleme, ölçütler, eğitim ve kayıt işlevleri (02 not defteriyle aynı protokol)."""
import gc
import json
import os
import tempfile
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

PROJE_ADI = 'malaria-cell-classification'
SEED = 42
TOHUMLAR = [42, 123, 2026]
SINIFLAR = ['Uninfected', 'Parasitized']      # 1 = enfekte (hastalık sınıfı)
BOYUT = 128
BATCH = 64
# HIZLI=1: yalnızca kodun çalıştığını sınayan küçük deneme. Sonuçları değerlendirmeye katılmaz.
HIZLI = os.environ.get('HIZLI') == '1'

PROJE = os.environ.get('PROJE_DIR', os.path.abspath(PROJE_ADI))
VERI = os.environ.get('VERI_DIR', os.path.join(PROJE, 'veri'))
ACIK = os.path.join(VERI, 'acik')
FIG, LOG, MOD, RES, SPL = [os.path.join(PROJE, d) for d in ['figures', 'logs', 'models', 'results', 'splits']]
for _d in (FIG, LOG, MOD, RES, SPL):
    os.makedirs(_d, exist_ok=True)
SONUC_CSV = os.path.join(RES, 'results.csv')


def donanim():
    g = tf.config.list_physical_devices('GPU')
    if not g:
        return 'CPU'
    try:
        return tf.config.experimental.get_device_details(g[0]).get('device_name', 'GPU')
    except Exception:
        return 'GPU'


# ------------------------------------------------------------------ veri
def kare_yukle(yol, boyut=BOYUT):
    """Siyah kenarla kareye tamamlar (hücre şekli bozulmaz), sonra yeniden boyutlandırır."""
    with Image.open(yol) as im:
        im = im.convert('RGB')
        w, h = im.size
        s = max(w, h)
        kare = Image.new('RGB', (s, s), (0, 0, 0))
        kare.paste(im, ((s - w) // 2, (s - h) // 2))
        return np.asarray(kare.resize((boyut, boyut), Image.BILINEAR), dtype=np.uint8)


def veri_yukle(split_dosyasi='split_hasta.csv'):
    """{'train'|'val'|'test': (X, y, hasta)} döndürür. Test yalnızca 04 not defterinde kullanılır."""
    b = pd.read_csv(os.path.join(SPL, split_dosyasi))
    if HIZLI:
        b = pd.concat([g.sample(min(len(g), 60), random_state=SEED) for _, g in b.groupby(['split', 'sinif'])])
        b = b.reset_index(drop=True)
    onbellek = os.path.join(VERI, f'X{BOYUT}.npy')
    hepsi = pd.read_csv(os.path.join(SPL, 'split_hasta.csv'))
    if not HIZLI and os.path.exists(onbellek):
        X = np.load(onbellek)
        assert len(X) == len(hepsi), 'Önbellek bölme dosyasıyla uyuşmuyor; X128.npy dosyasını silin.'
        # iki bölme dosyası aynı satır sırasını kullanır; yine de dosya adıyla eşlenir
        if not (hepsi.dosya.values == b.dosya.values).all():
            X = X[pd.Series(np.arange(len(hepsi)), index=hepsi.dosya).loc[b.dosya].values]
    else:
        with ThreadPoolExecutor(8) as ex:
            X = np.stack(list(ex.map(kare_yukle, [os.path.join(ACIK, p) for p in b.dosya])))
        if not HIZLI and split_dosyasi == 'split_hasta.csv':
            np.save(onbellek, X)
    y = b.etiket.values.astype(np.int32)
    return {s: (X[m], y[m], b.hasta.values[m]) for s in ['train', 'val', 'test'] for m in [(b.split == s).values]}


def artir(x, y):
    """Yalnızca eğitim: çevirme, 90° döndürme, hafif parlaklık. Boya tanı taşıdığı için renk tonu değişmez."""
    x = tf.cast(x, tf.float32)
    x = tf.image.random_flip_up_down(tf.image.random_flip_left_right(x))
    x = tf.image.rot90(x, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    return tf.clip_by_value(x * tf.random.uniform([], 0.9, 1.1), 0., 255.), y


def kume(X, y, egitim, tohum=SEED):
    ds = tf.data.Dataset.from_tensor_slices((X, tf.one_hot(y, 2)))
    if egitim:
        ds = ds.shuffle(8192, seed=tohum, reshuffle_each_iteration=True).map(artir, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def olasilik(model, X, batch=256):
    return np.concatenate([np.asarray(model(X[i:i + batch].astype(np.float32), training=False), np.float32)
                           for i in range(0, len(X), batch)])


# ------------------------------------------------------------------ ölçütler ve kayıt
def olcutler(y, skor, esik=0.5, on_ek=''):
    """skor: enfekte sınıfının olasılığı."""
    t = (skor >= esik).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, t, average='macro', zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, t, labels=[0, 1]).ravel()
    o = dict(accuracy=accuracy_score(y, t), balanced_accuracy=balanced_accuracy_score(y, t), macro_precision=p,
             macro_recall=r, macro_f1=f, weighted_f1=f1_score(y, t, average='weighted', zero_division=0),
             kappa=cohen_kappa_score(y, t), mcc=matthews_corrcoef(y, t), roc_auc=roc_auc_score(y, skor),
             sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), kacirilan_enfekte=int(fn))
    return {on_ek + k: v for k, v in o.items()}


def macro_f1(y, skor, esik=0.5):
    return f1_score(y, (skor >= esik).astype(int), average='macro')


def sonuc_ekle(satir):
    yeni = pd.DataFrame([satir])
    if os.path.exists(SONUC_CSV):
        eski = pd.read_csv(SONUC_CSV)
        a = ['model', 'bolme', 'tohum']
        ayni = (eski[a].astype(str) == yeni[a].astype(str).iloc[0]).all(axis=1)
        yeni = pd.concat([eski[~ayni], yeni], ignore_index=True)
    yeni.to_csv(SONUC_CSV, index=False)


def gecikme_olc(model, X, n=110, isinma=10):
    """Batch 1; ilk 10 ısınma çalıştırması ölçüme katılmaz."""
    f = tf.function(lambda x: model(x, training=False))
    s = []
    for k in range(n):
        x = tf.constant(X[k % len(X)][None].astype(np.float32))
        t0 = time.perf_counter(); f(x).numpy(); t1 = time.perf_counter()
        if k >= isinma:
            s.append((t1 - t0) * 1000)
    return float(np.median(s)), float(np.percentile(s, 95))


# ------------------------------------------------------------------ eğitim
VARSAYILAN = dict(lr=1e-3, wd=1e-4, dropout=None, ls=0.05, lr2=1e-4, ince_oran=0.30)


def derle(model, lr, wd, ls):
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=ls),
                  metrics=['accuracy', keras.metrics.F1Score(average='macro', name='f1')])


def _evre(model, tr, va, epoch, sabir, yol, ek=()):
    cb = [keras.callbacks.ModelCheckpoint(yol, monitor='val_f1', mode='max', save_best_only=True, save_weights_only=True),
          keras.callbacks.EarlyStopping(monitor='val_f1', mode='max', patience=sabir),
          keras.callbacks.ReduceLROnPlateau(monitor='val_f1', mode='max', factor=0.5, patience=max(2, sabir // 2),
                                            min_lr=1e-6), *ek]
    return pd.DataFrame(model.fit(tr, validation_data=va, epochs=epoch, callbacks=cb, verbose=0).history)


def ince_ayar_ac(omurga, oran):
    omurga.trainable = True
    kesim = int(len(omurga.layers) * (1 - oran))
    for k, kat in enumerate(omurga.layers):
        kat.trainable = k >= kesim and not isinstance(kat, keras.layers.BatchNormalization)


def egit_model(kur, transfer, veri, hp=None, tohum=SEED, epochlar=None, ek=()):
    """Modeli eğitir, en iyi doğrulama macro F1 ağırlığını geri yükler. (model, geçmiş, bilgi) döndürür.

    epochlar: sıfırdan (epoch, sabır); transferde ((evre1), (evre2)).
    """
    hp = {**VARSAYILAN, **(hp or {})}
    keras.backend.clear_session(); gc.collect()
    keras.utils.set_random_seed(tohum)
    (Xt, yt, _), (Xv, yv, _) = veri['train'], veri['val']
    tr, va = kume(Xt, yt, True, tohum), kume(Xv, yv, False)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        y1, y2 = os.path.join(td, '1.weights.h5'), os.path.join(td, '2.weights.h5')
        if transfer:
            e1, e2 = epochlar or ((5, 2), (10, 3))
            if HIZLI:
                e1, e2 = (1, 1), (1, 1)
            model, omurga = kur(hp)
            derle(model, hp['lr'], hp['wd'], hp['ls'])
            g1 = _evre(model, tr, va, *e1, y1, ek)
            model.load_weights(y1)
            ince_ayar_ac(omurga, hp['ince_oran'])
            derle(model, hp['lr2'], hp['wd'], hp['ls'])
            g2 = _evre(model, tr, va, *e2, y2, ek)
            g = pd.concat([g1, g2], ignore_index=True)
            model.load_weights(y2 if g2.val_f1.max() >= g1.val_f1.max() else y1)
            ince = len(g1)
        else:
            e = (1, 1) if HIZLI else (epochlar or (20, 5))
            model = kur(hp)
            derle(model, hp['lr'], hp['wd'], hp['ls'])
            g = _evre(model, tr, va, *e, y1, ek)
            model.load_weights(y1)
            ince = None
    bilgi = dict(sure_sn=round(time.time() - t0, 1), en_iyi_epoch=int(g.val_f1.idxmax()) + 1,
                 toplam_epoch=len(g), ince_ayar_baslangici=ince, hp=hp, tohum=tohum)
    return model, g, bilgi


def deney(ad, aile, kur, transfer, veri, hp=None, tohum=SEED, bolme='hasta_bazli'):
    """Tek deneyi yapar ve kaydeder; bitmişse atlar. Model dosyası: models/<ad>_s<tohum>.keras"""
    kod = f'{ad}_s{tohum}'
    yol, py = os.path.join(MOD, kod + '.keras'), os.path.join(RES, f'val_olasilik_{kod}.npy')
    if os.path.exists(yol) and os.path.exists(py):
        p = np.load(py); print(f'{kod}: zaten bitmiş, val macro F1 = {macro_f1(veri["val"][1], p[:, 1]):.4f}')
        return p
    model, g, b = egit_model(kur, transfer, veri, hp, tohum)
    p = olasilik(model, veri['val'][0])
    model.save(yol)
    med, p95 = gecikme_olc(model, veri['val'][0])
    g.to_csv(os.path.join(LOG, f'gecmis_{kod}.csv'), index=False)
    json.dump(dict(model=ad, aile=aile, batch=BATCH, optimizer='AdamW', durdurma='val macro F1', donanim=donanim(), **b),
              open(os.path.join(LOG, f'deney_{kod}.json'), 'w'), indent=2, ensure_ascii=False)
    sonuc_ekle(dict(model=ad, aile=aile, bolme=bolme, tohum=tohum, giris_boyutu=f'{BOYUT}x{BOYUT}',
                    parametre_sayisi=model.count_params(),
                    en_iyi_hiperparametre=json.dumps({k: v for k, v in b['hp'].items() if v is not None}),
                    epoch=f"{b['en_iyi_epoch']}/{b['toplam_epoch']}", batch=BATCH, optimizer='AdamW',
                    ogrenme_orani=b['hp']['lr'], kayip=f"CCE + LS {b['hp']['ls']}", egitim_suresi_sn=b['sure_sn'],
                    **olcutler(veri['val'][1], p[:, 1], on_ek='val_'),
                    model_boyutu_mb=round(os.path.getsize(yol) / 2 ** 20, 2),
                    gecikme_ms_medyan=med, gecikme_ms_p95=p95, donanim=donanim()))
    np.save(py, p)      # en son yazılır: varsa deney gerçekten bitmiştir
    print(f"{kod}: val macro F1 = {macro_f1(veri['val'][1], p[:, 1]):.4f} | epoch {b['en_iyi_epoch']}/{b['toplam_epoch']}"
          f" | {b['sure_sn'] / 60:.1f} dk | {model.count_params():,} parametre")
    return p
