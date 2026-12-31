"""Model tanımları: transfer modelleri, 02'deki modeller ve özgün model (SitmaNet)."""
import math

import keras
import numpy as np
from keras import layers, ops

BOYUT = 128
A = keras.applications
TRANSFER = {'ResNet50V2': (A.ResNet50V2, 'tf'), 'DenseNet121': (A.DenseNet121, 'torch'),
            'EfficientNetB0': (A.EfficientNetB0, 'ici'), 'MobileNetV3Large': (A.MobileNetV3Large, 'ici'),
            'Xception': (A.Xception, 'tf'), 'ConvNeXtTiny': (A.ConvNeXtTiny, 'ici'),
            'InceptionV3': (A.InceptionV3, 'tf')}


def bas(x, dropout):
    x = layers.GlobalAveragePooling2D()(x) if len(x.shape) == 4 else x
    x = layers.Dropout(dropout)(x)
    return layers.Dense(2, activation='softmax', dtype='float32', name='cikis')(x)


def transfer_kur(ad):
    def kur(hp):
        sinif, on = TRANSFER[ad]
        i = keras.Input((BOYUT, BOYUT, 3))
        if on == 'tf':
            x = layers.Rescaling(1 / 127.5, offset=-1, name='onisleme')(i)
        elif on == 'torch':
            x = layers.Normalization(mean=[123.675, 116.28, 103.53],
                                     variance=[58.395 ** 2, 57.12 ** 2, 57.375 ** 2], name='onisleme')(i)
        else:
            x = i
        omurga = sinif(include_top=False, weights='imagenet', input_shape=(BOYUT, BOYUT, 3))
        omurga.trainable = False
        return keras.Model(i, bas(omurga(x, training=False), hp.get('dropout') or 0.3), name=ad), omurga
    return kur


def cnn_basit(hp):
    i = keras.Input((BOYUT, BOYUT, 3))
    x = layers.Rescaling(1 / 255.)(i)
    for f in [32, 64, 128, 256]:
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding='same', use_bias=False)(x)
            x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.MaxPooling2D()(x)
    return keras.Model(i, bas(x, hp.get('dropout') or 0.4), name='CNN_Basit')


def cnn_artik(hp):
    i = keras.Input((BOYUT, BOYUT, 3))
    x = layers.Rescaling(1 / 255.)(i)
    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(x)
    x = layers.ReLU()(layers.BatchNormalization()(x))
    for f, adim in [(32, 1), (64, 2), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1)]:
        k = x
        x = layers.Conv2D(f, 3, strides=adim, padding='same', use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.BatchNormalization()(layers.Conv2D(f, 3, padding='same', use_bias=False)(x))
        if adim != 1 or k.shape[-1] != f:
            k = layers.BatchNormalization()(layers.Conv2D(f, 1, strides=adim, use_bias=False)(k))
        x = layers.ReLU()(layers.Add()([x, k]))
    return keras.Model(i, bas(x, hp.get('dropout') or 0.4), name='CNN_Artik')


@keras.saving.register_keras_serializable(package='sitmanet')
class KonumGomme(layers.Layer):
    """Öğrenilebilir konum bilgisi (02'deki tanımla aynı)."""
    def __init__(self, n, d, **kw):
        super().__init__(**kw); self.n, self.d = n, d

    def build(self, input_shape):
        self.pos = self.add_weight(shape=(1, self.n, self.d), name='pos',
                                   initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return x + ops.cast(self.pos, x.dtype)

    def get_config(self):
        return {**super().get_config(), 'n': self.n, 'd': self.d}


def vit_kucuk(hp, parca=16, d=128, katman=6, kafa=4, mlp=256):
    i = keras.Input((BOYUT, BOYUT, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(i)
    x = layers.Conv2D(d, parca, strides=parca, name='parca_gomme')(x)
    n = (BOYUT // parca) ** 2
    x = KonumGomme(n, d, name='konum')(layers.Reshape((n, d))(x))
    for k in range(katman):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(kafa, d // kafa, dropout=0.1, name=f'dikkat_{k}')(h, h)
        x = layers.Add()([x, h])
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dropout(0.1)(layers.Dense(mlp, activation='gelu')(h))
        h = layers.Dropout(0.1)(layers.Dense(d)(h))
        x = layers.Add()([x, h])
    x = layers.GlobalAveragePooling1D()(layers.LayerNormalization(epsilon=1e-6)(x))
    return keras.Model(i, bas(x, hp.get('dropout') or 0.2), name='ViT_Kucuk')


# ==================================================================== ÖZGÜN MODEL: SitmaNet
# Veri setinin özelliği -> bileşen:
#  1) Parazit mor/mavi boyanır, boya yoğunluğu preparata göre değişir -> BoyaAyirma
#  2) Halka evresi küçük, olgun evreler büyüktür                      -> çok ölçekli genişletilmiş dallar
#  3) Parazit hücrenin küçük bir kısmını kaplar, arka plan siyahtır   -> HucreOdakliHavuz
def hucre_maskesi(x):
    """Hücre pikselleri = 1. Kenar 2 piksel aşındırılır: yeniden boyutlandırma siyah arka planı kenarla karıştırır ve
    oluşan koyu pikseller optik yoğunlukta aykırı değer üretip normalizasyonu bozar."""
    m = ops.cast(ops.sum(x, -1, keepdims=True) > 30., 'float32')
    return 1. - ops.max_pool(1. - m, 5, 1, padding='same')


@keras.saving.register_keras_serializable(package='sitmanet')
class BoyaAyirma(layers.Layer):
    """RGB -> optik yoğunluk -> öğrenilebilir boya ayrıştırma -> yalnızca hücre pikselleriyle normalizasyon.

    Çıkış: [boya kanalları (3) + ölçeklenmiş RGB (3)] ve hücre maskesi. Matris, mavi/mor ve pembe boya için
    yaklaşık yön vektörlerinin tersiyle başlatılır ve eğitimle güncellenir.
    """
    def __init__(self, **kw):
        kw['dtype'] = 'float32'
        super().__init__(**kw)

    def build(self, input_shape):
        v = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
        v = np.vstack([v, np.cross(v[0], v[1])])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        self.M = self.add_weight(shape=(3, 3), name='boya_matrisi',
                                 initializer=keras.initializers.Constant(np.linalg.inv(v)))

    def call(self, x):
        x = ops.cast(x, 'float32')
        maske = hucre_maskesi(x)
        od = -ops.log((x + 1.) / 256.) * maske
        b = ops.matmul(od, self.M)
        n = ops.sum(maske, (1, 2), keepdims=True) + 1.
        ort = ops.sum(b * maske, (1, 2), keepdims=True) / n
        std = ops.sqrt(ops.sum(ops.square(b - ort) * maske, (1, 2), keepdims=True) / n + 1e-4)
        return ops.concatenate([(b - ort) / std * maske, x / 255.], -1), maske

    def compute_output_shape(self, s):
        return (*s[:-1], 6), (*s[:-1], 1)


@keras.saving.register_keras_serializable(package='sitmanet')
class HucreMaskesi(layers.Layer):
    """BoyaAyirma çıkarıldığında maskeyi tek başına üretir; böylece ablasyonda yalnızca bir bileşen değişir."""
    def call(self, x):
        return ops.cast(hucre_maskesi(ops.cast(x, 'float32')), self.compute_dtype)

    def compute_output_shape(self, s):
        return (*s[:-1], 1)


@keras.saving.register_keras_serializable(package='sitmanet')
class HucreOdakliHavuz(layers.Layer):
    """Hücre içi ortalama + en yüksek yanıtlı %oran konumun ortalaması. Küçük parazit sinyali GAP'te seyrelmez."""
    def __init__(self, oran=0.08, **kw):
        kw['dtype'] = 'float32'
        super().__init__(**kw); self.oran = oran

    def call(self, girdiler):
        x, m = girdiler
        h, w, c = x.shape[1:]
        m = ops.average_pool(m, m.shape[1] // h, m.shape[1] // h)
        x, m = ops.reshape(x, (-1, h * w, c)), ops.reshape(m, (-1, h * w, 1))
        ort = ops.sum(x * m, 1) / (ops.sum(m, 1) + 1e-3)
        ic = ops.where(m > 0.25, x, -1e4)
        k = max(1, math.ceil(self.oran * h * w))
        ust = ops.top_k(ops.transpose(ic, (0, 2, 1)), k)[0]
        gecerli = ops.cast(ust > -1e3, 'float32')
        ust = ops.sum(ust * gecerli, -1) / (ops.sum(gecerli, -1) + 1e-3)
        return ops.concatenate([ort, ust], -1)

    def compute_output_shape(self, s):
        return (s[0][0], 2 * s[0][-1])

    def get_config(self):
        return {**super().get_config(), 'oran': self.oran}


def _olcek_blok(x, f, cok_olcek, ad):
    k = x if x.shape[-1] == f else layers.BatchNormalization()(layers.Conv2D(f, 1, use_bias=False)(x))
    if cok_olcek:      # aynı çözünürlükte üç görüş alanı: halka evresi -> olgun parazit
        x = layers.Concatenate(name=ad + '_olcekler')(
            [layers.DepthwiseConv2D(3, padding='same', dilation_rate=d, use_bias=False, name=f'{ad}_d{d}')(x)
             for d in (1, 2, 3)])
    else:
        x = layers.DepthwiseConv2D(3, padding='same', use_bias=False, name=ad + '_d1')(x)
    x = layers.Activation('gelu')(layers.BatchNormalization()(x))
    x = layers.BatchNormalization()(layers.Conv2D(f, 1, use_bias=False)(x))
    return layers.Activation('gelu', name=ad)(layers.Add()([x, k]))


def sitmanet_kur(boya=True, cok_olcek=True, odak_havuz=True, ad='SitmaNet'):
    """Üç bayrak, üç özgün bileşeni ayrı ayrı açıp kapatır (sürümler ve ablasyonlar)."""
    def kur(hp):
        g = hp.get('genislik', 1.0)
        i = keras.Input((BOYUT, BOYUT, 3))
        if boya:
            x, maske = BoyaAyirma(name='boya_ayirma')(i)
        else:
            x, maske = layers.Rescaling(1 / 255., name='olcekleme')(i), HucreMaskesi(name='hucre_maskesi')(i)
        x = layers.Conv2D(int(32 * g), 3, padding='same', use_bias=False)(x)
        x = layers.MaxPooling2D()(layers.Activation('gelu')(layers.BatchNormalization()(x)))
        for a, f in enumerate([48, 96, 160], 1):
            for b in (1, 2):
                x = _olcek_blok(x, int(f * g), cok_olcek, f'a{a}_b{b}')
            if a < 3:
                x = layers.MaxPooling2D()(x)
        if odak_havuz:
            x = HucreOdakliHavuz(hp.get('odak_oran', 0.08), name='havuz')([x, maske])
        else:
            x = layers.GlobalAveragePooling2D(name='havuz')(x)
        d = hp.get('dropout') or 0.3
        x = layers.Dense(64, activation='gelu', name='ara')(layers.Dropout(d)(x))
        return keras.Model(i, bas(x, d), name=ad)
    return kur


# Tasarım süreci kaydı: her sürüm bir öncekine tek bileşen ekler
SURUMLER = {'SitmaNet_v1': dict(boya=False, cok_olcek=False, odak_havuz=False),
            'SitmaNet_v2': dict(boya=True, cok_olcek=False, odak_havuz=False),
            'SitmaNet_v3': dict(boya=True, cok_olcek=True, odak_havuz=False),
            'SitmaNet_v4': dict(boya=True, cok_olcek=True, odak_havuz=True)}
# Ablasyon: her birinde tam modelden yalnızca bir bileşen değişir
ABLASYONLAR = {'Abl_boyasiz': dict(boya=False), 'Abl_tek_olcek': dict(cok_olcek=False),
               'Abl_GAP': dict(odak_havuz=False)}


def kurucu(ad):
    """Model adından (kurucu, transfer mi, aile)"""
    ad = ad.removesuffix('_opt')
    if ad in TRANSFER:
        return transfer_kur(ad), True, 'Transfer öğrenme'
    if ad in SURUMLER:
        return sitmanet_kur(**SURUMLER[ad], ad=ad), False, 'Özgün'
    if ad in ABLASYONLAR:
        return sitmanet_kur(**ABLASYONLAR[ad], ad=ad), False, 'Özgün (ablasyon)'
    return {'SitmaNet': (sitmanet_kur(), False, 'Özgün'), 'CNN_Basit': (cnn_basit, False, 'Sıfırdan CNN'),
            'CNN_Artik': (cnn_artik, False, 'Sıfırdan CNN'),
            'ViT_Kucuk': (vit_kucuk, False, 'Dikkat tabanlı (ViT)')}[ad]
