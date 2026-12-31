"""Grad-CAM, Integrated Gradients, attention rollout ve açıklama güvenilirliği testleri."""
import keras
import numpy as np
import tensorflow as tf
from PIL import Image
from scipy.stats import spearmanr


def _havuz_girdisi(model):
    for k in model.layers:
        if k.name == 'havuz' or isinstance(k, keras.layers.GlobalAveragePooling2D):
            g = k.input
            return g[0] if isinstance(g, (list, tuple)) else g
    raise ValueError('Son evrişim haritası bulunamadı')


def _olcekle(h, n):
    h = np.asarray(Image.fromarray(h.astype(np.float32)).resize((n, n), Image.BILINEAR))
    return h / (h.max() + 1e-8)


def _log_oran(p, sinif):
    # softmax doygunluğunda gradyan sıfıra gitmesin diye log-olasılık oranı kullanılır
    p = tf.clip_by_value(tf.cast(p, tf.float32), 1e-7, 1.)
    return tf.math.log(p[:, sinif]) - tf.math.log(p[:, 1 - sinif])


def gradcam(model, im, sinif):
    ara = keras.Model(model.inputs, [_havuz_girdisi(model), model.output])
    with tf.GradientTape() as t:
        f, p = ara(tf.constant(im[None], tf.float32), training=False)
        s = _log_oran(p, sinif)
    g = tf.cast(t.gradient(s, f), tf.float32)
    h = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, (1, 2), keepdims=True) * tf.cast(f, tf.float32), -1))[0].numpy()
    return _olcekle(h, im.shape[0])


def integrated_gradients(model, im, sinif, adim=32):
    """Taban: hücre pikselleri kendi ortalama rengine boyanmış görüntü ("paraziti olmayan hücre")."""
    x = im.astype(np.float32)
    m = x.sum(-1) > 30
    taban = np.where(m[..., None], x[m].mean(0) if m.any() else 0, x).astype(np.float32)
    a = (np.arange(adim) + 0.5) / adim
    g = []
    for i in range(0, adim, 16):
        yol = tf.constant(taban + a[i:i + 16, None, None, None].astype(np.float32) * (x - taban))
        with tf.GradientTape() as t:
            t.watch(yol)
            s = _log_oran(model(yol, training=False), sinif)
        g.append(t.gradient(s, yol).numpy())
    h = np.abs((x - taban) * np.concatenate(g).mean(0)).sum(-1)
    b = Image.fromarray(h.astype(np.float32))
    h = np.asarray(b.resize((32, 32), Image.BOX))           # piksel gürültüsünü azaltır
    return _olcekle(h, im.shape[0])


def attention_rollout(model, im):
    """ViT için: katman dikkatlerini artık bağlantıyla çarpıp ortalama havuza taşır."""
    kat = [k for k in model.layers if isinstance(k, keras.layers.MultiHeadAttention)]
    gir = [k.input[0] if isinstance(k.input, (list, tuple)) else k.input for k in kat]
    hs = keras.Model(model.inputs, gir)(tf.constant(im[None], tf.float32), training=False)
    hs = hs if isinstance(hs, (list, tuple)) else [hs]
    R = None
    for k, h in zip(kat, hs):
        a = k(h, h, return_attention_scores=True, training=False)[1]
        a = np.asarray(a, np.float32)[0].mean(0) + np.eye(a.shape[-1])
        a /= a.sum(-1, keepdims=True)
        R = a if R is None else a @ R
    n = int(np.sqrt(R.shape[0]))
    h = R.mean(0).reshape(n, n)
    return _olcekle(h - h.min(), im.shape[0])


def rastgele_model(model, tohum=0):
    """Aynı mimari, bütün eğitilebilir ağırlıkları rastgele karıştırılmış."""
    y = keras.models.clone_model(model)
    r = np.random.default_rng(tohum)
    egitilen = {id(w) for w in model.weights if 'boya_matrisi' not in w.path and
                not any(s in w.path for s in ('mean', 'variance', 'moving'))}
    y.set_weights([r.permutation(np.asarray(w).ravel()).reshape(w.shape) if id(w) in egitilen else np.asarray(w)
                   for w in model.weights])
    return y


def harita_benzerligi(a, b, im):
    """Spearman sıra korelasyonu, yalnızca hücre içinde. Siyah arka plan iki haritada da sıfıra yakın olduğu
    için hesaba katılırsa benzerliği yapay olarak yükseltir."""
    k = lambda h: np.asarray(Image.fromarray(h.astype(np.float32)).resize((32, 32), Image.BOX)).ravel()
    ic = k((im.sum(-1) > 30).astype(np.float32)) > 0.99
    x, y = k(a)[ic], k(b)[ic]
    return 0.0 if len(x) < 3 or x.std() < 1e-8 or y.std() < 1e-8 else float(spearmanr(x, y)[0])


def silme_egrisi(model, im, harita, sinif, adim=10, rastgele=None):
    """En önemli hücre bölgeleri (8x8 blok) adım adım hücrenin medyan rengiyle silinir; doğru sınıf olasılığı döner."""
    b, n = 8, im.shape[0]
    maske = im.sum(-1) > 30
    puan = np.asarray(Image.fromarray(harita.astype(np.float32)).resize((n // b, n // b), Image.BOX)).ravel()
    ic = np.flatnonzero(maske.reshape(n // b, b, n // b, b).mean((1, 3)).ravel() > 0.5)
    sira = ic[np.argsort(-puan[ic])] if rastgele is None else np.random.default_rng(rastgele).permutation(ic)
    renk = np.median(im[maske], axis=0)
    goruntuler = []
    for k in range(adim + 1):
        x = im.astype(np.float32).copy()
        for j in sira[:round(len(sira) * k / adim)]:
            r, c = divmod(j, n // b)
            x[r * b:(r + 1) * b, c * b:(c + 1) * b] = renk
        goruntuler.append(np.where(maske[..., None], x, im))
    return np.asarray(model(np.stack(goruntuler).astype(np.float32), training=False))[:, sinif]


def hucre_ici_pay(harita, im):
    """Isı haritası ağırlığının hücre içine düşen oranı (arka plan/kenar izine bakılıyor mu?)."""
    return float((harita * (im.sum(-1) > 30)).sum() / (harita.sum() + 1e-8))
