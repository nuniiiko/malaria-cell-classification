"""Tek görüntü için tahmin. Kullanım:  python predict.py hucre.png [--model en_iyi_model]
Eğitim verisi gerekmez, CPU üzerinde çalışır. Klinik karar aracı değildir."""
import argparse
import json
import os
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')


def main():
    kok = os.path.dirname(os.path.abspath(__file__))
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('goruntu')
    a.add_argument('--model', default=os.path.join(kok, 'en_iyi_model'), help='bilgi.json ve .keras dosyalarının klasörü')
    s = a.parse_args()
    if not os.path.isfile(s.goruntu):
        sys.exit(f'Görüntü bulunamadı: {s.goruntu}')

    import keras
    import numpy as np
    from PIL import Image
    import modeller  # noqa: F401  (özel katmanları kaydeder)

    bilgi = json.load(open(os.path.join(s.model, 'bilgi.json'), encoding='utf-8'))
    n = bilgi['giris_boyutu']
    with Image.open(s.goruntu) as im:
        im = im.convert('RGB')
        k = max(im.size)
        kare = Image.new('RGB', (k, k), (0, 0, 0))
        kare.paste(im, ((k - im.width) // 2, (k - im.height) // 2))
        x = np.asarray(kare.resize((n, n), Image.BILINEAR), np.float32)[None]
    p = [float(np.asarray(keras.models.load_model(os.path.join(s.model, d), compile=False)(x, training=False))[0, 1])
         for d in bilgi['uyeler']]
    b = bilgi['birlestirme']
    if b['yontem'] == 'tek':
        q = p[0]
    elif b['yontem'] in ('ortalama', 'agirlikli'):
        q = sum(w * v for w, v in zip(b['agirliklar'], p))
    else:
        z = [np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))) for v in p]
        q = float(1 / (1 + np.exp(-(b['sabit'] + sum(w * v for w, v in zip(b['agirliklar'], z))))))
    esik = bilgi['esik']
    print(f"Tahmin: {bilgi['siniflar'][int(q >= esik)]}  (karar eşiği {esik:.2f})")
    print(f"  {bilgi['siniflar'][0]}: {1 - q:.4f}")
    print(f"  {bilgi['siniflar'][1]}: {q:.4f}")


if __name__ == '__main__':
    main()
