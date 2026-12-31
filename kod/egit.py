"""Tek modeli komut satırından eğitir; geçmiş, model ve results.csv satırı PROJE_DIR altına yazılır.

Kullanım:
    python kod/egit.py EfficientNetB0 --tohum 42           # varsayılan ayarlar
    python kod/egit.py SitmaNet --ara                      # önce 20 denemelik Optuna araması, sonra eğitim
Önce veri_hazirlama.py çalıştırılmış olmalıdır. HIZLI=1 yalnızca kurulum sınaması içindir."""
import argparse

import arama
import modeller
import ortak as o

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument('model', choices=[*modeller.TRANSFER, 'CNN_Basit', 'CNN_Artik', 'ViT_Kucuk', 'SitmaNet', *modeller.ABLASYONLAR])
a.add_argument('--tohum', type=int, default=o.SEED)
a.add_argument('--ara', action='store_true', help='eğitimden önce hiperparametre araması yapar')
s = a.parse_args()
veri = o.veri_yukle()
hp = arama.ara(s.model, veri) if s.ara else None
kur, transfer, aile = modeller.kurucu(s.model)
o.deney(s.model + ('_opt' if s.ara else ''), aile, kur, transfer, veri, hp, s.tohum)
