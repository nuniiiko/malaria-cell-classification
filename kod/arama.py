"""Optuna ile hiperparametre araması: 20 deneme, tabakalı eğitim alt kümesi, kısa epoch bütçesi, budama."""
import json
import os
import pickle

import keras
import optuna
import pandas as pd
from sklearn.model_selection import train_test_split

import ortak as o
import modeller as m


class Budama(keras.callbacks.Callback):
    """Doğrulama F1'ini Optuna'ya bildirir. Adım sayacı evreler arasında devam eder."""
    def __init__(self, deneme):
        super().__init__(); self.d, self.adim = deneme, 0

    def on_epoch_end(self, epoch, logs=None):
        self.d.report(float(logs['val_f1']), self.adim); self.adim += 1
        if self.d.should_prune():
            raise optuna.TrialPruned()


def uzay(t, transfer, ozgun):
    hp = dict(lr=t.suggest_float('lr', 1e-4, 3e-3, log=True), wd=t.suggest_float('wd', 1e-5, 1e-2, log=True),
              dropout=t.suggest_float('dropout', 0.1, 0.5), ls=t.suggest_float('ls', 0.0, 0.1))
    if transfer:
        hp.update(lr2=t.suggest_float('lr2', 1e-5, 3e-4, log=True),
                  ince_oran=t.suggest_categorical('ince_oran', [0.15, 0.30, 0.50]))
    elif ozgun:
        hp.update(genislik=t.suggest_categorical('genislik', [0.75, 1.0, 1.25]),
                  odak_oran=t.suggest_categorical('odak_oran', [0.04, 0.08, 0.16]))
    return hp


def ara(ad, veri, n=20, alt_oran=0.15):
    """En iyi hiperparametreleri döndürür. Her denemeden sonra kaydeder; kesilirse kaldığı yerden sürer."""
    n = 2 if o.HIZLI else n
    kur, transfer, _ = m.kurucu(ad)
    ozgun = ad == 'SitmaNet'
    yol = os.path.join(o.LOG, f'arama_{ad}.pkl')
    if os.path.exists(yol):
        with open(yol, 'rb') as f:
            calisma = pickle.load(f)
    else:
        calisma = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=o.SEED),
                                      pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2))
        # ilk deneme varsayılan ayardır: arama en azından başlangıç noktasını görür
        ilk = dict(lr=1e-3, wd=1e-4, dropout=0.3, ls=0.05)
        ilk.update(dict(lr2=1e-4, ince_oran=0.30) if transfer else dict(genislik=1.0, odak_oran=0.08) if ozgun else {})
        calisma.enqueue_trial(ilk)
    X, y, h = veri['train']
    if not o.HIZLI:
        i, _ = train_test_split(range(len(y)), train_size=alt_oran, stratify=y, random_state=o.SEED)
        alt = {**veri, 'train': (X[i], y[i], h[i])}
    else:
        alt = veri

    def amac(t):
        ep = ((2, 2), (3, 3)) if transfer else (6, 6)
        _, g, _ = o.egit_model(kur, transfer, alt, uzay(t, transfer, ozgun), o.SEED, ep, ek=[Budama(t)])
        return float(g.val_f1.max())

    biten = [t for t in calisma.trials if t.state.is_finished()]
    for _ in range(len(biten), n):
        calisma.optimize(amac, n_trials=1)
        with open(yol + '.tmp', 'wb') as f:
            pickle.dump(calisma, f)
        os.replace(yol + '.tmp', yol)
        calisma.trials_dataframe().to_csv(os.path.join(o.LOG, f'arama_{ad}.csv'), index=False)
    print(f'{ad}: {len(calisma.trials)} deneme, en iyi (alt küme) val macro F1 = {calisma.best_value:.4f}',
          calisma.best_params)
    json.dump(calisma.best_params, open(os.path.join(o.LOG, f'en_iyi_{ad}.json'), 'w'), indent=2)
    return calisma.best_params
