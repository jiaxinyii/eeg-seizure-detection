"""Baseline seizure detector on CHB-MIT patient chb01.

Cuts the EEG into 1-second windows, computes the power in 5 frequency bands
for every channel, and trains logistic regression on one recording
(chb01_03), then tests it on another (chb01_04).
"""
import os

import mne, numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# folder with the chb01 .edf files (set CHB01_DIR if yours is somewhere else)
DATA_DIR = os.path.expanduser(
    os.environ.get("CHB01_DIR", "~/physionet.org/files/chbmit/1.0.0/chb01")
)

# frequency bands in Hz: delta, theta, alpha, beta, low gamma
BANDS = [(0.5,4),(4,8),(8,13),(13,30),(30,50)]

def load(name, sz_start, sz_end):
    """Return (features, labels), one row per second of the recording.

    sz_start and sz_end are the seizure times in seconds, from
    chb01-summary.txt. Seconds inside the seizure are labeled 1.
    """
    raw = mne.io.read_raw_edf(os.path.join(DATA_DIR, name), preload=True, verbose=False)
    fs = int(raw.info["sfreq"])
    data = raw.get_data()
    n = data.shape[1] // fs
    feats = []
    for i in range(n):
        w = data[:, i*fs:(i+1)*fs]
        # log of the average power in each band, per channel
        f, p = welch(w, fs=fs, nperseg=fs)
        row = [np.log(p[:, (f>=lo)&(f<hi)].mean(axis=1) + 1e-20) for lo, hi in BANDS]
        feats.append(np.concatenate(row))
    y = np.array([1 if sz_start <= i < sz_end else 0 for i in range(n)])
    return np.array(feats), y

Xtr, ytr = load("chb01_03.edf", 2996, 3036)
Xte, yte = load("chb01_04.edf", 1467, 1494)

# scale using the training recording only, so nothing leaks from the test one
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
clf = LogisticRegression(class_weight="balanced", max_iter=2000)
clf.fit((Xtr-mu)/sd, ytr)
pred = clf.predict((Xte-mu)/sd)
print(classification_report(yte, pred, zero_division=0))

# smooth: alarm only if 3 consecutive seconds are flagged
k = 3
smooth = np.array([
    1 if pred[max(0, i-k+1):i+1].sum() == k else 0
    for i in range(len(pred))
])
print("After smoothing:")
print(classification_report(yte, smooth, zero_division=0))
print("false alarm seconds:", ((smooth == 1) & (yte == 0)).sum())