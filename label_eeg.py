"""Split one recording into labeled 1-second windows and print the shapes."""
import os

import mne
import numpy as np

# folder with the chb01 .edf files (set CHB01_DIR if yours is somewhere else)
DATA_DIR = os.path.expanduser(
    os.environ.get("CHB01_DIR", "~/physionet.org/files/chbmit/1.0.0/chb01")
)
path = os.path.join(DATA_DIR, "chb01_03.edf")
raw = mne.io.read_raw_edf(path, preload=True)
print("loaded")
fs = int(raw.info["sfreq"])
data = raw.get_data()  # channels x samples

# seizure start/end in seconds, copy from chb01-summary.txt
SZ_START, SZ_END = 2996, 3036

n_windows = data.shape[1] // fs
X = np.stack([data[:, i*fs:(i+1)*fs] for i in range(n_windows)])
y = np.array([1 if SZ_START <= i < SZ_END else 0 for i in range(n_windows)])

print("X shape:", X.shape)  # windows x channels x samples
print("seizure windows:", y.sum(), "of", len(y))