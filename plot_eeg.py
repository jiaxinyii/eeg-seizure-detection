"""Plot 6 EEG channels around the seizure in chb01_03."""
import os

import mne
import matplotlib.pyplot as plt

# folder with the chb01 .edf files (set CHB01_DIR if yours is somewhere else)
DATA_DIR = os.path.expanduser(
    os.environ.get("CHB01_DIR", "~/physionet.org/files/chbmit/1.0.0/chb01")
)
raw = mne.io.read_raw_edf(os.path.join(DATA_DIR, "chb01_03.edf"), preload=True)
print(raw.info)
print(raw.ch_names)

# chb01_03 has a seizure around 2996-3036s 
start, stop = 2980, 3050
fs = int(raw.info["sfreq"])
data, times = raw[:6, start*fs:stop*fs]

fig, ax = plt.subplots(6, 1, sharex=True, figsize=(12, 8))
for i in range(6):
    ax[i].plot(times, data[i])
    ax[i].set_ylabel(raw.ch_names[i], rotation=0, labelpad=30)
ax[-1].set_xlabel("seconds")
plt.show()