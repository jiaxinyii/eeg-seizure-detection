# EEG seizure early warning (work in progress)

Small seizure signs, like facial twitches or blinking, are easy to miss. My goal is a wearable that watches brain activity, warns before a seizure and alerts family members.

This repo is the first step. Right now it **detects** seizure activity while it is happening in recorded EEG. It does not predict seizures yet, it doesn't run in real time, and it is not a medical device.

## Data

[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/) on PhysioNet. So far I use one patient (chb01):

| Recording | Used for | Seizure (seconds into file) |
|---|---|---|
| chb01_03 | training | 2996 to 3036 |
| chb01_04 | testing | 1467 to 1494 |

The data is not included in this repo.

## Approach

1. Cut each recording into 1-second windows.
2. For each channel, compute the power in 5 frequency bands (0.5-4, 4-8, 8-13, 13-30, 30-50 Hz) with Welch's method, then take the log.
3. Train logistic regression with balanced class weights, since seizure seconds are very rare.
4. Optional smoothing: only raise an alarm after 3 flagged seconds in a row.

## Current results

Raw model (before smoothing), on the one-hour test recording chb01_04:

| Metric (seizure class) | Value |
|---|---|
| Recall | 1.00 (all 27 seizure seconds flagged) |
| Precision | 0.23 |

So it catches the seizure, but about 3 out of 4 flagged seconds are false alarms (roughly 90 seconds in that hour). Overall accuracy is 98%, which is misleading here: always guessing "no seizure" would score about 99%.

`features.py` also prints the results after smoothing. Smoothing is meant to cut false alarms, at the cost of at least 2 seconds of delay.

These numbers come from one patient, one training seizure and one test seizure, so they say very little about how well this would work in general.

## How to run

```bash
python3 -m pip install -r requirements.txt

# download the two recordings used here
mkdir -p ~/physionet.org/files/chbmit/1.0.0/chb01
cd ~/physionet.org/files/chbmit/1.0.0/chb01
curl -L -O https://physionet.org/files/chbmit/1.0.0/chb01/chb01_03.edf
curl -L -O https://physionet.org/files/chbmit/1.0.0/chb01/chb01_04.edf
cd -   # back to the repo

python3 features.py
```

If your data is somewhere else, set `CHB01_DIR` to that folder:

```bash
CHB01_DIR=/path/to/chb01 python3 features.py
```

- `features.py`: trains and tests the baseline
- `label_eeg.py`: splits a recording into labeled windows
- `plot_eeg.py`: plots 6 channels around a seizure

## Roadmap

- [ ] Report smoothing results and compare 3 vs 5 seconds in a row
- [ ] Test on more recordings and more patients
- [ ] Measure false alarms per hour
- [ ] Better features and models
- [ ] Move from detection to prediction (flag the time *before* a seizure)
- [ ] Run in real time, then on a wearable with family alerts
- [ ] Track sleep and medication alongside seizure data

## Data credit

John Guttag, CHB-MIT Scalp EEG Database, PhysioNet (2010), https://doi.org/10.13026/C2K01R. Ali Shoeb, "Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment", PhD thesis, MIT, 2009.
