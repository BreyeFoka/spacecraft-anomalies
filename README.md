# Spotting trouble in spacecraft telemetry

[![test](https://github.com/BreyeFoka/spacecraft-anomalies/actions/workflows/test.yml/badge.svg)](https://github.com/BreyeFoka/spacecraft-anomalies/actions/workflows/test.yml)

A spacecraft sends back thousands of sensor readings, far more than people can watch. This project trains a small LSTM on how each channel normally behaves, then flags the moments when reality stops matching its predictions. It uses real telemetry from NASA's SMAP satellite and the Curiosity rover, with anomalies labelled by experts at JPL.

It finds 65% of the labelled anomalies, and 79% to 84% of its alarms are right. That is clearly better than two simple detectors, and not as good as JPL's own model.

![One channel, its prediction and the alarm](docs/A-7.png)

## Data

82 labelled channels from Hundman et al. (2018): 55 from SMAP and 27 from Curiosity, with 105 anomalies. The training part of each channel is normal behaviour, the test part contains the anomalies.

JPL's original download link no longer works, so the code uses a Hugging Face copy of the archive. The length of every channel matches JPL's own label file.

## Method

1. One LSTM per channel (two layers of 80 units) predicts the next value from everything before it, including the commands sent to the spacecraft.
2. The prediction errors are smoothed.
3. There is no fixed alarm level. In each window, the threshold is the one that cleans up the errors most while flagging the fewest points. Alarms that barely stand out from normal errors are dropped.

Steps 2 and 3 are my own implementation of JPL's method. For step 1 I changed the training. JPL feeds a separate 250-step window for every prediction. I run the network over long chunks and score every step after a 250-step warm-up, which shares most of the work and makes it practical on a laptop CPU.

## Results

An anomaly counts as found if an alarm overlaps it anywhere. An alarm that touches no anomaly is a false alarm. All rows use the same alarm rules, except "Out of range", which has its own.

| Detector | Found | Missed | False alarms | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Out of the training range | 46 | 59 | 17 | 73% | 44% | 0.55 |
| Next value = current value | 46 | 59 | 5 | 90% | 44% | 0.59 |
| My LSTM, run 1 | 68 | 37 | 13 | 84% | 65% | 0.73 |
| My LSTM, run 2 | 68 | 37 | 18 | 79% | 65% | 0.71 |
| My LSTM, run 3 | 68 | 37 | 17 | 80% | 65% | 0.72 |
| JPL's 2018 predictions | 86 | 19 | 13 | 87% | 82% | 0.84 |

- The three runs differ only in their random seed, and the score hardly moves.
- JPL's row uses the predictions they published, with my alarm code. So the gap to my model comes from the predictions and not from the alarms. I have not found out why theirs are better. My different way of training is the first thing I would check.
- Curiosity is harder than SMAP for every LSTM here: my runs find about half of its anomalies, against about three quarters for SMAP.

## How I know the alarm code is right

JPL also published the log of their 2018 run. On their predictions, my code gives the same counts for 76 of the 82 channels. In total I get 86 found and 13 false alarms, they got 84 and 11. One of the six differences is a channel their code treats as a special case. I have not explained the other five.

The tests also check that a prediction never uses the value it is predicting, or anything after it.

## Limits

- One overlapping point is enough to count as found, which is generous.
- Many of these anomalies are easy to see by eye, and this dataset has been criticised for that. A good score here doesn't mean the detector is ready for a real mission.
- One channel, P-2, is listed twice in JPL's labels. I kept it twice, as they did.

## What is where

| File | What it does |
|---|---|
| `telemetry/data.py` | Downloads telemetry, labels and JPL's predictions |
| `telemetry/model.py` | The LSTM and how it is trained |
| `telemetry/detect.py` | From prediction errors to alarms, and the scoring |
| `telemetry/evaluate.py` | All detectors on the same labels |
| `docs/` | Results as CSV, per channel and in total |

## Run it

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest
    python -m telemetry.train --seed 0
    python -m telemetry.evaluate
    python -m telemetry.plots A-7

The first run downloads about 180 MB. Training all channels takes around 15 minutes on a laptop CPU.

## Reference

- Hundman et al. (2018), Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding
