# Bearing Fault Detection from Vibration Signals with a 1D CNN

<a href="https://colab.research.google.com/github/aanandajith275-byte/bearing-fault-cnn/blob/main/bearing_fault_cnn.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Rolling-element bearings are one of the most common causes of motor and machine breakdowns. Before a bearing fails, its vibration changes: a crack on the ball or a race produces a sharp impact every time it is rolled over.

This project trains a small **1D convolutional neural network (CNN)** to read 0.17 seconds of raw vibration and say:
- whether the bearing is healthy;
- if not, **where** it is damaged (ball, inner race or outer race) and **how badly** (fault size).

It also compares the CNN with the classical approach: features computed by hand, fed to a random forest.

The model is not the interesting part. The interesting part is **testing it the way a plant would actually use it**:
- on a motor load it has never seen;
- with a noisy sensor;
- on a crack size that was never in the training data.

<p align="center"><img src="figures/01_signals.png" width="90%"></p>

## Results

> The figures and numbers in this section are produced by running [`bearing_fault_cnn.ipynb`](bearing_fault_cnn.ipynb) in Colab.

| Experiment | Random forest on hand-made features | 1D CNN | 1D CNN + noise augmentation |
|---|---|---|---|
| Clean data, time split (10 classes) | *after run* | *after run* | – |
| Clean data, motor load never seen (10 classes) | *after run* | *after run* | – |
| Test signals with noise at 0 dB SNR | *after run* | *after run* | *after run* |
| Fault size never seen (4 fault types) | *after run* | *after run* | *after run* |

---

## 1. The data

The data is the **Case Western Reserve University (CWRU) Bearing Data Center** dataset, the most widely used benchmark for this problem:

- **Test rig:** a 2 hp electric motor with an accelerometer on the drive-end bearing housing.
- **Faults:** single-point damage of 0.007", 0.014" and 0.021" diameter, machined into the **ball**, the **inner race** or the **outer race** by spark erosion (EDM).
- **Classes:** together with healthy bearings, that gives 10 conditions.
- **Recordings:** each condition was recorded for about 10 s at four motor loads (0, 1, 2 and 3 hp, 1,797 → 1,730 rpm). That makes 40 recordings.

**One data trap, fixed in [`scripts/prepare_data.py`](scripts/prepare_data.py).** The healthy recordings were sampled at **48 kHz** and the faulty ones at **12 kHz**. If the files are used as they come, a model can learn "healthy" purely from the sampling rate. The healthy signals are therefore low-pass filtered and decimated by 4 to 12 kHz first. After that, every recording is the same 10 s long, which is a good sign the conversion is right.

The cleaned signals are stored in `data/cwru_12k_drive_end.npz` (12 MB), so the notebook runs without downloading anything else.

**Why faults are visible.** In the figure above:
- **Healthy:** the signal looks like noise.
- **Faulty:** you can see repeated sharp **impacts**. Each impact "rings" the bearing housing at its resonance (the hump around 3 kHz in the spectra).
- **Different faults, different rhythms:**
  - An **inner-race** fault rotates with the shaft, so it is hit most often.
  - An **outer-race** fault is fixed and is hit less often.
  - A **ball** fault comes and goes as the ball spins.

## 2. Two approaches

### The classical way: features by hand + random forest

A vibration engineer would compute a few numbers for each window:

| Feature | What it captures |
|---|---|
| **RMS** | overall vibration energy |
| **Peak** and **crest factor** (peak / RMS) | how much the biggest spike stands out |
| **Kurtosis** | how "spiky" the signal is. Gaussian noise has kurtosis 3; impacts push it much higher. It is the textbook bearing-fault indicator. |
| Skewness, shape and impulse factors | other summaries of the waveform's shape |
| Energy in 16 frequency bands | where in the spectrum the energy sits |

A **random forest** (300 decision trees voting) then classifies these 24 numbers.

### The deep-learning way: a 1D CNN on the raw signal

```
input: 2,048 samples (0.17 s, about 5 shaft revolutions)
  → Conv1d 16 filters, width 64, stride 8 → BatchNorm → ReLU → MaxPool    (2048 → 128 steps)
  → Conv1d 32 filters, width 3            → BatchNorm → ReLU → MaxPool    (→ 64)
  → Conv1d 64 filters, width 3            → BatchNorm → ReLU → MaxPool    (→ 32)
  → Conv1d 64 filters, width 3            → BatchNorm → ReLU
  → Global average pooling   (one number per filter: "how much of this pattern is in the window")
  → Dropout 0.3 → Linear → class scores                         about 22,000 parameters
```

**Why it is built like this:**

- **A wide first layer (64 samples = 5.3 ms) with stride 8.** Wide filters can act as band-pass filters that pick out the ringing frequency, and the stride shrinks the sequence 8× straight away. This design follows the "WDCNN" paper (Zhang et al., 2017).
- **Small later filters.** They combine the band signals into patterns, such as "impacts repeating every N ms".
- **Global average pooling.** The network does not care *where* in the window an impact happens, which suits a signal that repeats.
- **Each window is standardised** to zero mean and unit variance. The CNN must use the *shape* of the vibration, not its loudness, because loudness changes with load and sensor mounting.

**Training:** Adam optimiser, cross-entropy loss, batch size 64, 12 epochs with a cosine learning-rate schedule. Every CNN result is the mean of **3 runs** with different random seeds.

**Noise augmentation.** During training, half of every batch gets random white noise at a signal-to-noise ratio between −4 and 10 dB. The network learns that noise is not part of the fault signature.

## 3. The experiments

### Experiment 1: does the way we split the data matter?

All windows come from 40 recordings of about 10 s each, so how they are split into train and test matters. Three designs are compared:

| Design | How it works | Does it leak? |
|---|---|---|
| **Random split** | overlapping windows (stride 512), shuffled 80/20 | yes: a test window can share 75% of its samples with a training window |
| **Time split** | first 70% of every recording trains, last 30% tests, no overlap | no |
| **Unseen load** | train on three motor loads, test on the fourth (4 rounds) | no, and it tests generalisation to a new operating condition |

*Results after the run.* The random forest alone already scores **99.8–100%** in all six designs. Clean CWRU data is nearly "solved", which is why the next two experiments matter.

### Experiment 2: noisy sensors

**Setup.** White noise is added to the test windows at signal-to-noise ratios from 10 dB (noise power is 10% of the signal) down to −6 dB (noise power is 4× the signal).

**What we already know.** With hand-made features, the random forest drops from 100% on clean data to **26–61% at 0 dB** (my check, depending on the motor load). Kurtosis, its best feature, is destroyed by Gaussian noise, because noise pulls kurtosis towards 3.

**What the notebook measures.** Whether a CNN, especially one trained with noise augmentation, holds up better.

<p align="center"><img src="figures/02_noise_robustness.png" width="70%"></p>

### Experiment 3: a fault size the model has never seen

**Setup.**
- **Why:** a plant cannot collect examples of every crack size in advance.
- **Task:** the 4 fault **types** (healthy, ball, inner race, outer race).
- **Training data:** two fault sizes.
- **Test data:** the third size.
- **Metric:** balanced accuracy (the mean recall per class), because healthy windows are fewer.

**What we already know.** The random forest generalises from {0.014", 0.021"} to 0.007". But it **fails completely** on the other two splits (about 38% plain accuracy, my check): it calls almost every inner- and outer-race fault a "ball" fault. A model that has only seen one crack size per place learns that size's signature, not the physics of the fault.

**What the notebook measures.** Whether the CNN does better.

<p align="center"><img src="figures/03_unseen_fault_size.png" width="95%"></p>

### Experiment 4: what the first layer learned

Each first-layer filter is a 64-tap FIR filter, so its frequency response is the FFT of its weights. Comparing those responses with the spectra of the fault signals shows whether the CNN has, on its own, learned to listen to the resonance bands where the impacts ring.

<p align="center"><img src="figures/04_first_layer_filters.png" width="95%"></p>

## 4. Run it

1. Click **Open in Colab** at the top.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*. It takes about 15 minutes. The notebook clones this repository for the data, trains every model, saves `figures/` and `results/results.json`, and downloads `bearing_results.zip`.

To rebuild the data file from the original `.mat` files:

```bash
python scripts/prepare_data.py path/to/Data        # folder layout of github.com/XiongMeijing/CWRU-1
```

## 5. Limitations

- **Lab data.** CWRU faults are artificial (EDM-machined) and the rig is a single, quiet test bench. Real faults grow gradually, and real plants have many vibration sources. Benchmarks with natural faults (for example Paderborn) are harder.
- **Few recordings.** 40 recordings of 10 s each produce thousands of windows, but those windows are not independent. That is exactly why the split design matters (Experiment 1).
- **White noise is a simple model of real noise.** Real plant noise is coloured and contains other machines' harmonics.

## 6. Questions to be ready for

<details><summary><b>Why a 1D CNN and not an image CNN?</b></summary>

The signal is a one-dimensional time series. A 1D convolution slides a filter along time. It is the same idea as an image CNN, with one fewer dimension. (Turning the signal into a spectrogram image and using a 2D CNN also works, but it adds a preprocessing step.)
</details>

<details><summary><b>What does a convolution layer do here?</b></summary>

Each filter is a short pattern of weights. Sliding it along the signal and taking the dot product at each position gives a large output wherever the signal looks like the pattern. Mathematically that is a finite impulse response (FIR) filter, the same thing as in signal processing, except the weights are learned by gradient descent instead of designed by hand.
</details>

<details><summary><b>Why does a random split give misleadingly high accuracy?</b></summary>

Neighbouring windows overlap and come from the same 10 s recording. A test window is then almost a copy of a training window, so the model can match it without understanding the fault. A fair test uses data the model could not have memorised: later in time, a different load or a different fault size.
</details>

<details><summary><b>Why does noise destroy kurtosis?</b></summary>

Kurtosis measures heavy tails. Impacts give a few very large values, which means high kurtosis. Adding Gaussian noise of similar power makes the signal look more Gaussian, so kurtosis falls towards 3 and the main hand-made clue disappears.
</details>

<details><summary><b>What do batch normalisation, dropout and global average pooling do?</b></summary>

- **Batch normalisation** rescales each layer's outputs to a stable range, which makes training faster and less sensitive to the learning rate.
- **Dropout** randomly switches off units during training, so the network cannot rely on one feature, and it overfits less.
- **Global average pooling** replaces a big fully connected layer with an average over time. That means far fewer parameters, and the network does not care where in the window the impact happened.
</details>

<details><summary><b>Why standardise every window?</b></summary>

Vibration amplitude changes with load, speed and how the sensor is mounted. Standardising (subtracting the mean, dividing by the standard deviation) forces the model to use the shape of the waveform, which is what identifies the fault.
</details>

## References

- Case Western Reserve University Bearing Data Center, https://engineering.case.edu/bearingdatacenter
- Smith, W. & Randall, R. (2015). Rolling element bearing diagnostics using the Case Western Reserve University data: a benchmark study. *Mechanical Systems and Signal Processing* 64–65.
- Zhang, W. et al. (2017). A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals (WDCNN). *Sensors* 17(2).
- Randall, R. & Antoni, J. (2011). Rolling element bearing diagnostics: a tutorial. *Mechanical Systems and Signal Processing* 25.
