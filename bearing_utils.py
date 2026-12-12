"""Data handling for the CWRU bearing experiments (NumPy only, so it is easy to read and test)."""
import os

import numpy as np
from scipy.stats import kurtosis, skew

FS = 12_000                      # samples per second
WIN = 2048                       # window length: 0.17 s, about 5 shaft revolutions at 1,797 rpm
CLASSES = ["Normal", "B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007@6", "OR014@6", "OR021@6"]
NICE = {"Normal": "healthy", "B007": "ball 0.007\"", "B014": "ball 0.014\"", "B021": "ball 0.021\"",
        "IR007": "inner race 0.007\"", "IR014": "inner race 0.014\"", "IR021": "inner race 0.021\"",
        "OR007@6": "outer race 0.007\"", "OR014@6": "outer race 0.014\"", "OR021@6": "outer race 0.021\""}
HERE = os.path.dirname(os.path.abspath(__file__))


def load_signals(path=os.path.join(HERE, "data", "cwru_12k_drive_end.npz")):
    """dict {(class, load_hp): 1-D float32 vibration signal in g}"""
    z = np.load(path)
    return {(k.split("|")[0], int(k.split("|")[1])): z[k] for k in z.files}


def windows(x, stride):
    n = (len(x) - WIN) // stride + 1
    idx = np.arange(WIN)[None, :] + stride * np.arange(n)[:, None]
    return x[idx]


def make_split(signals, kind, test_load=3, train_stride=512, seed=0):
    """Return Xtr, ytr, Xte, yte (windows x WIN) for one of three evaluation designs.

    random      : overlapping windows from every recording, shuffled, 80/20.  LEAKY: a test window
                  shares up to 75% of its samples with training windows from the same recording.
    time        : first 70% of each recording for training, last 30% for testing, no overlap.
    cross_load  : train on three motor loads, test on the fourth (a machine condition never seen).
    """
    Xtr, ytr, Xte, yte = [], [], [], []
    rng = np.random.default_rng(seed)
    for (c, load), x in signals.items():
        y = CLASSES.index(c)
        if kind == "random":
            w = windows(x, train_stride)
            test = rng.random(len(w)) < 0.2
            Xtr.append(w[~test]); Xte.append(w[test])
            ytr += [y] * int((~test).sum()); yte += [y] * int(test.sum())
        elif kind == "time":
            cut = int(0.7 * len(x))
            a, b = windows(x[:cut], train_stride), windows(x[cut:], WIN)
            Xtr.append(a); Xte.append(b); ytr += [y] * len(a); yte += [y] * len(b)
        elif kind == "cross_load":
            if load == test_load:
                b = windows(x, WIN); Xte.append(b); yte += [y] * len(b)
            else:
                a = windows(x, train_stride); Xtr.append(a); ytr += [y] * len(a)
        else:
            raise ValueError(kind)
    return np.concatenate(Xtr), np.array(ytr), np.concatenate(Xte), np.array(yte)


def standardise(X):
    """Each window to zero mean, unit variance: the model must use the SHAPE of the vibration,
    not its loudness, which changes with load and sensor mounting."""
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)


def add_noise(X, snr_db, seed=0):
    """Add white Gaussian noise at a given signal-to-noise ratio (dB), per window."""
    rng = np.random.default_rng(seed)
    p_signal = (X ** 2).mean(1, keepdims=True)
    p_noise = p_signal / 10 ** (snr_db / 10)
    return X + rng.normal(size=X.shape) * np.sqrt(p_noise)


def handcrafted_features(X, n_bands=16):
    """The classical approach: statistics an engineer would compute by hand, plus spectrum band energies.
    Kurtosis is the textbook bearing-fault indicator: a crack makes sharp impacts -> heavy-tailed signal."""
    rms = np.sqrt((X ** 2).mean(1))
    peak = np.abs(X).max(1)
    feats = [rms, peak, peak / rms, kurtosis(X, axis=1), skew(X, axis=1), X.std(1),
             rms / np.abs(X).mean(1), peak / np.abs(X).mean(1)]
    spec = np.abs(np.fft.rfft(X * np.hanning(X.shape[1]), axis=1)) ** 2
    bands = np.array_split(spec, n_bands, axis=1)
    e = np.stack([b.sum(1) for b in bands], 1)
    feats += list(np.log(e / e.sum(1, keepdims=True)).T)
    return np.column_stack(feats)


TYPES = ["healthy", "ball", "inner race", "outer race"]


def fault_type(c):
    return 0 if c == "Normal" else 1 if c.startswith("B") else 2 if c.startswith("IR") else 3


def make_unseen_size_split(signals, test_size, train_stride=512):
    """4-class fault TYPE (healthy / ball / inner race / outer race). Faults of one size
    ('007', '014' or '021' thousandths of an inch) are never seen in training and form the test set.
    Healthy recordings are split in time (first 70% train, last 30% test)."""
    Xtr, ytr, Xte, yte = [], [], [], []
    for (c, load), x in signals.items():
        y = fault_type(c)
        if c == "Normal":
            cut = int(0.7 * len(x))
            a, b = windows(x[:cut], train_stride), windows(x[cut:], WIN)
        elif test_size in c:
            a, b = np.empty((0, WIN), np.float32), windows(x, WIN)
        else:
            a, b = windows(x, train_stride), np.empty((0, WIN), np.float32)
        Xtr.append(a); ytr += [y] * len(a); Xte.append(b); yte += [y] * len(b)
    return np.concatenate(Xtr), np.array(ytr), np.concatenate(Xte), np.array(yte)
