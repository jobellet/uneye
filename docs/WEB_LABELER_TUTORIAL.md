# Web labeler tutorial: label saccades and train your own detector

**Open <https://jobellet.github.io/uneye/>.** Nothing to install, no account, no server: the page runs in your browser and your data never leave the computer. It works offline after the first visit (section 9). It replaces the old U'n'Eye web service: the network is trained **on your own CPU**, in about a minute (section 6).

The work has two passes:
1. **Pass 1 – mark**: you look at every window of every trial and tap each saccade (and blink).
2. **Pass 2 – refine**: the page jumps from event to event; you set the exact onset and offset.

Then **Train** fits a U'n'Eye network to what you reviewed. It proposes events on the rest of the data, and you correct only its mistakes.

The screenshots use 40 trials of dataset 1 of the article (`data/dataset1`, 1000 Hz, degrees).

---

## 1. Open a file

![Start window](img/web_tutorial/01_start.png)

At the start the page asks for a file. If you used it before, it restores your last session from the browser.

Accepted files:
* text: `.csv`, `.tsv`, `.txt` (two columns x y, or one trial per row in two files X and Y), `.arff`, EyeLink `.asc`;
* MATLAB `.mat` (v5 and v7.3), NumPy `.npz` / `.npy`, HDF5 `.h5`;
* a saved labels `.json` file (open its traces first).

Layouts in detail: [`WEB_FORMATS.md`](WEB_FORMATS.md).

![Load window](img/web_tutorial/02_load.png)

The **Load Eye Trace** window shows what was found in the file (here 40 trials of 1000 samples at 1000 Hz). Check:

| field | what to put |
|---|---|
| Sampling rate (Hz) | the rate of the tracker (read from the file when it stores it) |
| Degrees per unit | 1 if the positions are in degrees; otherwise degrees per pixel (the column explorer can compute it from the screen size) |
| Visible window in pass 1 (ms) | how much of the trial you see at once (500 ms is a good start) |
| Labels / predictive probability variable | if the file already holds labels or a network output: use them as pre-labels, or as reviewed labels |
| Initial model | where training starts: from scratch (random weights, the default), the pretrained network (`combined.bin`), or your own `.bin` |
| Proposals | who suggests events in pass 1: the label-free HMM (default, nothing to tune), the pretrained network, your own `.bin`, or none |

Press **Load Trace**.

### Files that are not in a known layout: the column explorer

![Column explorer](img/web_tutorial/03_explorer.png)

A file with a header (CSV export of a tracker, ARFF, EyeLink `.asc`, a `.mat` with any variable names) opens **Choose the eye signal**:
* the left list shows every variable with a small plot; the buttons **X**, **Y**, **T** (time), **L** (labels), **P** (probability) assign a role;
* the page proposes X, Y and the time column, measures the time unit and the sampling rate, and previews the positions and the speed on the right;
* *Trials*: one trial per file, a new trial when a variable changes (block, trial number), at time gaps, or every N seconds;
* the line at the bottom checks the peak speed ("584 °/s, plausible"). If it says *too fast*, "degrees per unit" is wrong: use the screen fields (pixels, cm, distance) to compute it.

## 2. Pass 1 – mark the events

![Pass 1, a window with a proposal](img/web_tutorial/04_pass1.png)

Top: x (blue) and y (green) position, with a 1° scale bar on the right. Bottom: speed (purple). The dashed blue box is a **proposal** from the label-free HMM: never counted as truth until you accept it.

* **Tap** on a saccade to mark it (tap again to remove it). Choose **Saccade** or **Blink** at the top (keys 1 / 2).
* **Next window ▶** (→) when every event of the window is marked. A window counts as *reviewed* only when you leave it, so a window with no event is a useful "fixation only" example.
* Windows overlap by 10 %; at the end of a trial the page goes on to the next trial.
* *Trial 1/40 (Test)*: every 4th trial is kept for testing the network and never used to train it.

![Pass 1, after the tap](img/web_tutorial/05_pass1_marked.png)

The marked saccade becomes a solid box with two handles (onset, offset). The bottom bar counts the reviewed time and the events.

Tools of the top bar:
* **Eraser** (E): drag between two times to delete everything in between.
* **Undo** (Z).
* **Predictions** list: whose proposals you see (HMM / file, pretrained network, the network trained in this session, a custom `.bin`, none).

Mark many trials before you refine: the network learns from variety more than from precision.

## 3. Pass 2 – refine onset and offset

![Pass 2](img/web_tutorial/06_pass2.png)

Press **Switch Pass ⇄** (P). The view now jumps from event to event across all trials, with ±50 ms around the event.

* **Press and drag** the start or the end to move it, or hold **A** / **S** (onset / offset) while you move over the trace.
* **Accept Pre-label** (Space): keep the proposed bounds as they are.
* **Not an Event** (0): delete it (it was noise).
* **Wider**: show more time around the event.
* **◀ Prev Event / Next Event ▶** (← / →). The badge says where you are; *All Reviewed ✓* at the end.

Only refined events are used to train the network, together with the reviewed windows of pass 1 (as fixation).

## 4. The menu (☰): files, training, export

![Menu](img/web_tutorial/07_menu.png)

| button | what it does |
|---|---|
| Window (ms) | width of the pass-1 window |
| Auto-slide | go to the next window by itself after each mark |
| Network suggestions | On: proposals come from your trained network; Off: from the HMM |
| Near misses | (when a network output exists) walk through every place where P(saccade) rose above a low bound (default 0.1) without reaching the threshold, highest first: accept or reject each one |
| Viewed periods | map of what you saw and reviewed (section 7) |
| Shortcuts | keyboard keys (section 8) |
| Open… | another eye-trace file |
| Save labels / Load labels | your marks, refined events and reviewed windows as a `.json` file, to continue later or on another computer |
| Filter | display smoothing (section 8) |
| Metrics | learning curves of the network on the test trials, one point per training round |
| **Train** | train the network now (section 5) |
| Load weights… | apply a `.bin` model (from another session, EyeLive, `uneye_train` or Python) |
| Model | download the trained network as `.bin` |
| CSV / .npz / .mat / .h5 + **Export** | the traces with your labels (−1 = not reviewed). CSV gives `L`, `X`, `Y` files in the U'n'Eye convention |

## 5. Train the network

![After training](img/web_tutorial/08_trained.png)

Press **Train** (T), or leave pass 2: training then starts by itself when at least 2 s of newly reviewed data exist (never during pass 1).

* It runs in the background; you can keep labeling. The bottom bar shows epochs and, at the end, the F1 score on the test trials. In this example: *Trained (30 ep – Test F1: 0.67)* after only 13 s of reviewed data. The score rises as you label more.
* **Cancel** stops it.
* The trained network then gives the proposals (**Predictions: Session trained model**), and its P(saccade) is drawn in an orange band under the speed, with the threshold as a dashed line.
* The usual loop: label → train → correct the network's proposals on new trials (most are already right) → train again. Use **Near misses** to find the saccades it almost detected.
* A green "Convergence reached" window appears when more labels no longer improve the test score.

Download the network with **Model**. The `.bin` file works in this page (*Load weights…*), the Android app, EyeLive and `uneye_train`, and loads into PyTorch (`docs/WEB_TRAINING.md`).

## 6. Why no GPU and no server is needed

The U'n'Eye network is small (18,602 parameters). For such a network a GPU gains little: copying data to the GPU and starting its kernels takes most of the time. The page runs the C++ trainer of this repository, compiled to WebAssembly with SIMD, on your CPU. On 50 s of labelled data at 1000 Hz:

| backend | seconds per epoch | full training (early stopping) |
|---|---|---|
| native C++, one core of an Intel i7 laptop | 2.1 s | about 40 s |
| this page (WebAssembly SIMD, ordinary laptop) | 3.9 s | about 1–1.5 min |

The gradients are the same as PyTorch's (largest relative difference 5e-14). Details: [`WEB_TRAINING.md`](WEB_TRAINING.md).

## 7. Viewed periods

![Viewed periods](img/web_tutorial/09_viewed.png)

One row per trial, time from left to right: grey = not seen, light blue = seen, green = reviewed, dark blue = saccade, red = blink, orange = rejected near miss. The first line gives the totals. Click a row to go to that trial. *Mark all as unseen* starts the review again but keeps the labels.

## 8. Filter and shortcuts

![Filter](img/web_tutorial/10_filter.png)

**Filter**: Savitzky–Golay smoothing of the display (21 ms recommended). It changes only what you see, not the proposals.

![Shortcuts](img/web_tutorial/11_shortcuts.png)

**Shortcuts**: every key can be changed (click its badge, press the new key). Presets for QWERTY and AZERTY keyboards. The keys are also shown on the buttons.

| key | action |
|---|---|
| → / ← | next / previous window (pass 1) or event (pass 2) |
| ↓ / ↑ | next / previous trial |
| P | switch pass |
| 1 / 2 | saccade / blink tool |
| A / S (hold) | grab onset / offset |
| Space | accept the proposal |
| E, Z | eraser, undo |
| T | train |
| K / J | save / load labels |

## 9. Other ways to label and train without a server

| tool | for | how |
|---|---|---|
| this page, installed | the same, offline | Chrome / Edge: *Install* in the address bar. Safari: *Share → Add to Home Screen* (iPad) or *File → Add to Dock* (Mac). Or serve the repository folder with any static server (`python3 -m http.server`) in your lab |
| macOS app | the same page as a native app | `./macos/build_mac_app.sh` |
| Android app | labeling with a pen or a finger, training in the background | [uneye-android.zip](https://github.com/jobellet/uneye/releases/download/android-latest/uneye-android.zip) |
| `uneye_train` (command line) | train, cross-validate and predict on many files, a cluster, scripts | the same C++ trainer: `uneye_train train --x X.csv --y Y.csv --labels L.csv --init models/combined.bin --out mine.bin`; [`cpp/app/cli/README.md`](../cpp/app/cli/README.md) |
| EyeLive (desktop) | record from a tracker, detect live, review and train in the same program | [`eyelive/MANUAL.md`](eyelive/MANUAL.md) |
| Python package (PyTorch) | the original 2019 U'n'Eye; it also trains on a CPU | [`README_UNEYE_ORIGINAL.md`](README_UNEYE_ORIGINAL.md) |

The CSV export of this page (`L`, `X`, `Y`) is the input of `uneye_train` and of the Python package.
