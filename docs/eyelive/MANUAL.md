# EyeLive user manual

EyeLive records an eye-tracker stream in real time, labels saccades (and blinks) automatically, lets you correct the labels in a few minutes, learns from your corrections, and can trigger your experiment on events. It is one small program (a window, plus a command-line twin `eyelive_cli`), without installer and without administrator rights. (Version française : [MANUAL_FR.md](MANUAL_FR.md).)

## 1. Install
Unzip the release into a folder you own and follow [INSTALL_UNSIGNED.md](INSTALL_UNSIGNED.md) (also in the zip as `INSTALL.txt`): check the SHA-256, unblock the zip on Windows, "Open Anyway" on macOS, add the folder as an antivirus exclusion if needed. The zip contains `eyelive` (window), `eyelive_cli` (no window) and `models/` (pretrained networks: keep the folder next to the program).

## 2. What the program does with your data
* A **session file** (`.eyelive`) is created when you press Start in the size you announce (preallocated: it cannot fill the disk during the experiment). It holds the samples, the detected events, your corrections and a small real-time **state block** that MATLAB/Psychtoolbox or Python/PsychoPy can read while recording (section 9).
* Nothing leaves the computer. UDP is opened only while a session records.
* Three classes by default: **fixation** (smooth pursuit stays in it), **saccade** (post-saccadic oscillations stay in it), **blink**. You can use up to five.

## 3. First session in four clicks: the wizard and the Start button
At the first launch a window asks four questions (your tracker, the signal, what you want, a name) and saves the answers as a **profile**. Afterwards a recording is: pick the profile, type the **participant** code (optional) and the **run**, press the big green **Start recording** (or Ctrl+R). The window then shows the *Live* tab, the screen of a session (section 4).
* **The four modes** at the top group the tabs: *Record* (Setup, Live, Triggers), *Review* (Review, Detection, Train), *Analyze* (Predict, Export, Log), *Help*. *Advanced* shows every tab, including the old *Acquire* tab of section 3b.
* **The health light** at the top right is never the only information: it says *idle*, *OK*, *CHECK* or *PROBLEM* and why (no sample for 2 s, lost packets, a high detection latency, a file that is almost full).
* **Profiles** (`~/.eyelive/profiles/*.profile`, a text file you can copy to another computer) hold the tracker, the port, the rate, the units and the screen, the detector, the landing network (section 9), the trigger rules and the planned duration. The *Setup* tab edits and saves them and runs the **checks** (port free, disk space, rules file readable, scale).
  Each session is saved as `~/EyeLive/<profile>_<participant>_run<NN>_<date>_<time>.eyelive` (`<profile>_<date>_<time>.eyelive` without a participant code), never over an existing one; the name of the next file is shown next to the Start button, and the run number goes up by one after each recording. **Stop** asks for a confirmation (Enter = stop and save, Esc = keep recording): a stopped session cannot be continued. If the profile has a trigger rules file, a mistake in it stops the *start*, not the experiment.
* **Next to each session file**: `<session>.provenance.json` (version of the program, detector, profile, landing network, SHA-256 of the data and of the model files: what you need to reproduce an analysis) and `<session>.report.html` (one page: duration, missing samples, gaps, saccade rate, amplitudes, main sequence, warnings such as "the stream is probably in pixels").
* **Export tab**: events CSV, BIDS-style TSV + JSON, MAT-file (`t, x, y, valid, label, expert, events`; MATLAB, Octave, `scipy.io.loadmat`), or the report.
* **Help tab**: the checks again, where files are, the usual problems, and a diagnostic text (version, profile, checks, statistics, no gaze data) to paste into a message to the support.

## 3b. The Acquire tab (Advanced mode)
![Acquire tab](img/tab_Acquire.png)
1. **Source.** *Simulator* (no tracker needed: try everything with it), *File replay* (a CSV `t,x,y[,valid]`), or *UDP stream* (the tracker computer sends the samples to a port; section 3.1).
2. **Sampling rate and duration.** Leave the rate at 0 and EyeLive measures it from the first 500 ms and snaps it to the nearest standard rate (60, 120, 250, 300, 500, 1000, 1200, 2000 Hz). The planned duration sets the preallocation, shown as you type, with the free disk space.
3. **Units of the stream.** *Degrees*; *pixels with a known pixels-per-degree*; *pixels with the screen geometry* (screen width in cm, viewing distance in cm, horizontal resolution: the program computes pixels per degree); or *find it automatically* (section 8).
4. **Session file** and **detector at start** (the default `hmm_accel` needs no labels). Press **Start**; an error (port already used, directory missing, not enough space) is written next to the button. **Stop** closes the file cleanly.

### 3.1 Sending samples (protocol v1)
UDP datagrams to the port, little endian. Binary: `uint32 0x31455945 ("EYE1")`, `uint32 n`, then `n` records of `double t_seconds, float x, float y, uint32 flags` (20 bytes; flags 1 = valid, 2 = blink). Text: one sample per line, `t x y [valid]`. 1 to 50 samples per datagram. `cpp/app/tools/send_udp.py` replays a CSV in this format; `cpp/app/tools/pylink_sender_template.py` is a template to forward EyeLink samples (untested template).

## 4. During a session: the Live tab
![Live tab](img/tab_Live.png)
*Record* mode opens on this tab, and *Start* brings you back to it.
* **Six tiles** at the top. Each gives its level in words (*OK*, *CHECK*, *PROBLEM*), not only in colour; hover a tile for its meaning.
  *Recording* (elapsed time). *File*: the time left in the session file, whose size is set at the start from the planned duration of the profile; yellow under 5 min, red under 1 min. *Tracking*: the share of valid samples over the last 10 s; *eye lost for X s* when no valid sample came for 0.3 s or more (blink, head out of the box, pupil lost, tracker paused). *Saccades*: final saccades per minute over the last 60 s; *none for X s* after 30 s without one (check the units, the detector or the participant). *Signal*: the measured sampling rate and the lost network packets. *Notes*: how many, and the last one.
* **Notes and markers.** While recording, type a note in the bar under the tiles and press Enter (for example "participant moved", "recalibrated", "block 2 starts"). Press **M**, from any tab, for a numbered marker ("marker 1", "marker 2", ...). Each note is written at once to `<session>.notes.tsv`, next to the session file. The columns are `sample, rec_s, tracker_t, wall_clock, text`: the newest sample when you pressed Enter, its recording time, its tracker time stamp, and the computer's clock. Notes appear on the plot as yellow dashed lines. The *Notes* list on the right jumps to a note when you click its time.
* **The plot.** x and y position (blue, orange), speed (green) and the events as coloured bands. **The labels come from the detector you chose**: `hmm_accel` and the networks show each event when it is final (about 115 ms after the movement, with exact onset, offset and amplitude). `fast_threshold` shows a band 3-6 ms after the start; its end follows the newest sample while the saccade happens, and it is marked `*` in the list until the final event replaces it. The fast detector always runs beside the chosen one, but only to drive the triggers. Wheel = zoom, drag = pan (this stops *follow*), double click = back to the newest data. The gaze map shows the last 500 ms; the *Events* list shows the latest events.
* **After Stop**, a green card sums up the file: duration, samples, invalid share, saccades per minute, blinks, notes and the report's warnings. Its buttons open the folder, export the events (CSV) or a MAT file, or go to *Review*. Before a recording, the card says what to do.
* The status bar shows the measured rate, memory, CPU and the detection latency.

## 5. Detectors: the Detection tab
![Detection tab](img/tab_Detection.png)
`hmm_accel` (label-free, boundaries refined by the acceleration zero: use it first), `fast_threshold` (fastest: an event 3-6 ms after the onset, for triggers), the pretrained U'n'Eye networks, the causal and bidirectional TCNs, and the models you train yourself (`user:<name>`). **Use now** swaps the detector during the recording without losing a sample or an event. **Fit the convention to my corrections** learns how you place onsets and offsets and which amplitudes you keep.

## 6. Correcting the labels: the Review tab
![Review tab](img/tab_Review.png)
1. Choose the **pre-labeler** and press *Pre-label all* (or *window*): the detector's events appear as bands and in the list.
2. Correct: **click** an event (in the plot or in the list) to select it: a white outline appears and a line of buttons shows its time, duration, amplitude and class. **Delete selected** (or the Delete / Backspace key) removes it at once. **Drag its edges** to move the onset or the offset. To **add** an event press **Add event** (or **A**), then **click its start and click its end** (or drag across); **Esc** leaves the add mode. Keys **1-4** or the class buttons change the class, **S** splits at the cursor, **M** merges with the next event, **Z / Y** undo / redo. Wheel = zoom, horizontal scroll or drag = pan.
3. Press **R** (or *Mark window reviewed*) for every stretch you checked; **X** excludes a stretch you do not want to train on. *Next uncertain* (**]**) jumps to the events the detector was least sure about.
4. The bar shows the reviewed seconds against the 50 s default target; the agreement line compares the detector with your corrections (event F1 and kappa).

### 6.1 Assisted annotation (off by default: tick *Assisted annotation* at the top of the Review tab)
You do not have to wait for the end of the recording. The label-free detector labels the data as it arrives (blocks of 2 s), so you can start correcting from the first seconds. Every correction makes its surroundings (+-0.5 s) "labelled by you". **5 s after your last correction** a U'n'Eye is trained on your labels where you reviewed and the automatic labels elsewhere, in the background (one core while recording). The bar at the top of the tab shows the epoch against the usual ~50; training goes on while the validation loss still decreases and stops by early stopping. When the model is good enough (validation F1 of at least 0.6, so that a model that predicts nothing never replaces the labels) it labels the windows that follow the ones you reviewed, and the new data, instead of the label-free detector; a rejected model keeps learning from your next corrections. A new model is trained after your next corrections. Open *Quality of each labeler*: for every labeler (the label-free detector, model 1, 2...) it shows how well ITS labels agree with your final labels on windows it labelled and you then reviewed. When the latest model is as good as you need on windows you had not touched yet, you can stop annotating.

## 7. Learning from your corrections: the Train tab
![Train tab](img/tab_Train.png)
Defaults: 3 classes, the most recent 50 s of reviewed data, rotations of the gaze trace on (4 copies; switch off if your task is strongly direction-specific), start from random weights (or from a pretrained network, which helps on small datasets). **Train** runs in the background (one core at low priority while a session records, all cores afterwards; about 5 s per epoch per core for 50 s of data). The curves show training and validation loss and the validation event F1. **Deploy as detector** saves the model next to the session and adds `user:<name>` to the detectors. You can raise the amount of data at any time and train again.

## 8. Units and the scale
EyeLive's networks work in degrees. If the stream is in pixels, either give the pixels per degree (best) or let EyeLive estimate it: it compares the network at many scales with the unit-free detector and keeps the scale where they agree (the Log tab shows it; a warning says when the confidence is low, then enter the value). An approximate scale is enough for detection; amplitudes in degrees are only as good as the scale.

## 9. Triggers and real-time output: the Triggers and Predict tabs
![Triggers tab](img/tab_Triggers.png)
A rule fires on an event of a class (or any), optionally within an amplitude range, **after a delay**, and sends a UDP message (`udp:127.0.0.1:6000`), writes a log line (`log:<file>`) or prints (`stdout`). Anchors: *onset (provisional)* fires 3-6 ms after the movement starts (the amplitude is not known yet: it cannot be combined with an amplitude range), *onset (final)* and *offset* use the final event. Payload placeholders: `{t}` event time, `{amp}` amplitude in degrees, `{cls}` class. The Log tab lists the requested and the actual firing times.

![Predict tab](img/tab_Predict.png)
No TTL hardware is needed: your stimulus program reads the **state block** of the session file (last gaze, speed, event counters, last event). MATLAB / Psychtoolbox: `m = memmapfile(session, 'Offset', 256, 'Format', 'uint8', 'Repeat', 256);` then `eyelive_state(m.Data)` (`cpp/app/readers/matlab/`). Python / PsychoPy: `from eyelive_reader import StateReader` (`cpp/app/readers/python/`). The **Predict** tab (and the *forecast +20 ms* box of the Live tab, off by default) draws the forecast of the eye position 10 and 20 ms ahead over the measurement (magenta x, yellow y, shifted to the future time and extending 20 ms beyond the last sample, with its 80 % interval) and measures its error over the last 10 s against 'the eye stays where it is'. It needs a 1 kHz stream; the latest forecast is also in the state block.

## 10. After the recording, without the window: eyelive_tool
```sh
eyelive_tool info session.eyelive                                  # the report as text
eyelive_tool export session.eyelive --csv events.csv --bids sub-01_task-x --mat session.mat --report report.html
eyelive_tool redetect sessions/ --detector fast_threshold --out redo/ [--recursive]     # label a whole folder again with another detector or model; the sessions are not modified
eyelive_tool check --profile "Lab A" --session-dir ~/EyeLive       # port, files, disk space, scale
eyelive_tool profiles list | show NAME | new NAME --from "Tracker over UDP, screen pixels"
```
Exit code 0 on success, 1 on a failure (message on stderr), 2 on a usage error.

## 10b. Without the window: eyelive_cli
```sh
eyelive_cli --sim --duration 5 --session demo.eyelive
eyelive_cli --udp 5005 --duration 3600 --session subject1.eyelive --scale auto
eyelive_cli --sim --duration 20 --prelabel-seconds 15 --train --session train.eyelive
```
See `CLI.txt` (cpp/app/cli/README.md): replay, trigger rules file, events CSV, exit codes. `docs/eyelive/check_commands.sh` runs the commands of this manual.

## 11. Troubleshooting
| symptom | what to do |
|---|---|
| Windows or macOS refuses to start the program | [INSTALL_UNSIGNED.md](INSTALL_UNSIGNED.md): unblock, Open Anyway, antivirus exclusion |
| Windows Firewall asks about network access | choose *Private networks*; not needed when the tracker computer is the same machine (127.0.0.1) |
| Start fails: "cannot create ...: File exists" | a session file is never overwritten: pick a new name |
| Start fails: "no samples received to measure the sampling rate" | nothing arrives on the port: check the address, the port and the sender; declare the rate to skip the measurement |
| dropped packets / gaps in the status bar | the sender is faster than the network or the PC: send 5-20 samples per datagram, close heavy programs |
| "automatic unit scale has low confidence" | enter the pixels per degree or the screen geometry in the Acquire tab |
| nothing is detected | check the units (a stream in pixels read as degrees is too small); try another detector; look at the Live tab |
| the window does not open (Linux) | OpenGL 3.2 is required: `glxinfo | grep "OpenGL version"` |
| the session is huge | the file is preallocated for the planned duration: lower it; it is a plain binary file you can copy |
