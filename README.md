# Behavioral Biometrics: Touch & Mouse Dynamics

**CYSE 304 - Biometric Authentication**

A live-demo web app that authenticates a person by *how they move*, not by what they know.
A user enrolls by dragging a handle along a guided path several times; later, the system decides
whether a new drag was performed by the same person (**ACCEPT**) or by someone else (**REJECT**).

```
cyse304-behavioral-biometrics/
├── app.py                 Flask server + JSON API
├── biometric_engine.py    Feature validation, scaling, scoring, decision
├── requirements.txt
├── README.md
├── templates/
│   └── index.html         UI
└── static/
    ├── style.css
    └── app.js             Capture, feature extraction, rendering
```

---

## 1. Setup & run

Requires **Python 3.9+**. No Node, no build step.

```bash
# 1. (recommended) create a virtual environment
python -m venv venv
#    Windows:   venv\Scripts\activate
#    macOS/Linux: source venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run
python app.py
```

Open **http://localhost:5050** in Chrome, Edge, Firefox or Safari.

> Port 5050 is used on purpose: macOS reserves port 5000 for AirPlay Receiver.
> Change it with `PORT=8080 python app.py` (Windows PowerShell: `$env:PORT=8080; python app.py`).

**Using a phone / tablet as the touch device.** Start the server with
`HOST=0.0.0.0 python app.py` (PowerShell: `$env:HOST="0.0.0.0"; python app.py`), then open
`http://<your-computer-LAN-IP>:5050` on the phone (same Wi-Fi). Only do this on a network you trust:
the demo has no authentication.

State (enrolled samples, history) lives in server memory and survives page refreshes, but is cleared
when the server restarts or when you press **Reset enrollment**.

---

## 2. The task and the features

### The guided task
Every user performs the same movement on the same canvas: press the green **START** dot, drag along
the faint S-shaped guide, and release inside the blue **TARGET** ring. Coordinates are normalised to a
1000 x 420 virtual canvas, so speeds in "units/second" are comparable across screens and devices.
A stroke that does not start at START or end in TARGET is not counted.

### Features (extracted in `static/app.js`, before anything is sent to the server)
The raw pointer trace is first **resampled to a fixed 16 ms time step** (so a 1000 Hz gaming mouse and a
60 Hz touchscreen are comparable) and speed is lightly smoothed (3-point moving average).

| Feature | Meaning |
|---|---|
| `duration_ms` | Total time of the stroke |
| `path_length` | Distance actually travelled |
| `straightness` | Straight-line start-to-end distance / path length (1.0 = perfectly straight) |
| `guide_deviation` | Mean distance from the on-screen guide |
| `mean_velocity`, `max_velocity`, `velocity_std` | Speed statistics |
| `mean_acceleration`, `acceleration_std` | Mean absolute and std-dev of tangential acceleration |
| `pause_ratio` | Fraction of time spent below 60 units/s (hesitation) |
| `peak_time_ratio` | When the peak speed occurs (0 = start, 1 = end) |
| `angle_jitter` | Std-dev of turning angle along a distance-subsampled path |
| `direction_changes` | Left/right turning-direction flips per 1000 units of path |
| `pressure_mean/max`, `radius_mean/max` | Touch pressure and contact radius (Pointer Events) |

A mouse reports constant pressure/radius, so the four touch features are **automatically ignored**
(shown as "not provided by device") when they never vary during enrollment. On a touchscreen or pen
they take part in scoring.

---

## 3. How the machine-learning model works

`biometric_engine.py` implements a **one-class, scaled-distance detector**. Only genuine samples
exist at enrollment time, so this is anomaly detection: "does this stroke look like the enrolled user's?"

1. **Validate** each stroke (finite numbers, plausible ranges, at least 8 raw points, at least 150 ms,
   not an accidental click). Bad strokes return a clear message and are never stored.
2. **Scale.** `sklearn.preprocessing.StandardScaler` learns the enrolled mean of each feature. The
   standard deviation is *regularised*:
   `s_eff² = ((n-1)·s² + m·p²) / (n-1+m)`, floored by a small absolute minimum, where
   `p = rel_floor · |mean|` is a prior for natural human variability and `m = 3`.
   With only five samples, a few lucky near-identical strokes would otherwise create an
   unrealistically tight model and reject the genuine user.
3. **Distance.** A probe stroke becomes per-feature z-scores, clipped to ±4 so one broken feature
   cannot dominate, then a weighted RMS: `d = sqrt( Σ wᵢ zᵢ² / Σ wᵢ )`. Kinematic features
   (duration, speed, acceleration) carry the highest weights.
4. **Score.** `score = 100 · exp(−d² / (2·1.8²))` → d=1 ≈ 86 %, d=2 ≈ 54 %, d=3 ≈ 25 %.
5. **Decision.** **ACCEPT** if `score ≥ threshold` (default **60 %**, adjustable with the slider).
6. **Leave-one-out calibration.** Each enrolled stroke is scored against a model trained on the others.
   The lowest of these sets the *Suggested* threshold (lowest LOO score minus 5, clamped to 35-80).

**Why not IsolationForest / OneClassSVM?** They are supported by the course tooling but need
dozens-to-hundreds of samples; with 5 strokes they are unstable and non-explainable. A scaled distance
is deterministic, works with 3-5 samples, and its per-feature z-scores *are* the explanation the
audience sees. Scikit-learn is used for scaling; swapping in `OneClassSVM` would be a few lines
in `_score_with`.

### Honest limitations (good material for the Q&A)
* This is a **demo-grade** detector. Behavioral biometrics are *probabilistic*: expect a non-zero
  false-accept rate for impostors who move at a similar speed and style, and false rejects when the
  genuine user is tired, rushed, or switches input device.
* Tests on simulated strokes (generated by a minimum-jerk model with noise, run through the real
  feature extractor, enrollment of 5 strokes, threshold 60 %): genuine strokes accepted ~100 %,
  a **fast/sloppy** impostor rejected ~100 %, a **slow/careful** impostor rejected ~97 %, but a
  **subtle** impostor whose speed is only ~15 % different was *accepted* most of the time. Real people
  vary more than simulations, so **rehearse with your real impostor** and tune the slider.
* Enrolling and verifying on different devices (mouse vs touch) will change the signal.
* Each stroke is only a few seconds long; real systems use continuous, passive monitoring over
  many actions and combine behavior with other factors.

---

## 4. API

| Route | Method | Body | Purpose |
|---|---|---|---|
| `/` | GET | - | UI |
| `/api/status` | GET | - | Enrollment count, baseline mean/std, LOO scores, history |
| `/api/enroll` | POST | `{features, profile?}` | Add a genuine stroke |
| `/api/verify` | POST | `{features, profile?, threshold?}` | Score a probe stroke → decision, score, per-feature z-scores, explanation |
| `/api/reset` | POST | - | Clear enrollment and history |

Errors are JSON: `{"ok": false, "error": "...", "code": "invalid_sample" | "not_enrolled" | ...}`
(HTTP 422 for unusable strokes, 409 when fewer than 3 samples are enrolled).

---

## 5. Live demo script (about 10 minutes)

**Before class (5 min):** run the server, enroll yourself, and verify yourself 3-4 times at your natural
pace. Have your impostor volunteer try it too. If you are rejected, use **Use suggested** or lower the
slider a few points; if the impostor is accepted, raise it. Press **Reset enrollment** before going on stage.

| Time | Step | What to say |
|---|---|---|
| 0:00 | Show the page | "Passwords are what you know; behavioral biometrics is *how you act*. Nothing to remember, nothing to steal in one go." |
| 0:45 | **Enroll** mode: perform the drag 5 times | "Each stroke is turned into ~13 numbers: duration, speed, acceleration, straightness, pauses, jitter. The counter shows 5/5." Point to the **telemetry cards** updating. |
| 3:00 | Switch to **Verify**, you drag again | Expect **ACCEPTED**. "Score 80-95 %. The panel shows every feature within about 1σ of my baseline." |
| 4:30 | Volunteer (impostor) drags the *same* path | Expect **REJECTED**. Open the explanation line: "Their mean velocity is 4σ higher and duration 3σ lower." Point to the **speed profile chart**: the amber line leaves the blue band. |
| 6:30 | Move the **threshold slider** | "Threshold is a security vs usability trade-off: strict = fewer impostors but more genuine users locked out (FRR/FAR)." The banner re-evaluates live. |
| 8:00 | Edge cases | Click without dragging → "accidental click" message. Release outside the target → not counted. |
| 9:00 | Limitations | Impostor imitating your speed, device change, fatigue; need for continuous authentication and multi-factor use. |

Tips: use the same device and input for enrollment and the test; enroll at your *natural* pace
(don't be deliberate or slow); a projector works best in full-screen (F11).

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv and run `pip install -r requirements.txt` |
| Port already in use | `PORT=5051 python app.py` |
| Page loads but "server unreachable" | The Python process stopped; restart it |
| Stroke "not counted" | Start on the green dot and release inside the blue ring |
| Genuine user rejected | Enroll 5+ natural strokes, press **Use suggested**, or lower the slider |
| Old JS/CSS after editing | Hard refresh (Ctrl/Cmd+Shift+R) |

---

## 7. Academic references

Verify page numbers against the originals before submitting.

1. A. A. E. Ahmed and I. Traore, "A New Biometric Technology Based on Mouse Dynamics," *IEEE Transactions on Dependable and Secure Computing*, vol. 4, no. 3, pp. 165-179, 2007.
2. C. Shen, Z. Cai, X. Guan, Y. Du, and R. A. Maxion, "User Authentication Through Mouse Dynamics," *IEEE Transactions on Information Forensics and Security*, vol. 8, no. 1, pp. 16-30, 2013.
3. M. Frank, R. Biedert, E. Ma, I. Martinovic, and D. Song, "Touchalytics: On the Applicability of Touchscreen Input as a Behavioral Biometric for Continuous Authentication," *IEEE Transactions on Information Forensics and Security*, vol. 8, no. 1, pp. 136-148, 2013.
4. K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics," in *Proc. IEEE/IFIP International Conference on Dependable Systems and Networks (DSN)*, 2009, pp. 125-134. (Basis for preferring simple scaled-distance detectors on small templates.)
5. A. K. Jain, A. Ross, and S. Prabhakar, "An Introduction to Biometric Recognition," *IEEE Transactions on Circuits and Systems for Video Technology*, vol. 14, no. 1, pp. 4-20, 2004.
6. T. Flash and N. Hogan, "The Coordination of Arm Movements: An Experimentally Confirmed Mathematical Model," *Journal of Neuroscience*, vol. 5, no. 7, pp. 1688-1703, 1985. (Minimum-jerk model; used to simulate strokes when testing.)
7. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
8. W3C, "Pointer Events," (pressure, `width`/`height` contact geometry, coalesced events).

*Note for your report:* the weights, regularisation constants, and the 60 % default threshold in this
project are engineering choices tuned on simulated data, not values taken from the papers above.
