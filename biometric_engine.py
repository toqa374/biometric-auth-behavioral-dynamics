"""
biometric_engine.py
===================

Authentication engine for the CYSE 304 behavioural-biometrics demo
(Topic #12: Touch / Mouse Dynamics).

Design goals
------------
* Deterministic  - no random numbers anywhere; the same inputs always give
                   the same score (important for a live demo).
* Small-sample   - works with 3-5 enrollment strokes. Tree ensembles such as
                   IsolationForest need far more data than a live demo can
                   collect, so this engine uses a *scaled distance* detector,
                   the family that performs best on small behavioural
                   templates (cf. Killourhy & Maxion, 2009).
* Explainable    - every decision comes with per-feature z-scores, so the
                   audience can see *which* behaviours separated the impostor.
* Robust         - never raises on bad input; invalid strokes raise
                   SampleValidationError with a human-readable message.

Scoring pipeline
----------------
1. Validate the feature dictionary sent by the browser.
2. Enrollment: stack genuine samples into a matrix X (n x F).
3. ``sklearn.preprocessing.StandardScaler`` learns the per-feature mean.
   Its standard deviation is replaced by a *regularised* deviation:
       s_eff^2 = ((n-1) * s^2 + m * p^2) / (n - 1 + m)      (then floored)
   where s is the sample std, p = rel_floor * |mean| is a prior "natural
   human variability" and m = ``prior_strength``. This stops a lucky set of
   five very similar strokes from producing an unrealistically tight model.
4. A probe stroke is converted to z-scores, clipped to +/- z_cap so a single
   broken feature cannot dominate, and combined into a weighted RMS distance:
       d = sqrt( sum(w_i * z_i^2) / sum(w_i) )
5. The distance becomes a 0-100 % match score:
       score = 100 * exp( -d^2 / (2 * score_scale^2) )
   d = 0 -> 100 %,  d = 1 -> ~86 %,  d = 2 -> ~54 %,  d = 3 -> ~25 %.
   (score_scale = 1.8 and the feature weights were chosen by simulating
   genuine and impostor strokes: kinematic features - duration, speed,
   acceleration - are weighted highest because they separate people best,
   noisy shape / touch features are weighted lower.)
6. ACCEPT if score >= threshold (tunable, default 60 %).

Leave-one-out (LOO) scores of the enrollment samples are also computed so the
UI can show how self-consistent the enrolled user is and suggest a threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------- #
# Feature specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureSpec:
    key: str            # JSON key sent by the browser
    label: str          # human readable name
    unit: str           # display unit
    weight: float       # contribution to the distance
    rel_floor: float    # prior natural variability, as a fraction of the mean
    abs_floor: float    # absolute lower bound on the deviation
    group: str          # "timing" | "shape" | "dynamics" | "touch"
    digits: int         # display precision
    default: Optional[float] = None  # used when the key is missing (touch only)


FEATURE_SPECS: Sequence[FeatureSpec] = (
    FeatureSpec("duration_ms",        "Total duration",        "ms",     1.5, 0.12, 40.0,  "timing",   0),
    FeatureSpec("path_length",        "Path length",           "units",  0.5, 0.05, 15.0,  "shape",    0),
    FeatureSpec("straightness",       "Straightness ratio",    "",       0.7, 0.02, 0.006, "shape",    3),
    FeatureSpec("guide_deviation",    "Mean guide deviation",  "units",  0.8, 0.20, 3.0,   "shape",    1),
    FeatureSpec("mean_velocity",      "Mean velocity",         "u/s",    1.5, 0.12, 25.0,  "dynamics", 0),
    FeatureSpec("max_velocity",       "Max velocity",          "u/s",    1.2, 0.15, 50.0,  "dynamics", 0),
    FeatureSpec("velocity_std",       "Velocity std-dev",      "u/s",    1.0, 0.15, 25.0,  "dynamics", 0),
    FeatureSpec("mean_acceleration",  "Mean |acceleration|",   "u/s2",   0.8, 0.18, 250.0, "dynamics", 0),
    FeatureSpec("acceleration_std",   "Acceleration std-dev",  "u/s2",   0.8, 0.18, 300.0, "dynamics", 0),
    FeatureSpec("pause_ratio",        "Pause / low-speed ratio", "",     0.8, 0.30, 0.02,  "timing",   3),
    FeatureSpec("peak_time_ratio",    "Peak-speed timing",     "",       0.7, 0.20, 0.04,  "timing",   3),
    FeatureSpec("angle_jitter",       "Angle jitter (std)",    "rad",    0.8, 0.25, 0.03,  "shape",    3),
    FeatureSpec("direction_changes",  "Direction changes /1000u", "",    0.6, 0.30, 0.5,   "shape",    2),
    FeatureSpec("pressure_mean",      "Pressure mean",         "",       0.5, 0.15, 0.03,  "touch",    3, default=0.5),
    FeatureSpec("pressure_max",       "Pressure max",          "",       0.5, 0.15, 0.03,  "touch",    3, default=0.5),
    FeatureSpec("radius_mean",        "Touch radius mean",     "px",     0.5, 0.15, 0.5,   "touch",    2, default=0.5),
    FeatureSpec("radius_max",         "Touch radius max",      "px",     0.5, 0.15, 0.5,   "touch",    2, default=0.5),
)

FEATURE_KEYS: List[str] = [f.key for f in FEATURE_SPECS]
SPEC_BY_KEY: Dict[str, FeatureSpec] = {f.key: f for f in FEATURE_SPECS}

# Sanity ranges used for validation: key -> (min, max)
_RANGES = {
    "duration_ms": (150.0, 60000.0),
    "path_length": (60.0, 20000.0),
    "straightness": (0.0, 1.0001),
    "guide_deviation": (0.0, 2000.0),
    "mean_velocity": (0.0, 100000.0),
    "max_velocity": (0.0, 200000.0),
    "velocity_std": (0.0, 100000.0),
    "mean_acceleration": (0.0, 1e7),
    "acceleration_std": (0.0, 1e7),
    "pause_ratio": (0.0, 1.0),
    "peak_time_ratio": (0.0, 1.0),
    "angle_jitter": (0.0, 7.0),
    "direction_changes": (0.0, 1000.0),
    "pressure_mean": (0.0, 10.0),
    "pressure_max": (0.0, 10.0),
    "radius_mean": (0.0, 1000.0),
    "radius_max": (0.0, 1000.0),
}

MIN_POINTS = 8          # raw pointer events required for a usable stroke
PROFILE_LEN = 32        # speed-profile resolution (display only)


class SampleValidationError(ValueError):
    """Raised when a submitted stroke is unusable (message is user-facing)."""


class NotEnrolledError(RuntimeError):
    """Raised when verification is requested without enough enrollment data."""


# --------------------------------------------------------------------------- #
# Internal immutable model container
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Model:
    scaler: StandardScaler
    sd_eff: np.ndarray       # regularised deviation per feature
    active: np.ndarray       # 1.0 if the feature takes part in scoring
    weights: np.ndarray      # spec weight * active
    n: int


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class BiometricEngine:
    """Enroll genuine strokes, then score probe strokes against them."""

    def __init__(
        self,
        min_samples: int = 3,
        target_samples: int = 5,
        max_samples: int = 30,
        default_threshold: float = 60.0,
        score_scale: float = 1.8,
        z_cap: float = 4.0,
        prior_strength: float = 3.0,
    ) -> None:
        self.min_samples = int(min_samples)
        self.target_samples = int(target_samples)
        self.max_samples = int(max_samples)
        self.default_threshold = float(default_threshold)
        self.score_scale = float(score_scale)
        self.z_cap = float(z_cap)
        self.prior_strength = float(prior_strength)
        self._samples: List[np.ndarray] = []
        self._profiles: List[np.ndarray] = []
        self._model: Optional[_Model] = None

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def validate_features(raw: object) -> np.ndarray:
        """Return a float vector ordered like FEATURE_SPECS or raise."""
        if not isinstance(raw, dict):
            raise SampleValidationError("No movement features were received.")

        n_points = raw.get("n_points")
        try:
            n_points_f = float(n_points)
        except (TypeError, ValueError):
            raise SampleValidationError("Stroke is missing its point count.")
        if not math.isfinite(n_points_f) or n_points_f < MIN_POINTS:
            raise SampleValidationError(
                f"Too few data points ({int(n_points_f) if math.isfinite(n_points_f) else 0}"
                f" < {MIN_POINTS}). Drag slowly and continuously from start to target."
            )

        values: List[float] = []
        for spec in FEATURE_SPECS:
            v = raw.get(spec.key, spec.default)
            if v is None:
                raise SampleValidationError(f"Missing feature '{spec.key}'.")
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise SampleValidationError(f"Feature '{spec.key}' is not a number.")
            if not math.isfinite(v):
                raise SampleValidationError(f"Feature '{spec.key}' is not finite.")
            lo, hi = _RANGES[spec.key]
            if v < lo or v > hi:
                if spec.key == "duration_ms" and v < lo:
                    raise SampleValidationError(
                        f"Stroke too short ({v:.0f} ms). Perform the full movement "
                        f"(at least {lo:.0f} ms)."
                    )
                if spec.key == "path_length" and v < lo:
                    raise SampleValidationError(
                        "Stroke too short - it looks like an accidental click. "
                        "Drag the whole way to the target."
                    )
                raise SampleValidationError(
                    f"Feature '{spec.key}' out of range ({v:.3g})."
                )
            values.append(v)
        return np.asarray(values, dtype=float)

    @staticmethod
    def validate_profile(raw: object) -> Optional[np.ndarray]:
        """Speed profile is display-only; bad profiles are silently dropped."""
        if not isinstance(raw, (list, tuple)) or len(raw) != PROFILE_LEN:
            return None
        try:
            arr = np.asarray([float(x) for x in raw], dtype=float)
        except (TypeError, ValueError):
            return None
        if not np.all(np.isfinite(arr)) or np.any(arr < 0):
            return None
        return arr

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def _fit(self, X: np.ndarray, active_mask: Optional[np.ndarray] = None) -> _Model:
        n = X.shape[0]
        scaler = StandardScaler().fit(X)           # mean_ and population std
        sd_sample = scaler.scale_ * math.sqrt(n / (n - 1)) if n > 1 else np.zeros(X.shape[1])

        rel = np.array([s.rel_floor for s in FEATURE_SPECS])
        absf = np.array([s.abs_floor for s in FEATURE_SPECS])
        prior = rel * np.abs(scaler.mean_)
        m = self.prior_strength
        denom = max(n - 1, 0) + m
        var_eff = (max(n - 1, 0) * sd_sample ** 2 + m * prior ** 2) / denom
        sd_eff = np.maximum(np.sqrt(var_eff), absf)

        # Replace the scaler's std with the regularised one so that
        # scaler.transform() yields regularised z-scores.
        scaler.scale_ = sd_eff

        if active_mask is None:
            active_mask = self._active_mask(X)
        weights = np.array([s.weight for s in FEATURE_SPECS]) * active_mask
        return _Model(scaler=scaler, sd_eff=sd_eff, active=active_mask, weights=weights, n=n)

    @staticmethod
    def _active_mask(X: np.ndarray) -> np.ndarray:
        """Touch-only features are ignored when the device never varied them
        (e.g. a mouse reports constant pressure/radius)."""
        mask = np.ones(X.shape[1], dtype=float)
        for i, spec in enumerate(FEATURE_SPECS):
            if spec.group == "touch" and np.ptp(X[:, i]) < 1e-9:
                mask[i] = 0.0
        return mask

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _score_with(self, model: _Model, x: np.ndarray):
        z = model.scaler.transform(x.reshape(1, -1))[0]
        zc = np.clip(z, -self.z_cap, self.z_cap)
        wsum = float(model.weights.sum())
        if wsum <= 0:
            return 0.0, 0.0, z
        d = math.sqrt(float(np.sum(model.weights * zc ** 2)) / wsum)
        score = 100.0 * math.exp(-(d ** 2) / (2.0 * self.score_scale ** 2))
        return score, d, z

    def _loo_scores(self) -> List[float]:
        n = len(self._samples)
        if n < self.min_samples or self._model is None:
            return []
        X = np.vstack(self._samples)
        scores = []
        for i in range(n):
            rest = np.delete(X, i, axis=0)
            model = self._fit(rest, active_mask=self._model.active)
            s, _, _ = self._score_with(model, X[i])
            scores.append(s)
        return scores

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def count(self) -> int:
        return len(self._samples)

    @property
    def ready(self) -> bool:
        return self.count >= self.min_samples

    def reset(self) -> None:
        self._samples.clear()
        self._profiles.clear()
        self._model = None

    def enroll(self, features: object, profile: object = None) -> None:
        if self.count >= self.max_samples:
            raise SampleValidationError(
                f"Enrollment is full ({self.max_samples} samples). Reset to start over."
            )
        vec = self.validate_features(features)
        prof = self.validate_profile(profile)
        self._samples.append(vec)
        if prof is not None:
            self._profiles.append(prof)
        self._model = self._fit(np.vstack(self._samples))

    def verify(self, features: object, threshold: Optional[float] = None,
               profile: object = None) -> dict:
        if not self.ready or self._model is None:
            raise NotEnrolledError(
                f"Enroll at least {self.min_samples} samples first "
                f"({self.count} enrolled, {self.target_samples} recommended)."
            )
        thr = self.default_threshold if threshold is None else float(threshold)
        vec = self.validate_features(features)
        score, dist, z = self._score_with(self._model, vec)
        accepted = score >= thr
        prof = self.validate_profile(profile)

        mean = self._model.scaler.mean_
        rows = []
        for i, spec in enumerate(FEATURE_SPECS):
            active = bool(self._model.active[i])
            zi = float(z[i]) if active else 0.0
            az = abs(zi)
            if not active:
                verdict = "n/a"
            elif az <= 1.5:
                verdict = "match"
            elif az <= 2.5:
                verdict = "borderline"
            else:
                verdict = "differs"
            rows.append({
                "key": spec.key, "label": spec.label, "unit": spec.unit,
                "digits": spec.digits, "group": spec.group, "active": active,
                "value": float(vec[i]), "mean": float(mean[i]),
                "std": float(self._model.sd_eff[i]), "z": round(zi, 3),
                "weight": spec.weight if active else 0.0, "verdict": verdict,
            })

        result = {
            "accepted": bool(accepted),
            "decision": "ACCEPT" if accepted else "REJECT",
            "score": round(score, 2),
            "distance": round(dist, 3),
            "threshold": thr,
            "features": rows,
            "explanation": self._explain(rows, score, thr, accepted),
            "enrolled_count": self.count,
        }
        if prof is not None:
            result["profile"] = [round(float(v), 2) for v in prof]
        return result

    # ------------------------------------------------------------------ #
    # Explanations / status
    # ------------------------------------------------------------------ #
    def _explain(self, rows: List[dict], score: float, thr: float, accepted: bool) -> str:
        active = [r for r in rows if r["active"]]
        if not active:
            return "No active features to compare."
        within = sum(1 for r in active if abs(r["z"]) <= 2.0)
        if accepted:
            best = sorted(active, key=lambda r: abs(r["z"]))[:3]
            names = ", ".join(r["label"].lower() for r in best)
            return (
                f"Match score {score:.1f}% is at or above the {thr:.0f}% threshold. "
                f"{within} of {len(active)} behavioural features fall within 2 standard "
                f"deviations of the enrolled baseline; the closest agreement is in {names}."
            )
        worst = sorted(active, key=lambda r: -r["weight"] * min(abs(r["z"]), self.z_cap) ** 2)[:3]
        parts = []
        for r in worst:
            direction = "higher" if r["z"] > 0 else "lower"
            parts.append(
                f"{r['label'].lower()} is {abs(r['z']):.1f} sigma {direction} than baseline"
            )
        return (
            f"Match score {score:.1f}% is below the {thr:.0f}% threshold. Only {within} of "
            f"{len(active)} features fall within 2 standard deviations of the enrolled user. "
            f"Largest differences: " + "; ".join(parts) + "."
        )

    def status(self) -> dict:
        loo = self._loo_scores()
        suggested = self.default_threshold
        if loo:
            suggested = float(np.clip(round(min(loo) - 5.0), 35.0, 80.0))

        baseline = {}
        if self._model is not None:
            mean = self._model.scaler.mean_
            for i, spec in enumerate(FEATURE_SPECS):
                baseline[spec.key] = {
                    "mean": float(mean[i]),
                    "std": float(self._model.sd_eff[i]),
                    "active": bool(self._model.active[i]),
                }

        profile_mean = profile_std = None
        if self._profiles:
            P = np.vstack(self._profiles)
            profile_mean = [round(float(v), 2) for v in P.mean(axis=0)]
            profile_std = [round(float(v), 2) for v in P.std(axis=0)]

        return {
            "enrolled_count": self.count,
            "target_samples": self.target_samples,
            "min_samples": self.min_samples,
            "max_samples": self.max_samples,
            "ready": self.ready,
            "default_threshold": self.default_threshold,
            "suggested_threshold": suggested,
            "loo_scores": [round(s, 1) for s in loo],
            "baseline": baseline,
            "profile_mean": profile_mean,
            "profile_std": profile_std,
            "feature_specs": [
                {"key": s.key, "label": s.label, "unit": s.unit,
                 "digits": s.digits, "group": s.group, "weight": s.weight}
                for s in FEATURE_SPECS
            ],
        }
