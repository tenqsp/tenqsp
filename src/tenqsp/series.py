# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""A parameter given over time: ``tq.series(times, values, interpolate=)``.

A covariate that changes during a run (a body weight measured on several days, a dialysis
on/off flag): the model declares it as an ordinary parameter, and a scenario gives its
values over time. Between the given times the value follows one of three conventions:

- ``"next"`` (NONMEM, the default): a value applies over the interval that ends at its
  time, as a NONMEM record's covariates apply to the advance up to that record;
- ``"previous"`` (Monolix): the last value is carried forward;
- ``"linear"``: straight lines between the points.

Before the first time the first value holds, after the last time the last value.
"""

from __future__ import annotations

import numpy as np

INTERPOLATE = ("next", "previous", "linear")


class series:
    """A parameter's values over time; give it as ``params={"WT": tq.series(...)}``.

    ``times`` increasing (at least one), ``values`` one per time. ``interpolate``: ``"next"``
    (default; NONMEM: a value holds over the interval ending at its time), ``"previous"``
    (Monolix: the last value carried forward) or ``"linear"``. The value at a given time is
    that point's own value for every convention."""

    __slots__ = ("times", "values", "interpolate")

    def __init__(self, times, values, interpolate: str = "next"):
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        if interpolate not in INTERPOLATE:
            raise ValueError(
                f"interpolate must be one of {', '.join(map(repr, INTERPOLATE))}, "
                f"not {interpolate!r}."
            )
        if t.size == 0:
            raise ValueError("A series needs at least one time.")
        if not np.all(np.isfinite(t)):
            raise ValueError("A series' times must be finite numbers.")
        if np.any(np.diff(t) <= 0):
            raise ValueError("A series' times must be strictly increasing.")
        if not isinstance(values, np.ndarray) and not hasattr(values, "shape"):
            values = np.asarray(values, dtype=np.float64)
        if np.shape(values) != t.shape:
            raise ValueError(
                f"A series needs one value per time: {t.size} times, {np.size(values)} values."
            )
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "values", values)  # may be traced (derivatives)
        object.__setattr__(self, "interpolate", interpolate)

    def __setattr__(self, name, value):
        raise AttributeError("A series is immutable; make a new one.")

    def __repr__(self) -> str:
        v = np.asarray(self.values).tolist() if not _traced(self.values) else "<traced>"
        return f"series({self.times.tolist()}, {v}, interpolate={self.interpolate!r})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, series) or _traced(self.values) or _traced(other.values):
            return NotImplemented if not isinstance(other, series) else False
        return (
            self.interpolate == other.interpolate
            and np.array_equal(self.times, other.times)
            and np.array_equal(np.asarray(self.values), np.asarray(other.values))
        )

    __hash__ = None

    def to_dict(self) -> dict:
        return {
            "series": {
                "times": self.times.tolist(),
                "values": np.asarray(self.values, dtype=np.float64).tolist(),
                "interpolate": self.interpolate,
            }
        }

    @classmethod
    def from_dict(cls, d) -> series:
        s = d["series"]
        return cls(s["times"], s["values"], s.get("interpolate", "next"))

    def at(self, t):
        """The value at time(s) ``t`` (numpy; the conventions above)."""
        t = np.asarray(t, dtype=np.float64)
        T, V = self.times, np.asarray(self.values, dtype=np.float64)
        if self.interpolate == "linear":
            return np.interp(t, T, V)
        if self.interpolate == "next":  # the first point at or after t
            i = np.searchsorted(T, t, side="left")
        else:  # the last point at or before t
            i = np.searchsorted(T, t, side="right") - 1
        return V[np.clip(i, 0, T.size - 1)]

    def pieces(self, t0: float, t1: float):
        """The run ``[t0, t1]`` cut where the value changes: ``(start, index, slope)`` per
        piece, in order, with ``index`` the point whose value (``"next"``/``"previous"``)
        or line (``"linear"``: from point ``index`` at its time, ``slope`` per time) holds
        from ``start`` on. The first piece starts at ``t0``."""
        T, n = self.times, self.times.size
        if self.interpolate == "next":
            # (T[i-1], T[i]] has value i; the change to i+1 happens just after T[i]
            first = int(np.clip(np.searchsorted(T, t0, side="left"), 0, n - 1))
            out = [(t0, first, False)]
            out += [(float(T[i]), i + 1, False) for i in range(first, n - 1) if t0 <= T[i] < t1]
            return out
        if self.interpolate == "previous":
            first = int(np.clip(np.searchsorted(T, t0, side="right") - 1, 0, n - 1))
            out = [(t0, first, False)]
            out += [(float(T[i]), i, False) for i in range(first + 1, n) if t0 < T[i] < t1]
            return out
        # linear: flat before T[0], line i on [T[i], T[i+1]), flat after T[-1]
        out = []
        k = int(np.searchsorted(T, t0, side="right") - 1)  # -1: before the first point
        out.append((t0, k, True))
        out += [(float(T[i]), i, True) for i in range(max(k + 1, 0), n) if t0 < T[i] < t1]
        return out


def _traced(v) -> bool:
    try:
        import jax

        return isinstance(v, jax.core.Tracer)
    except Exception:  # pragma: no cover
        return False


def split(cm, params, t0: float):
    """``params`` with every series replaced by its value at ``t0`` (what the initial
    conditions read), and the series by parameter: ``{name: (theta index, series)}``."""
    if not params:
        return params, {}
    found = {k: v for k, v in params.items() if isinstance(v, series)}
    if not found:
        return params, {}
    scalar = {p.name for p in cm.ir.params if p.over is None}
    out = {}
    for name, s in found.items():
        if name not in cm.params.index:
            raise KeyError(f"No parameter named '{name}' to give over time.")
        if name not in scalar:
            raise ValueError(
                f"'{name}' has one value per cell; a series gives one number at each time."
            )
        if name in cm.assigned_params:
            raise ValueError(
                f"'{name}' is set by an event; it cannot also be given over time (each would "
                "overwrite the other)."
            )
        if name in cm.read_once:
            raise ValueError(
                f"'{name}' is read once per run, by {cm.read_once[name]}; it cannot be given "
                "over time."
            )
        if s.interpolate == "linear" and name not in getattr(cm, "linear_series", ()):
            raise ValueError(
                f"'{name}' is given as a linear series: compile with "
                f"m.compile(linear_series=['{name}']) (m.solve and simulators do it for you)."
            )
        out[name] = (cm.params.index[name].start, s)
    plain = {k: (float(np.asarray(v.at(t0))) if isinstance(v, series) else v)
             for k, v in params.items()}  # fmt: skip
    return plain, out


def frozen(params, t: float):
    """``params`` with every series held at its value at ``t`` (a one-point series of the same
    kind, so a line keeps its slots, with slope zero): the parameters of a steady state's
    cycle at ``t``, a hypothetical history with the parameters as they are at ``t``."""
    if not params or not any(isinstance(v, series) for v in params.values()):
        return params
    return {k: (series([t], [float(np.asarray(v.at(t)))], v.interpolate)
                if isinstance(v, series) else v)
            for k, v in params.items()}  # fmt: skip


def change_times(found, t0: float, t1: float) -> list[float]:
    """Where any series changes inside ``(t0, t1)``: segment boundaries."""
    return sorted({p for _, s in found.values() for p, _, _ in s.pieces(t0, t1) if t0 < p < t1})


def segment_values(cm, found, a: float, b: float):
    """``(index, value)`` pairs to put in theta for the segment ``(a, b)`` (no change inside):
    a step series' value there; a linear one's value at ``a``, its slope and ``a`` (the line
    ``value + slope * (t - a)``, ``CompiledModel.linear_series``)."""
    mid = 0.5 * (a + b)
    out = []
    slots = getattr(cm.plan, "series_slots", {})
    for name, (i, s) in found.items():
        if s.interpolate != "linear":
            out.append((i, float(np.asarray(s.at(mid)))))
            continue
        out.append((i, float(np.asarray(s.at(a)))))
        T, V = s.times, np.asarray(s.values, dtype=np.float64)
        k = int(np.searchsorted(T, mid, side="right") - 1)
        slope = (V[k + 1] - V[k]) / (T[k + 1] - T[k]) if 0 <= k < T.size - 1 else 0.0
        out += [(slots[name][0], float(slope)), (slots[name][1], float(a))]
    return out


def linear_names(param_sets) -> tuple[str, ...]:
    """The parameters given as linear series in any of ``param_sets`` (dicts or None)."""
    return tuple(sorted({k for ps in param_sets if ps for k, v in ps.items()
                         if isinstance(v, series) and v.interpolate == "linear"}))  # fmt: skip
