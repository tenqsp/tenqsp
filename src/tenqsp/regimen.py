# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Dosing regimens given at simulation time (design decisions 2026-10-24).

A ``Regimen`` is a list of boluses and zero-order infusions, each into a compartment,
one element of a field (every axis fixed), or a field over continuous axes with a shape
saying where the amount goes (``shape=tq.point("g", at=0)``, as an initial value's shape).
It is a value, separate from the model: a regimen given to a simulation **replaces** the
doses written in the model, never adds to them. An empty ``Regimen()`` means no doses at all.

- ``tq.bolus("depot", 100, times=[0, 12])`` or ``start=0, every=12, n=7``;
- ``tq.infusion("centr", rate=50, duration=2, start=48)``: give two of ``rate``, ``amount``
  and ``duration`` (as NONMEM's RATE/AMT);
- ``a + b`` combines regimens; ``tq.regimen_from_table(df)`` reads NONMEM-style columns;
- ``steady=True`` on a repeated dose starts it at steady state (NONMEM's SS=1),
  ``steady="add"`` adds the steady state to the state there (SS=2), and ``tq.reset(at=48)``
  puts the state back to its starting values (EVID 3); see ``tenqsp.steady``.

Amounts are amounts: into a place with a volume (or a weighted field) the value rises by
amount / volume, as for ``m.dose``.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

Where = tuple[tuple[str, str], ...]

_TARGET = re.compile(r"\s*([A-Za-z_]\w*)\s*(?:\[([^\]]*)\])?\s*")


@dataclasses.dataclass(frozen=True)
class Bolus:
    """``amount`` into ``target`` (sliced by ``where``) at ``time``."""

    target: str
    time: float
    amount: float
    where: Where = ()
    shape: str | None = None  # into a field over continuous axes: how the amount is spread
    steady: str | None = None  # "replace" (SS=1) or "add" (SS=2): the first dose of a
    # regimen given at steady state, repeated every ``interval``
    interval: float | None = None

    def __post_init__(self):  # every way in (tq.bolus, JSON, a table) is checked here
        _check_event(self, time=self.time, amount=self.amount)
        _check_steady(self)


@dataclasses.dataclass(frozen=True)
class Infusion:
    """``rate`` (amount per time) into ``target`` from ``start`` for ``duration``.

    With ``model="duration"`` (NONMEM's RATE -2) or ``model="rate"`` (RATE -1), ``total``
    is the amount and the model sets the duration (or the rate) when it is run: ``duration``
    and ``rate`` are then None. ``formula`` (from a model's dose line ``: 100 over D1``):
    the duration is this formula of parameters, not the place's ``duration``."""

    target: str
    start: float
    duration: float | None
    rate: float | None
    where: Where = ()
    shape: str | None = None  # into a field over continuous axes: how the rate is spread
    steady: str | None = None  # as for a bolus
    interval: float | None = None
    model: str | None = None  # "duration" or "rate": set by the model when it is run
    total: float | None = None  # the amount of an infusion whose duration or rate is set so
    formula: str | None = None

    def __post_init__(self):
        if self.model is None:
            if self.total is not None or self.formula is not None:
                raise ValueError(
                    "An infusion's total and formula are given only with model='duration' "
                    "or 'rate'."
                )
            _check_event(self, start=self.start, duration=self.duration, rate=self.rate)
            if not self.duration > 0:
                raise ValueError(f"An infusion duration must be > 0, not {self.duration:g}.")
        else:
            if self.model not in ("duration", "rate"):
                raise ValueError(
                    f"An infusion's model is 'duration' (RATE -2) or 'rate' (RATE -1), not "
                    f"{self.model!r}."
                )
            if self.duration is not None or self.rate is not None:
                raise ValueError(
                    f"An infusion whose {self.model} the model sets gives its amount (total) "
                    "only, not its duration or rate."
                )
            if self.formula is not None and (
                self.model != "duration" or not isinstance(self.formula, str)
            ):
                raise ValueError("An infusion's formula is a duration (model='duration').")
            _check_event(self, start=self.start, total=self.total)
            if self.model == "rate" and not self.total > 0:
                raise ValueError(
                    "An infusion whose rate the model sets needs an amount > 0 (its duration "
                    f"is amount / rate), not {self.total:g}."
                )
        _check_steady(self)
        if (
            self.steady is not None
            and self.model is None
            and self.duration > self.interval * (1 + 1e-12)
        ):
            raise ValueError(
                f"An infusion at steady state lasts at most its interval: duration "
                f"{self.duration:g} > interval {self.interval:g}."
            )

    @property
    def time(self) -> float:  # when it is given (as a bolus's time)
        return self.start

    @property
    def stop(self) -> float:
        self._numbers("stop")
        return self.start + self.duration

    @property
    def amount(self) -> float:
        if self.model is not None:
            return self.total
        return self.rate * self.duration

    def _numbers(self, what: str) -> None:
        if self.model is not None:
            raise ValueError(
                f"The {what} of an infusion whose {self.model} the model sets is known only "
                "when the model is run."
            )


@dataclasses.dataclass(frozen=True)
class Reset:
    """At ``time`` the state goes back to the run's starting values (NONMEM's EVID 3)."""

    time: float

    def __post_init__(self):
        v = self.time
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise TypeError(f"A reset time must be a number, not {v!r}.")
        if not math.isfinite(v):
            raise ValueError(f"A reset time must be finite, not {v!r}.")
        object.__setattr__(self, "time", float(v))


class Regimen:
    """Boluses, infusions and resets; combine with ``+``. ``Regimen()`` is no doses."""

    def __init__(self, events: Iterable[Bolus | Infusion | Reset] = ()):
        events = tuple(events)
        for e in events:
            if not isinstance(e, (Bolus, Infusion, Reset)):
                raise TypeError(f"A regimen holds boluses, infusions and resets, not {e!r}.")
        self.events: tuple[Bolus | Infusion | Reset, ...] = tuple(
            sorted(events, key=lambda e: e.time)
        )

    def __add__(self, other: Regimen) -> Regimen:
        if not isinstance(other, Regimen):
            return NotImplemented
        return Regimen(self.events + other.events)

    def __iter__(self):
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    def __eq__(self, other) -> bool:
        return isinstance(other, Regimen) and self.events == other.events

    def __hash__(self) -> int:
        return hash(self.events)

    @property
    def boluses(self) -> tuple[Bolus, ...]:
        return tuple(e for e in self.events if isinstance(e, Bolus))

    @property
    def infusions(self) -> tuple[Infusion, ...]:
        return tuple(e for e in self.events if isinstance(e, Infusion))

    @property
    def resets(self) -> tuple[Reset, ...]:
        return tuple(e for e in self.events if isinstance(e, Reset))

    @property
    def cuts(self) -> bool:
        """Whether the regimen has a reset or a dose at steady state (the run is then cut
        into pieces there, ``tenqsp.steady``)."""
        return any(isinstance(e, Reset) or e.steady is not None for e in self.events)

    def plain(self) -> Regimen:
        """The doses alone, as ordinary doses: no resets, no steady-state flags."""
        return Regimen(
            dataclasses.replace(e, steady=None, interval=None)
            for e in self.events
            if not isinstance(e, Reset)
        )

    def __repr__(self) -> str:
        if not self.events:
            return "Regimen() (no doses)"
        lines = []
        for e in self.events:
            if isinstance(e, Reset):
                lines.append(f"  reset at t = {e.time:g}")
                continue
            tgt = _target_text(e.target, e.where) + (f" spread as {e.shape}" if e.shape else "")
            ss = ""
            if e.steady == "replace":
                ss = f", at steady state (every {e.interval:g})"
            elif e.steady == "add":
                ss = f", its steady state added (every {e.interval:g})"
            if isinstance(e, Bolus):
                lines.append(f"  bolus {e.amount:g} into {tgt} at t = {e.time:g}{ss}")
            elif e.model is not None:
                set_by = f"{e.model} set by the model"
                if e.formula is not None:
                    set_by = f"duration {e.formula}"
                lines.append(
                    f"  infusion of {e.total:g} into {tgt} from t = {e.start:g}, its {set_by}{ss}"
                )
            else:
                lines.append(
                    f"  infusion {e.rate:g}/time into {tgt} from t = {e.start:g} for "
                    f"{e.duration:g} (amount {e.amount:g}){ss}"
                )
        return "Regimen:\n" + "\n".join(lines)

    # ------------------------------------------------------------------ JSON
    def to_list(self) -> list[dict]:
        out = []
        for e in self.events:
            if isinstance(e, Reset):
                out.append({"kind": "reset", "time": e.time})
                continue
            d = dataclasses.asdict(e)
            d["kind"] = "bolus" if isinstance(e, Bolus) else "infusion"
            d["where"] = [list(p) for p in e.where]
            for key in ("shape", "steady", "interval", "model", "total", "formula"):
                if key in d and d[key] is None:
                    del d[key]
            if d.get("model") is not None:  # set by the model when it is run
                del d["duration"], d["rate"]
            out.append(d)
        return out

    @classmethod
    def from_list(cls, items: Sequence[Mapping]) -> Regimen:
        events = []
        for item in items:
            d = dict(item)
            kind = d.pop("kind", None)
            d["where"] = tuple(tuple(p) for p in d.get("where", ()))
            if kind == "bolus":
                events.append(Bolus(**d))
            elif kind == "infusion":
                if d.get("model") is not None:
                    d.setdefault("duration", None)
                    d.setdefault("rate", None)
                events.append(Infusion(**d))
            elif kind == "reset":
                d.pop("where", None)
                events.append(Reset(**d))
            else:
                raise ValueError(
                    f"A regimen entry needs kind 'bolus', 'infusion' or 'reset', not {kind!r}."
                )
        return cls(events)


def bolus(
    target, amount, *, times=None, start=None, every=None, n=None, shape=None, steady=None
) -> Regimen:
    """Bolus doses: ``bolus("depot", 100, times=[0, 12])``, or repeated,
    ``bolus("depot", 100, start=0, every=12, n=7)`` (seven doses). ``amount`` is one number
    for every time or one per time. The target is a compartment, or one element of a field:
    ``C.at(organ="gut", sub="vascular")`` or ``"C[organ=gut, sub=vascular]"``, or a field over
    continuous axes with ``shape``, which spreads each amount as an initial value's shape
    does: ``bolus("G", 100, times=[0, 12], shape=tq.point("g", at=0))``.

    ``steady=True`` (NONMEM's SS=1): at the first time the state is replaced by the steady
    state this dose reaches when given every ``every`` forever (just before a dose), then
    the doses go on; what came before is forgotten. ``steady="add"`` (SS=2): that steady
    state, minus the run's starting values, is added to the state there instead. The steady
    state stands for the dosing history: an output read just before the dose there
    (``tq.before``) is its trough. With ``steady``, ``n`` may be left out (one dose, at
    steady state)."""
    name, where = _target(target)
    shape = _shape_text(shape)
    mode = _steady_mode(steady, times, every, "bolus")
    ts = _times(times, start, every, 1 if (mode and n is None) else n, "bolus")
    amounts = _per_time(amount, len(ts), "bolus amount")
    for a in amounts:
        if a < 0:
            raise ValueError(f"A bolus amount must be >= 0, not {a:g}.")
    return Regimen(
        Bolus(name, t, a, where, shape, *((mode, float(every)) if mode and k == 0 else ()))
        for k, (t, a) in enumerate(zip(ts, amounts, strict=True))
    )


def reset(*, at) -> Regimen:
    """Resets: at each time in ``at`` (a number or a list) the state goes back to the run's
    starting values (the model's own, with a scenario's ``initial=``), parameters set by
    events go back to their starting values and ``once`` events may fire again (NONMEM's
    EVID 3). Doses at the same time are given after the reset (EVID 4:
    ``tq.reset(at=48) + tq.bolus("depot", 100, times=[48])``). Doses given before a reset
    are forgotten, including the rest of an infusion running then and a dose whose lag
    has not yet brought it in."""
    times = [_num(t, "reset time") for t in np.ravel(at)]
    if not times:
        raise ValueError("tq.reset: at= is empty.")
    return Regimen(Reset(t) for t in times)


def infusion(
    target,
    *,
    rate=None,
    amount=None,
    duration=None,
    start=None,
    times=None,
    every=None,
    n=None,
    shape=None,
    steady=None,
) -> Regimen:
    """Zero-order infusions: give two of ``rate`` (amount per time), ``amount`` and
    ``duration``, e.g. ``infusion("centr", rate=50, duration=2, start=48)``. Repeated:
    ``start=0, every=24, n=5``, or ``times=[...]`` (the start of each). Into a field over
    continuous axes, ``shape`` spreads the rate as for ``bolus``. ``steady=True`` or
    ``"add"``: the first infusion at steady state, as for ``bolus`` (its duration at most
    ``every``).

    ``duration="model"`` (NONMEM's RATE -2): the amount is kept and the duration is the
    target's ``duration`` in the model (``duration centr = D1``), read when it is run; the
    rate is amount / duration. ``rate="model"`` (RATE -1): the rate is the target's
    ``rate`` (``rate centr = R1``) and the duration amount / rate. Either way give
    ``amount``; the infusion's end moves with the parameter, as a lag moves a dose."""
    name, where = _target(target)
    shape = _shape_text(shape)
    mode = _steady_mode(steady, times, every, "infusion")
    if mode and n is None:
        n = 1
    set_by = [k for k, v in (("duration", duration), ("rate", rate)) if _is_model(v)]
    if set_by:
        other = rate if set_by == ["duration"] else duration
        if len(set_by) == 2 or amount is None or other is not None:
            raise ValueError(
                f"An infusion with {set_by[0]}='model' takes amount= and nothing else of "
                "rate, amount and duration: tq.infusion('centr', amount=100, "
                f"{set_by[0]}='model')."
            )
        if times is None and every is None and n is None:
            ts = [0.0 if start is None else _num(start, "infusion start")]
        else:
            ts = _times(times, start, every, n, "infusion")
        total = _num(amount, "infusion amount")
        return Regimen(
            Infusion(
                name,
                t,
                None,
                None,
                where,
                shape,
                *((mode, float(every)) if mode and k == 0 else (None, None)),
                model=set_by[0],
                total=total,
            )  # fmt: skip
            for k, t in enumerate(ts)
        )
    for what, v in (("duration", duration), ("rate", rate), ("amount", amount)):
        if isinstance(v, str):
            raise ValueError(
                f"An infusion {what} is a number"
                + ("" if what == "amount" else f" or 'model' (set by the model), not {v!r}.")
                + (f", not {v!r}." if what == "amount" else "")
            )
    three = (("rate", rate), ("amount", amount), ("duration", duration))
    given = [k for k, v in three if v is not None]
    if len(given) != 2:
        raise ValueError(
            "An infusion needs exactly two of rate, amount and duration; got "
            f"{sorted(given) or 'none'}."
        )
    if times is None and every is None and n is None:
        ts = [0.0 if start is None else _num(start, "infusion start")]
    else:
        ts = _times(times, start, every, n, "infusion")
    if duration is None:
        rate_v, amount_v = _num(rate, "infusion rate"), _num(amount, "infusion amount")
        if rate_v <= 0:
            raise ValueError(
                f"An infusion rate must be > 0 when the duration follows, not {rate_v:g}."
            )
        duration_v = amount_v / rate_v
    else:
        duration_v = _num(duration, "infusion duration")
        if rate is not None:
            rate_v = _num(rate, "infusion rate")
        else:
            rate_v = _num(amount, "infusion amount") / duration_v
    if not duration_v > 0:
        raise ValueError(f"An infusion duration must be > 0, not {duration_v:g}.")
    if rate_v < 0:
        raise ValueError(f"An infusion rate must be >= 0, not {rate_v:g}.")
    return Regimen(
        Infusion(
            name,
            t,
            duration_v,
            rate_v,
            where,
            shape,
            *((mode, float(every)) if mode and k == 0 else ()),
        )  # fmt: skip
        for k, t in enumerate(ts)
    )


def _is_model(v) -> bool:
    return isinstance(v, str) and v == "model"


def _steady_mode(steady, times, every, what: str) -> str | None:
    """``steady=``: None/False (no), True ("replace", SS=1) or "add" (SS=2)."""
    if steady is None or steady is False:
        return None
    if steady is True:
        mode = "replace"
    elif steady == "add":
        mode = "add"
    else:
        raise ValueError(f"{what}: steady= is True (SS=1) or 'add' (SS=2), not {steady!r}.")
    if every is None or times is not None:
        raise ValueError(
            f"{what}: steady= needs the dosing interval: give start= and every= (and n=, "
            "the number of doses, or leave it out for one dose at steady state)."
        )
    return mode


def _check_steady(event) -> None:
    if event.steady is None:
        if event.interval is not None:
            raise ValueError("A dose's interval is given only with steady='replace' or 'add'.")
        return
    if event.steady not in ("replace", "add"):
        raise ValueError(f"A dose's steady is 'replace' or 'add', not {event.steady!r}.")
    v = event.interval
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"A dose at steady state needs its interval (a number), not {v!r}.")
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"A steady-state interval must be > 0 and finite, not {v!r}.")
    object.__setattr__(event, "interval", float(v))


def _shape_text(shape) -> str | None:
    """A shape as text: ``tq.point("g", at=0)`` (a formula) or the same written as text."""
    if shape is None:
        return None
    text = getattr(shape, "text", shape)
    if not isinstance(text, str) or not text.strip():
        raise TypeError(f"shape= takes a shape such as tq.point('g', at=0), not {shape!r}.")
    return text.strip()


def regimen_from_table(table, *, targets: Mapping | None = None) -> Regimen:
    """A regimen from NONMEM-style dose records: a pandas DataFrame or a mapping of columns.

    Columns (case-insensitive): ``TIME``, ``AMT``, ``CMT`` (a compartment name, or a number
    mapped by ``targets={1: "depot", 2: "centr"}``); optional ``RATE`` (0 or missing: a
    bolus; > 0: an infusion of AMT at that rate), ``DUR`` (an infusion of AMT over DUR),
    ``ADDL`` and ``II`` (additional doses every II), ``SS`` (1: the dose at steady state,
    the state replaced; 2: its steady state added; needs II), ``EVID`` (1 is a dose; 0 and
    2 are not; 3 a reset; 4 a reset and a dose) and ``MDV``. Rows with AMT missing or 0 are
    not doses. Other columns (``DV``, covariates) are not read.

    ``RATE`` -1 is an infusion of AMT whose rate the model sets (``rate CMT = …``,
    ``tq.infusion(..., rate="model")``) and -2 one whose duration it sets (``duration CMT =
    …``).

    Not supported, so refused rather than read differently: SS with II 0 (a constant
    infusion at steady state), SS on a row that is not a dose, several subjects (ID with
    more than one value: one regimen per subject), a fractional ADDL, both RATE and DUR on
    one row, and a RATE below 0 other than -1 and -2 (or with a DUR)."""
    cols = _columns(table)
    need = {"TIME", "AMT", "CMT"} - set(cols)
    if need:
        raise ValueError(f"A dose table needs the columns {sorted(need)}; it has {sorted(cols)}.")
    if "ID" in cols and len({str(v) for v in cols["ID"]}) > 1:
        raise ValueError(
            "The dose table has several subjects (ID); read it with tq.regimens_from_table "
            "(one regimen per subject), or give one subject's rows at a time."
        )
    nrow = len(cols["TIME"])
    out = Regimen()
    for i in range(nrow):
        row = {k: v[i] for k, v in cols.items()}
        evid = _cell(row.get("EVID"))
        if evid is not None and evid not in (0, 1, 2, 3, 4):
            raise ValueError(f"Row {i}: EVID {evid:g} is not one of 0, 1, 2, 3 and 4.")
        if evid in (3, 4):
            out = out + reset(at=float(row["TIME"]))
        ss = _cell(row.get("SS")) or 0
        if ss not in (0, 1, 2):
            raise ValueError(f"Row {i}: SS {ss:g} is not 0, 1 or 2.")
        amt = _cell(row.get("AMT"))
        dose = amt is not None and amt != 0 and evid in (None, 1, 4)
        if ss and not dose:
            raise ValueError(
                f"Row {i}: SS {ss:g} on a row that is not a dose (AMT missing or 0, or an "
                "EVID other than 1 and 4); a steady state needs the dose it repeats."
            )
        if not dose:
            continue
        cmt = row["CMT"]
        if isinstance(cmt, str) and not cmt.strip().lstrip("-").isdigit():
            target = cmt.strip()
        else:
            key = int(float(cmt))
            if targets is None or key not in targets:
                raise ValueError(
                    f"Row {i}: CMT {key} is a number; say which place it is with "
                    f"targets={{{key}: 'name', ...}}."
                )
            target = targets[key]
        t = float(row["TIME"])
        addl, ii = _cell(row.get("ADDL")) or 0, _cell(row.get("II")) or 0
        if addl and not ii > 0:
            raise ValueError(f"Row {i}: ADDL {addl:g} needs II > 0.")
        if addl != int(addl) or addl < 0:
            raise ValueError(f"Row {i}: ADDL must be a whole number >= 0, not {addl:g}.")
        if ss and not ii > 0:
            raise ValueError(
                f"Row {i}: SS {ss:g} needs II > 0 (SS with II 0, a constant infusion at "
                "steady state, is not supported)."
            )
        steady = {0: None, 1: True, 2: "add"}[int(ss)]
        rate, dur = _cell(row.get("RATE")), _cell(row.get("DUR"))
        if rate is not None and rate < 0 and rate not in (-1, -2):
            raise ValueError(
                f"Row {i}: RATE {rate:g}: a negative RATE is -1 (the rate set by the model, "
                "'rate CMT = …') or -2 (the duration set by the model, 'duration CMT = …')."
            )
        if rate in (-1, -2):
            if dur:
                raise ValueError(
                    f"Row {i}: RATE {rate:g} sets the infusion from the model; leave DUR out "
                    f"(DUR {dur:g})."
                )
            set_by = {"rate": "model"} if rate == -1 else {"duration": "model"}
            if steady is not None:
                rep = {"start": t, "every": ii, "n": int(addl) + 1, "steady": steady}
            else:
                rep = {"times": [t + k * ii for k in range(int(addl) + 1)]}
            out = out + infusion(target, amount=amt, **set_by, **rep)
            continue
        if rate and dur:
            raise ValueError(f"Row {i}: give RATE or DUR, not both (RATE {rate:g}, DUR {dur:g}).")
        if steady is not None:  # the dose and ADDL more, every II, the first at steady state
            rep = {"start": t, "every": ii, "n": int(addl) + 1, "steady": steady}
        else:
            rep = {"times": [t + k * ii for k in range(int(addl) + 1)]}
        if rate:
            out = out + infusion(target, amount=amt, rate=rate, **rep)
        elif dur:
            out = out + infusion(target, amount=amt, duration=dur, **rep)
        else:
            out = out + bolus(target, amt, **rep)
    return out


def regimens_from_table(table, *, targets: Mapping | None = None) -> dict[object, Regimen]:
    """One regimen per subject from NONMEM-style dose records with an ``ID`` column:
    ``{ID: Regimen}``, in the order the subjects first appear. Each subject's rows are read
    by ``regimen_from_table`` (same columns, same rules); a subject with no dose rows (only
    observations) gets an empty regimen. A whole-number ID is given as an ``int``."""
    cols = _columns(table)
    if "ID" not in cols:
        raise ValueError(
            "regimens_from_table needs an ID column; for one subject use regimen_from_table."
        )
    rows: dict[object, list[int]] = {}
    for i, v in enumerate(cols["ID"]):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            raise ValueError(f"Row {i}: the ID is missing.")
        rows.setdefault(_subject(v), []).append(i)
    return {
        sid: regimen_from_table({k: [v[i] for i in idx] for k, v in cols.items()}, targets=targets)
        for sid, idx in rows.items()
    }


def _subject(v):
    """An ID as a dictionary key: 3, 3.0 and numpy's 3 are the same subject (``3``)."""
    if isinstance(v, (bool, np.bool_)):
        return v
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return int(v)
    return v.item() if isinstance(v, np.generic) else v


# ----------------------------------------------------------------------------- helpers


def _target(x) -> tuple[str, Where]:
    """A target: a name, a model handle (``.name``), a slice (``C.at(...)``), or text
    ``"C[organ=gut, sub=vascular]"``."""
    if hasattr(x, "field") and hasattr(x, "where"):  # a Slice
        return x.field, tuple(x.where)
    if hasattr(x, "name") and not isinstance(x, str):
        return x.name, ()
    if isinstance(x, str):
        m = _TARGET.fullmatch(x)
        if not m:
            raise ValueError(
                f"Cannot read the dose target {x!r}; write a name or C[axis=label, ...]."
            )
        where = []
        for part in filter(None, (p.strip() for p in (m.group(2) or "").split(","))):
            if "=" not in part:
                raise ValueError(f"Dose target {x!r}: inside brackets write axis=label.")
            a, lab = (s.strip() for s in part.split("=", 1))
            where.append((a, lab))
        return m.group(1), tuple(where)
    raise TypeError(f"A dose target is a name, a model handle or a slice, not {x!r}.")


def _target_text(name: str, where: Where) -> str:
    return name + (f"[{', '.join(f'{a}={b}' for a, b in where)}]" if where else "")


def _num(x, what: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"The {what} must be a number, not {x!r}.") from None
    if not math.isfinite(v):
        raise ValueError(f"The {what} must be finite, not {v}.")
    return v


def _times(times, start, every, n, what: str) -> list[float]:
    if times is not None:
        if any(x is not None for x in (start, every, n)):
            raise ValueError(f"{what}: give times=, or start=, every= and n=, not both.")
        ts = [_num(t, f"{what} time") for t in np.ravel(times)]
        if not ts:
            raise ValueError(f"{what}: times= is empty.")
        return ts
    if every is None and n is None:
        if start is None:
            raise ValueError(f"{what}: give times=[...], or start=, every= and n=.")
        return [_num(start, f"{what} start")]
    if every is None or n is None:
        raise ValueError(f"{what}: repeated doses need both every= and n= (and start=, default 0).")
    every_v = _num(every, f"{what} interval")
    if not every_v > 0:
        raise ValueError(f"{what}: every= must be > 0, not {every_v:g}.")
    if int(n) != n or n < 1:
        raise ValueError(f"{what}: n= is the number of doses, a whole number >= 1, not {n!r}.")
    t0 = 0.0 if start is None else _num(start, f"{what} start")
    return [t0 + k * every_v for k in range(int(n))]


def _per_time(x, n: int, what: str) -> list[float]:
    if isinstance(x, (Sequence, np.ndarray)) and not isinstance(x, str):
        vals = [_num(v, what) for v in np.ravel(x)]
        if len(vals) != n:
            raise ValueError(f"{what}: {len(vals)} values for {n} times; give one or one per time.")
        return vals
    return [_num(x, what)] * n


def _columns(table) -> dict[str, list]:
    if hasattr(table, "columns") and hasattr(table, "to_dict"):  # a pandas DataFrame
        data = {str(c): list(table[c]) for c in table.columns}
    elif isinstance(table, Mapping):
        data = {str(k): list(v) for k, v in table.items()}
    else:
        raise TypeError("regimen_from_table takes a pandas DataFrame or a mapping of columns.")
    out = {}
    for k, v in data.items():
        if k.upper() in out:
            raise ValueError(f"Column {k!r} appears twice (columns are case-insensitive).")
        out[k.upper()] = v
    lengths = {len(v) for v in out.values()}
    if len(lengths) > 1:
        raise ValueError("The columns of a dose table must have the same length.")
    return out


def _check_event(event, **numbers) -> None:
    """A dose's fields: a target name, finite numbers, no negative amount or rate."""
    kind = type(event).__name__.lower()
    if not isinstance(event.target, str) or not event.target:
        raise TypeError(f"A {kind} target must be a name, not {event.target!r}.")
    for name, v in numbers.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise TypeError(f"A {kind} {name} must be a number, not {v!r}.")
        if not math.isfinite(v):
            raise ValueError(f"A {kind} {name} must be finite, not {v!r}.")
        if name in ("amount", "rate", "total") and v < 0:
            raise ValueError(f"A {kind} {name} must be >= 0, not {v:g}.")
        object.__setattr__(event, name, float(v))


def _cell(x):
    """A numeric cell, or None if missing (None, NaN, '.' as in NONMEM files)."""
    if x is None or (isinstance(x, str) and x.strip() in ("", ".")):
        return None
    v = float(x)
    return None if math.isnan(v) else v


# ----------------------------------------------------------------------- outputs at doses

AT_DOSE = ("after", "before", "both")


def check_at_dose(at_dose) -> None:
    """Refuse an ``at_dose`` that is not one of ``AT_DOSE``."""
    if at_dose not in AT_DOSE:
        raise ValueError(
            f"at_dose must be one of {', '.join(map(repr, AT_DOSE))}, not {at_dose!r}."
        )


DOSE_TIME_RTOL = 1e-9  # a grid time this close to a dose time is taken as the dose time


class before(float):  # noqa: N801 - reads as a marker in times=[...]
    """An output time read just **before** the doses there: ``times=[0, tq.before(12), 12]``
    gives the trough and the peak at 12. A time within about 1e-9 (relative) of a dose time
    counts as the dose time. At a time with no dose, the same as the plain time."""

    def __repr__(self) -> str:
        return f"before({float(self):g})"


def marked_times(times) -> tuple[np.ndarray, np.ndarray]:
    """``(t, before)``: the times as numbers and which of them are ``tq.before``."""
    items = list(np.ravel(np.asarray(times, dtype=object))) if np.ndim(times) else [times]
    mask = np.array([isinstance(x, before) for x in items], dtype=bool)
    t = np.array([float(x) for x in items], dtype=np.float64)
    for i in np.nonzero(mask)[0]:
        if i + 1 < t.size and t[i + 1] == t[i] and mask[i] and not mask[i + 1]:
            continue
        if i > 0 and t[i - 1] == t[i] and not mask[i - 1]:
            raise ValueError(
                f"times: tq.before({t[i]:g}) comes after {t[i]:g}; list the value before the "
                "doses first (the trough, then the peak)."
            )
    return t, mask


def output_rows(t, mask, at_dose: str, dose_times) -> tuple[np.ndarray, np.ndarray]:
    """The output rows of a run, ``(times, before)``: ``at_dose="after"`` (the default)
    reports a dose time after its doses, except times marked ``tq.before``; ``"before"``
    reports every time before the doses there; ``"both"`` gives two rows at each dose time
    on the grid, before then after. Marked times, and every time unless ``"after"``, within
    ``DOSE_TIME_RTOL`` of a dose time are moved onto it."""
    check_at_dose(at_dose)
    t = np.asarray(t, dtype=np.float64).copy()
    mask = np.asarray(mask, dtype=bool).copy()
    dt = np.unique(np.asarray(list(dose_times), dtype=np.float64))
    if dt.size and (at_dose != "after" or mask.any()):
        j = (
            np.clip(np.searchsorted(dt, t), 1, dt.size - 1)
            if dt.size > 1
            else np.zeros(t.size, int)
        )
        lo, hi = dt[j - 1] if dt.size > 1 else dt[j], dt[j]
        near = np.where(np.abs(t - lo) < np.abs(t - hi), lo, hi)
        close = np.abs(t - near) <= DOSE_TIME_RTOL * np.maximum(1.0, np.abs(near))
        move = close & ((at_dose != "after") | mask)
        t[move] = near[move]
    if at_dose == "before":
        mask[:] = True
    elif at_dose == "both":  # each row at a dose time becomes two: before, then after
        pair = np.isin(t, dt)
        t = np.repeat(t, np.where(pair, 2, 1))
        mask = np.concatenate(
            [[True, False] if p else [m] for p, m in zip(pair, mask, strict=True)]
        )
        mask = mask.astype(bool) if mask.size else np.zeros(0, dtype=bool)
    return t, mask
