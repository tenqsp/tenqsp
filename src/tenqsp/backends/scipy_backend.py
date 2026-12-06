# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""scipy backend: ``solve_ivp`` with BDF (default) or Radau, and an exact JAX Jacobian
(ADR 0001: scipy BDF is the default forward solver at every size).

Doses split the run into segments. Each segment starts with a fresh step size at
the post-dose state. If BDF fails on a segment, that segment is retried once with Radau and
the retry is reported in ``Solution.messages``. LSODA is not offered.

The Jacobian is computed directly in sparse form from the model's structure (coloured
derivatives with the integrals lifted, ADR 0003; ``CompiledModel.sparse_jacobian``), and
scipy factorises it with a sparse LU. It is exact, not a finite-difference estimate.

The conservation ledger is integrated alongside the state: one extra "quadrature"
variable per ledger channel, whose derivative is that channel's rate. A linear multistep
method keeps any linear relation between the variables, so ``amount = initial + channels``
holds to the accuracy of the Newton iterations, not just to the truncation error.

Each segment's first step follows scipy's rule (Hairer, Nørsett & Wanner) but is never below
``FIRST_STEP_FLOOR`` times the segment length. After a large bolus the rule can propose
steps near 1e-12 h; at that size Newton's corrections are round-off, scipy's convergence-rate
test reads the noise as divergence, and the step is halved until BDF gives up ("required step
size is less than spacing between numbers", V14; pbisim saw the same at a 1e10 PFU bolus).
Any start from 1e-10 to 1e-1 h then integrates at the same cost; error control shrinks a
start that is too large, so the floor costs at most a few rejected steps.

The ledger variables never steer the integration: their absolute tolerance is infinite, so
their scaled errors count as zero in step-size and Newton control. scipy's error norm is a
root mean square over all variables, so the zeros would loosen the tolerance of the states by
``sqrt((n + n_q) / n)``; ``rtol`` and the states' ``atol`` are multiplied by
``sqrt(n / (n + n_q))`` to cancel that exactly, and a run with the ledger is as accurate as a
run without it. The identity above still holds, because Newton with the exact Jacobian
preserves linear invariants whether or not the ledger variables are in the convergence test.
"""

from __future__ import annotations

import dataclasses
import os
import time
import warnings
from collections.abc import Mapping, Sequence

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp

from tenqsp._sparse_lu import ordering
from tenqsp._threads import limited
from tenqsp.compile import CompiledModel, _time
from tenqsp.ledger import build_ledger
from tenqsp.lower import CompileError
from tenqsp.regimen import check_at_dose, marked_times, output_rows
from tenqsp.results import Solution
from tenqsp.series import change_times, segment_values
from tenqsp.series import split as series_split

METHODS = ("BDF", "Radau")
MAX_EVENTS = 10_000  # switch and extinction-group events per solve
MAX_ROUNDS = 100  # rounds of events triggering each other at one instant
FIRST_STEP_FLOOR = 1e-8  # relative to the segment length; see the module docstring
_ORDER = {"BDF": 1, "Radau": 3}  # the orders scipy's own starting-step rule uses
_TINY = float(np.finfo(np.float64).tiny)  # smallest normal number: event offsets
EPS = float(np.finfo(np.float64).eps)
# a comparison held on the side it crossed to is released when its value goes back past 0
# by more than this many units of round-off of |lhs| + |rhs| (it touched and turned back)
RELEASE = 64 * EPS


class SolverError(RuntimeError):
    """The integrator failed; the message says where and what was tried."""


# A large bolus leaves rounding errors of about this fraction of its size in the states it
# feeds; with atol below that, BDF's error estimate is noise and the run fails or survives by
# chance. Measured on test_v13_v14.bolus_model: plain BDF passed 8 of 8 nudged runs from
# atol = 1e-14 x the dose up (doses 1e9-1e11, bacteria 7e6-9e8), and down to 0 of 8 below it
# (2026-10-24).
ROUNDOFF_PER_DOSE = 1e-14


def atol_floor(rise: float) -> float:
    """The smallest atol at which a dose raising a state's value by ``rise`` is safe."""
    return ROUNDOFF_PER_DOSE * abs(rise)


def dose_hint(doses, t: float, atol_min: float) -> str:
    """A sentence about the largest dose given by ``t`` whose rounding exceeds ``atol``."""
    big = [d for d in doses if d[0] <= t and atol_floor(d[3]) > atol_min]
    if not big:
        return ""
    td, target, _, rise = max(big, key=lambda d: d[3])
    return (
        f" The dose into '{target}' at t = {td:g} raised its value by {rise:.3g}; with atol "
        f"below about {atol_floor(rise):.0e} its rounding errors can make BDF fail. Try "
        f"atol={atol_floor(rise):.0e} or larger."
    )


class NegativeValuesWarning(UserWarning):
    """A state went below zero by more than its tolerance allows (beyond -10 x atol), while
    its values are otherwise far larger: an undershoot the solver did not control, which
    growth or selection can amplify until the run fails. Silence it as any warning:
    ``warnings.filterwarnings("ignore", category=tq.NegativeValuesWarning)``."""


_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAIL_FRACTION = 1e-3  # a dip deeper than this share of the state's largest value is not a tail


def negative_tails(cm: CompiledModel, T, Y, atol_states, theta=None) -> str:
    """Sentences about the states whose values went below -10 x atol, with what to do; ""
    if none did. Only what the solver made counts: a dip of at most ``TAIL_FRACTION`` of the
    state's largest value, or any dip of a state its equations keep from going below zero
    (with every state at 0 or above and this one at 0, its rate is not negative; checked at
    the deepest point, with ``theta``). A state that starts below zero, or that its equations
    drive below zero in a sizeable dip, may be negative by design and is left alone, as are
    compartments booking what crosses a Dirichlet or Robin end (either way)."""
    Y = np.asarray(Y, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    rows = np.all(np.isfinite(Y), axis=1)  # a failed JAX run leaves NaN rows
    T, Y = T[rows], Y[rows]
    if not T.size:
        return ""
    atol = np.broadcast_to(np.asarray(atol_states, dtype=np.float64), (cm.n_states,))
    booked = {b.to for b in cm.ir.boundaries if b.to and b.kind in ("dirichlet", "robin")}
    found = []  # (depth / atol, name, low, t_low, grew, atol)
    for name in cm.layout.names:
        if name in booked:
            continue
        sl = cm.layout.slices[name]
        v, a = Y[:, sl], atol[sl]
        below = v < -10 * a
        if not below.any() or np.any(v[0] < -10 * a):
            continue
        low = float(v.min())
        k, j = np.unravel_index(int(np.argmin(v)), v.shape)
        if -low > TAIL_FRACTION * float(np.abs(v).max()) and not _kept_nonnegative(
            cm, T[k], Y[k], sl, below[k], theta
        ):
            continue
        first = int(np.argmax(below.any(axis=1)))
        grew = k > first and -low > 2 * float(-v[first].min())
        found.append((-low / a[j], name, low, float(T[k]), grew, float(a[j])))
    if not found:
        return ""
    found.sort(reverse=True)
    _, name, low, t_low, grew, a = found[0]
    others = [f[1] for f in found[1:]]
    also = f" ({', '.join(repr(o) for o in others)} too)" if others else ""
    return (
        f"'{name}'{also} went negative (down to {low:.3g} at t = {t_low:g}"
        f"{', and the negative part grew' if grew else ''}; -10 x atol = {-10 * a:.3g}). "
        f"Either the solver let it undershoot (atol = {a:.3g} does not control values this "
        f"small, and growth or selection can amplify them: use a smaller atol for '{name}'), or "
        "a rate or diffusivity drives it below zero (check the formulas)."
    )


def _kept_nonnegative(cm, t, y, sl, cells, theta) -> bool:
    """Whether the equations keep the state at ``sl`` from going below zero at ``cells``:
    with every state raised to 0 where it is below, its rate there is not negative.
    Infusions are left out (they only add)."""
    if theta is None:
        return False
    y0 = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
    y0[sl] = np.where(cells, 0.0, y0[sl])
    try:
        f = np.asarray(cm.rhs(t, y0, theta))[sl][cells]
    except Exception:  # noqa: BLE001 (a rate undefined at 0 decides nothing)
        return False
    return bool(np.all(np.isfinite(f)) and np.all(f >= 0))


def warn_negative(cm: CompiledModel, sol: Solution, atol_states) -> None:
    """Warn (``NegativeValuesWarning``) when a run's states went below -10 x atol."""
    text = negative_tails(cm, sol.t, sol.y, atol_states, sol.theta)
    if text:
        warnings.warn(text, NegativeValuesWarning, skip_file_prefixes=(_PACKAGE,))


@limited  # one BLAS thread for SuperLU (tenqsp._threads)
def solve(
    cm: CompiledModel,
    t_span: Sequence[float],
    *,
    times: Sequence[float] | None = None,
    params: Mapping[str, object] | None = None,
    theta=None,
    method: str = "BDF",
    rtol: float = 1e-6,
    atol: float = 1e-6,
    max_step: float = np.inf,
    ledger: bool = True,
    regimen=None,
    initial=None,
    max_steps: int = 100_000,
    at_dose: str = "after",
) -> Solution:
    """Integrate a compiled model.

    Parameters
    ----------
    t_span
        ``(start, end)``.
    times
        Output times (default: 201 evenly spaced times over ``t_span``). Must lie in
        ``t_span``.
    params
        Parameter values to change for this run, e.g. ``{"k": 2e-9}`` or, per category,
        ``{"k": {"R": 0}}``. Never recompiles.
    theta
        The whole parameter vector instead (see ``cm.theta()``); not together with ``params``.
    method
        ``"BDF"`` (default) or ``"Radau"``.
    rtol, atol, max_step
        Passed to ``scipy.integrate.solve_ivp`` (``atol`` a number, or one per state).
    ledger
        Keep the conservation ledger (``sol.ledger``; default). ``False`` skips it.
    regimen
        A ``Regimen`` that **replaces** the doses written in the model
        (``Regimen()``: no doses). ``None`` (default): the model's own doses.
    initial
        The starting state instead of the model's initial values: one number per state
        (``cm.n_states``), NaN where the model's own value stays (a pre-run's end state,
        ``pre_run``). ``None`` (default): the model's.
    max_steps
        At most this many solver steps per segment (between doses, switches and events), as
        on the JAX backend; more raises ``SolverError`` instead of crawling on with
        tiny steps (typically tolerances near rounding for a fast process).
    at_dose
        An output at a dose time: ``"after"`` the doses there (default), ``"before"`` them,
        or ``"both"`` (two rows, before then after; ``sol.times`` repeats the time). A time
        in ``times`` given as ``tq.before(12)`` is read before the doses whatever this is.
    """
    from tenqsp.steady import has_cuts, regimen_to_run

    regimen = regimen_to_run(cm, regimen, params, theta, t_span)
    if has_cuts(regimen):  # resets or steady-state doses: the run in pieces (``steady``)
        from tenqsp import steady

        return steady.solve(
            solve, cm, t_span, times=times, params=params, theta=theta, method=method,
            rtol=rtol, atol=atol, max_step=max_step, ledger=ledger, regimen=regimen,
            initial=initial, max_steps=max_steps, at_dose=at_dose,
        )  # fmt: skip
    if method not in METHODS:
        hint = (
            " LSODA is not offered (it can stall silently on stiff models)."
            if method.upper() == "LSODA"
            else ""
        )
        raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}.{hint}")
    t0, t1 = (float(x) for x in t_span)
    if not t1 > t0:
        raise ValueError(f"t_span must be increasing, got {tuple(t_span)}.")
    if params is not None and theta is not None:
        raise ValueError(
            "Give either params= (changes by name) or theta= (whole vector), not both."
        )
    params, over_time = series_split(cm, params, t0)  # parameters given over time
    th = np.array(cm._th(cm.theta(params) if theta is None else theta))
    cm.check_values(th)
    slot = cm.plan.switch_slot  # segment time of conditions on time (ADR 0006)
    if times is None:
        t_req, before_req = np.linspace(t0, t1, 201), np.zeros(201, dtype=bool)
    else:
        if np.ndim(times) != 1 or np.size(times) == 0:
            raise ValueError("times must be a non-empty list of numbers.")
        t_req, before_req = marked_times(times)
    if np.any(np.diff(t_req) < 0):
        raise ValueError("times must be in increasing order.")
    if t_req[0] < t0 or t_req[-1] > t1:
        raise ValueError(f"times must lie within t_span {t0, t1}.")
    check_at_dose(at_dose)
    n = cm.n_states
    if n == 0:  # a model given by formulas of t: the formulas at the output times, no solver
        return _formulas(cm, t_req, th, method, rtol, atol, max_step, regimen, initial)
    n_q = len(cm.ledger_entries) if ledger else 0
    atol_states = np.asarray(atol, dtype=np.float64)
    if atol_states.ndim > 1 or atol_states.size not in (1, n) or np.any(atol_states <= 0):
        raise ValueError(f"atol must be a positive number or {n} positive numbers (one per state).")
    # ledger variables: infinite tolerance, so they never steer the integration; the states'
    # tolerances are rescaled so the RMS error norm over n + n_q variables equals the norm
    # over the n states alone (see the module docstring)
    shrink = np.sqrt(n / (n + n_q)) if n_q else 1.0
    rtol_given = rtol
    rtol = rtol * shrink
    atol = np.concatenate([np.broadcast_to(atol_states * shrink, (n,)), np.full(n_q, np.inf)])

    # doses: group by time; a dose before the start would be silently lost, so refuse it
    measure = cm.measure(th)  # amount per unit of each state (widths, weights, volumes)
    group_w = cm.group_weights(th)
    if regimen is None:  # the model's own doses (amounts may be formulas of parameters)
        amounts = np.asarray(cm.dose_amounts(th))
        boluses = [  # a field dose's cells with no share are left out
            (td, target, index, float(amt))
            for (td, target), index, amt, spread in zip(
                cm.dose_schedule, cm.dose_index, amounts, cm.dose_spread, strict=True
            )
            if not (spread and amt == 0)
        ]
        infusions = []
    else:  # a regimen replaces them; a dose into a field is spread over its cells
        boluses, infusions = [], []
        for b in regimen.boluses:
            cells, shares = cm.event_cells(b.target, b.where, b.shape, th)
            boluses += [
                (b.time, b.target, int(c), b.amount * w) for c, w in zip(cells, shares, strict=True)
            ]
        values = cm.rate_values(th) if regimen.infusions else None  # set by the model
        for f in regimen.infusions:
            cells, shares = cm.event_cells(f.target, f.where, f.shape, th, "infusion")
            dur, rate, _ = cm.infusion_numbers(f, values)
            infusions += [
                (f.start, f.start + dur, f.target, int(c), rate * w)
                for c, w in zip(cells, shares, strict=True)
            ]
    for td, target, _, _ in boluses:
        if td < t0:
            raise ValueError(
                f"A dose into '{target}' at t = {td:g} is before the start t = {t0:g}."
            )
    for ts, _, target, _, _ in infusions:
        if ts < t0:
            raise ValueError(
                f"An infusion into '{target}' starts at t = {ts:g}, before the start t = {t0:g}."
            )
    # lags and bioavailabilities (m.lag, m.bioavailability): when and how much arrives
    lag, frac = cm.arrival(th)
    events: dict[float, list[tuple[int, float]]] = {}
    given: list[tuple[float, str, float, float]] = []  # (arrival, target, amount, fraction)
    doses: list[tuple[float, str, float, float]] = []  # (arrival, target, arrived, rise)
    for td, target, index, amt in boluses:
        td, f = td + float(lag[index]), float(frac[index])
        if td <= t1:
            events.setdefault(td, []).append((index, amt * f / measure[index]))
            given.append((td, target, amt, f))
            doses.append((float(td), target, float(amt * f), float(amt * f / measure[index])))
    # (start, stop, target, rate, fraction) in t_span, as arrived
    infused: list[tuple[float, float, str, float, float]] = []
    infusion_rates = []  # (start, stop, index, rise per time of the state)
    for ts, te, target, index, rate in infusions:
        ts, te, f = ts + float(lag[index]), te + float(lag[index]), float(frac[index])
        if ts < t1:
            infused.append((ts, min(te, t1), target, rate, f))
            infusion_rates.append((ts, te, index, rate * f / measure[index]))

    # the output rows: a time given twice gets a row each (as on the JAX backend), solved
    # once; a row at a dose time is read after its doses, or before them (``at_dose``)
    t_rows_req, before_rows = output_rows(t_req, before_req, at_dose, events)
    pairs = np.stack([t_rows_req, before_rows.astype(np.float64)], axis=1)
    pairs_u, t_rows = np.unique(pairs, axis=0, return_inverse=True)
    t_rows = np.ravel(t_rows)
    t_out, out_before = pairs_u[:, 0], pairs_u[:, 1] > 0

    y = np.asarray(cm.initial_state(th), dtype=np.float64)
    if initial is not None:
        start = np.asarray(initial, dtype=np.float64)
        if start.shape != y.shape:
            raise ValueError(f"initial= has {start.size} numbers; the model has {y.size} states.")
        y = np.where(np.isnan(start), y, start)
    bad = [k for k, v in cm.unpack(y).items() if not np.all(np.isfinite(v))]
    if bad:
        raise ValueError(
            f"The initial values of {bad} are not finite. A shape function may have no mass on "
            "its axis (e.g. a normal centred far outside the axis), or a formula divides by zero."
        )

    def apply(t, y):
        for index, rise in events.get(t, []):
            y[index] += rise
        return y

    y_initial = y.copy()
    rhs, geom = (cm._aug if ledger else cm._rhs), cm.geom
    u = np.zeros(n + n_q)  # infusions running in the current segment (constant on it)

    def fun(t, y):
        f = np.asarray(rhs(np.float64(t), y, th, geom))
        return f + u if infusion_rates else f

    def jacobian(t, y):
        return cm.sparse_jacobian(t, y[:n], th, ledger=ledger)

    y_before_t0 = np.concatenate([y, np.zeros(n_q)])  # before the doses at the start
    y = apply(t0, y_before_t0.copy())
    groups = cm.extinction_groups
    armed = [False] * len(groups)
    died = [False] * len(groups)
    floor_of = dict(zip((g.name for g in cm._floors), cm.floor_slots, strict=True))
    # a group this run doses into keeps its own dynamics after an extinction
    dosed = {i for ev in events.values() for i, _ in ev} | {i for *_, i, _ in infusion_rates}
    holds = [g.stays_extinct and not any(g.members[i] for i in dosed if i < n) for g in groups]

    def set_armed(i, value):
        """A group counts (no floor) while it is armed; disarmed, a group with a noise floor
        is floored, and a group that stays extinct is once it has died (ADR 0005)."""
        armed[i] = value
        if groups[i].name in floor_of:
            floored = not value and (groups[i].noise_floor or (holds[i] and died[i]))
            th[floor_of[groups[i].name]] = 1.0 if floored else 0.0

    def arm(y):  # a group reaching its threshold (start, doses) is armed
        totals = cm.group_totals(y, th) if groups else ()
        for i, tot in enumerate(totals):
            set_armed(i, armed[i] or bool(tot >= groups[i].threshold))

    arm(y)
    # events (docs/design/state_events.md): the side of 0 each comparison stands on, whether
    # each condition held, whether a once-only event may still fire
    events_ = cm.events
    th_start = th.copy()
    sides = np.zeros(len(cm.event_atoms))
    pins: dict[int, int] = {}  # side of a comparison that has just crossed (its value is ~0)
    pin_tol: dict[int, float] = {}  # how far past 0 the other way releases it (round-off)
    was_true = [False] * len(events_)
    may_fire = [True] * len(events_)
    fired: list[tuple[float, str]] = []
    jumps: list[tuple[float, str, float, str]] = []  # (time, state, amount added, label)
    path = Path([(t0, th.copy())])  # theta from each time on
    path.over_time = over_time
    path.line_slots = list(getattr(cm.plan, "series_slots", {}).values())

    def event_sides(t, y):
        v = cm.event_values(t, y[:n], th)
        sd = np.sign(v)
        for k in list(pins):
            # released when the value has left the boundary on its own side, or has gone
            # back past it by more than round-off (it touched the boundary and turned)
            if sd[k] == pins[k] or abs(v[k]) > pin_tol[k]:
                del pins[k]
            else:
                sd[k] = pins[k]
        return sd, v

    def watched_atoms():  # the comparisons of events that may still fire
        return sorted({k for e, ok in zip(events_, may_fire, strict=True) if ok for k in e.atoms})

    def settle_events(t, y) -> bool:
        """Fire every event whose condition went from false to true: all those found at the
        start of a round fire, in written order, each seeing the ones before (one that an
        earlier one makes false again still fires, as SBML's persistent triggers); then
        again while one fires (a cascade)."""
        any_fired = False
        for _ in range(MAX_ROUNDS):
            sd, v = event_sides(t, y)
            truth = cm.event_truth(sd)
            due = [truth[k] and not was_true[k] and may_fire[k] for k in range(len(events_))]
            for k in range(len(events_)):
                was_true[k] = truth[k]
            fired_now = False
            for k, e in enumerate(events_):
                if not due[k]:
                    continue
                before = y[:n].copy()
                y_new, th_new = cm.event_jump(k, t, before, th)
                y[:n] = y_new
                th[:] = th_new
                for kind, target, _, _ in e.assign:
                    if kind == "state":
                        sl = cm.layout.slices[target]
                        added = float((y_new[sl] - before[sl]) @ measure[sl])
                        jumps.append((t, target, added, f"event {e.name}"))
                fired.append((t, e.name))
                stats["events"] += 1
                if e.once:
                    may_fire[k] = False
                fired_now = any_fired = True
                v_new = cm.event_values(t, y[:n], th)
                for j in [j for j in pins if v_new[j] != v[j]]:  # moved by the jump
                    del pins[j]
                v = v_new
            if fired_now:  # a condition the round made false has fallen; one it made true
                # (was false) fires in the next round
                sd, v = event_sides(t, y)
                truth = cm.event_truth(sd)
                for j, holds in enumerate(truth):
                    was_true[j] = was_true[j] and holds
            if not fired_now:
                if any_fired and cm.assigned_params:
                    path.append((t, th.copy()))
                return any_fired
        raise SolverError(
            f"Events trigger each other endlessly at t = {t:g} (more than {MAX_ROUNDS} rounds): "
            f"{', '.join(dict.fromkeys(nm for tt, nm in fired[-10:] if tt == t))}."
        )

    def aim_events(t, y):
        sd, _ = event_sides(t, y)
        sides[:] = sd

    if events_:
        aim_events(t0, y)
        was_true[:] = cm.event_truth(sides)  # never at the start (after its doses)
    n_sw = len(cm.switch_events)
    # next crossing to watch for, per state-dependent switch: +1 up, -1 down, 0 (the value
    # is exactly on the boundary) leaving the boundary either way
    direction = np.zeros(n_sw)

    def aim(t, y):  # watch each switch for the crossing away from where it now stands
        if n_sw:
            v = cm.switch_values(t, y[:n], th)
            direction[:] = np.where(v > 0, -1.0, np.where(v < 0, 1.0, 0.0))

    # conditions on time switch at known times: segment boundaries, like doses
    has_time_switches = cm.switch_roots or cm.switch_sampled
    switches = (
        [s for s in cm.switch_times(th, (t0, t1)) if t0 < s < t1] if has_time_switches else []
    )
    edges = {x for ts, te, _, _ in infusion_rates for x in (ts, te) if t0 < x < t1}
    edges |= set(change_times(over_time, t0, t1))  # where a parameter given over time changes
    stops = sorted({td for td in events if t0 < td <= t1} | set(switches) | edges)
    bounds = [t0, *[s for s in stops if s < t1], t1]
    messages = []
    # outputs, by row of (t_out, out_before); a row before the doses at a segment's end is
    # written there, before they are applied
    Z_out = np.full((t_out.size, n + n_q), np.nan)
    written = np.zeros(t_out.size, dtype=bool)
    first = out_before & (t_out == t0)
    Z_out[first], written[first] = y_before_t0, True

    def put(rows, ts, ys):  # rows whose time is among ts (ascending), from ys (variables, ts)
        rows = rows & np.isin(t_out, ts)
        Z_out[rows] = ys[:, np.searchsorted(ts, t_out[rows])].T
        written[rows] = True

    def so_far():  # (times, outputs) written so far, in time order (for error messages)
        k = np.nonzero(written)[0]
        k = k[np.argsort(t_out[k], kind="stable")]
        return [t_out[k]], [Z_out[k]]

    removed: list[tuple[float, str, float]] = []  # (time, member, -amount) at extinctions
    extinctions: list[tuple[float, str]] = []
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "segments": 0, "extinctions": 0, "events": 0}

    def extinct(i, te, y):  # the whole group goes to zero (in place), booked in the ledger
        g = groups[i]
        for member in dict.fromkeys(g.group):
            sl = cm.layout.slices[member]
            part = g.members[sl]  # the whole member, or its slice
            amount = float(y[sl][part] @ measure[sl][part])
            removed.append((te, member, -amount))
            y[sl] = np.where(part, 0.0, y[sl])
        died[i] = True
        set_armed(i, False)
        extinctions.append((te, g.name))
        stats["extinctions"] += 1

    def settle_groups(te, y, skip=None):
        """Every group at this instant: an armed one at or below its threshold is zeroed, a
        disarmed one at or above it armed (``skip``: settled already)."""
        totals = cm.group_totals(y, th) if groups else ()
        for j, tot in enumerate(totals):
            if j == skip:  # settled (its total is at the threshold up to round-off)
                continue
            if armed[j] and tot <= groups[j].threshold:
                extinct(j, te, y)
            elif not armed[j] and tot >= groups[j].threshold:
                set_armed(j, True)

    n_events = 0
    switched = None  # (time, condition) of the last state-dependent switch
    start = time.perf_counter()
    order = ordering(cm)  # the LU's ordering method, chosen at the first factorization
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        seg_a = a
        if slot is not None:
            th[slot] = 0.5 * (a + b)  # conditions on time are constant on (a, b)
        for i, v in segment_values(cm, over_time, a, b):  # parameters given over time
            th[i] = v
        if infusion_rates:
            mid = 0.5 * (a + b)
            u[:] = 0.0
            for ts, te, index, rise in infusion_rates:
                if ts <= mid < te:
                    u[index] += rise
        aim(a, y)
        if events_:
            aim_events(a, y)
        while True:  # integrate [a, b], stopping at each group, switch or event crossing
            # rows passed over at an event (within round-off of its time): just after it
            late = ~written & (t_out < a)
            Z_out[late], written[late] = y, True
            # rows before the doses at this segment's start were written at the last one's end
            sel = ~written & (t_out >= a) & (t_out < b) & ~(out_before & (t_out == seg_a))
            wanted = np.unique(t_out[sel])
            t_eval = np.concatenate([wanted, [b]])
            atoms = watched_atoms() if events_ else []
            watch = (
                _group_events(cm, group_w, armed, n)
                + _switch_events(cm, direction, th, n)
                + _crossings(
                    lambda t, y: cm.event_values(t, y[:n], th),
                    -sides[atoms],
                    n,
                    atoms,
                    [pin_tol[k] if k in pins else _TINY for k in atoms],
                )  # fmt: skip
            )
            res = _attempt(
                fun, jacobian, a, b, y, t_eval, method, rtol, atol, max_step, stats, watch,
                max_steps, (rtol_given, atol_states), order,
            )  # fmt: skip
            if not res.success and method == "BDF":
                messages.append(
                    f"BDF failed on [{a:g}, {b:g}] ({res.message}); retried with Radau."
                    + dose_hint(doses, b, float(np.min(atol_states)))
                )
                res = _attempt(
                    fun, jacobian, a, b, y, t_eval, "Radau", rtol, atol, max_step, stats,
                    watch, max_steps, (rtol_given, atol_states), order,
                )  # fmt: skip
            if not res.success:
                reached = f" (reached t = {res.t[-1]:g})" if len(res.t) else ""
                hint = ""
                if switched is not None and switched[0] == a:
                    hint = (
                        f" The condition '{switched[1]}' had just switched at t = {a:g}; if the "
                        "model pushes itself straight back across it, the solution slides along "
                        "the boundary and no step size works. Replace the switch by a smooth "
                        "form (e.g. with sigmoid), or model what happens on the boundary."
                    )
                if not hint:
                    hint = dose_hint(doses, b, float(np.min(atol_states)))
                if not hint:
                    hint = _tails_so_far(cm, *so_far(), a, y, res, atol_states, th)
                why = str(res.message).rstrip()
                if hint and not why.endswith("."):
                    why += "."
                raise SolverError(
                    f"The solver failed between t = {a:g} and t = {b:g}{reached}: {why}{hint}"
                )
            stats["segments"] += 1
            if res.status != 1:  # reached b
                put(sel, wanted, np.asarray(res.y)[:, :-1])
                y = res.y[:, -1].copy()
                at_b = ~written & out_before & (t_out == b)  # before the doses at b
                Z_out[at_b], written[at_b] = y, True
                break
            # stopped at an event (group or switch): the earliest one
            i, te = min(
                ((k, float(ts[0])) for k, ts in enumerate(res.t_events) if len(ts)),
                key=lambda kv: kv[1],
            )
            # scipy returns lists, not arrays, when no output time came before the event
            t_seg = np.asarray(res.t, dtype=np.float64)
            y_seg = np.asarray(res.y, dtype=np.float64).reshape(len(y), t_seg.size)
            keep = t_seg < te - 4 * EPS * abs(te)  # at the event time: after it
            put(sel, t_seg[keep], y_seg[:, keep])
            y = res.y_events[i][0].copy()
            n_events += 1
            if n_events > MAX_EVENTS:
                raise SolverError(
                    f"More than {MAX_EVENTS} switch or extinction events by t = {te:g}: a "
                    "condition keeps flipping back and forth (the model pushes itself back "
                    "across it). Replace the switch by a smooth form, e.g. with sigmoid."
                )
            a = te
            # Several events can fall on the same instant (two strains dying together); scipy
            # reports only the first, and a group already below its threshold at the restart
            # would never see a downward crossing. So every group and switch is settled here.
            if i < len(groups):
                if armed[i]:
                    extinct(i, te, y)  # fell below its threshold
                else:
                    set_armed(i, True)  # reached its threshold: armed from now on
            settle_groups(te, y, i)
            k_ev = i - len(groups) - n_sw
            if k_ev >= 0:  # an event's comparison crossed: it now stands on the other side
                k_atom = atoms[k_ev]
                v_at = cm.event_values(te, y[:n], th)[k_atom]
                h = 1e-7 * max(1.0, abs(te))
                rate = (cm.event_values(te + h, y[:n] + h * fun(te, y)[:n], th)[k_atom] - v_at) / h
                # held on the side it crossed to; leaving 0 (it started there): the side it
                # is on, or (exactly 0 still) the side it is moving to
                side = -sides[k_atom] if sides[k_atom] != 0 else np.sign(v_at) or np.sign(rate)
                pins[k_atom] = int(side)
                # how far back past 0 releases it: round-off of the comparison's two sides, or
                # what it moves over 64 units of round-off of the time, if more
                scale = float(cm.event_scales(te, y[:n], th)[k_atom])
                pin_tol[k_atom] = max(
                    RELEASE * scale, RELEASE * max(1.0, abs(te)) * abs(rate), _TINY
                )
            if events_ and settle_events(te, y):
                settle_groups(te, y)  # an event may have moved a group across its threshold
            before = direction.copy()
            aim(te, y)  # every switch from where it now stands (zeroing may move them)
            if len(groups) <= i < len(groups) + n_sw:  # a switch: watch for the way back
                k = i - len(groups)
                switched = (te, cm.switch_events[k])
                if before[k] != 0:  # its value at the root is zero up to round-off
                    direction[k] = -before[k]
            if events_:
                aim_events(te, y)
            if a >= b:
                break
        y = apply(b, y)
        arm(y)
        if events_ and settle_events(b, y):  # a dose made a condition true
            settle_groups(b, y)
    if slot is not None:
        th[slot] = np.nan  # outputs: conditions on time use each output time itself
    th[cm.floor_slots] = np.nan  # outputs: floors decided by the totals
    end = ~written & (t_out == t1)  # after the doses at the end
    Z_out[end], written[end] = y, True
    assert written.all(), "an output row was not written"
    stats["wall_seconds"] = time.perf_counter() - start
    T, Z, T_before = t_out[t_rows], Z_out[t_rows], out_before[t_rows]
    Y = Z[:, :n]
    for _, p in path:  # parameters set by events: outputs read the values in force then
        if slot is not None:
            p[slot] = np.nan
        p[cm.floor_slots] = np.nan
    book = (
        build_ledger(
            cm,
            T,
            Y,
            Z[:, n:],
            th,
            y_initial,
            given,
            t0,
            removed,
            infused,
            jumps,
            path,
            before=T_before,
        )
        if ledger
        else None
    )
    th_run = th.copy()
    th_run[: cm.params.size] = th_start[: cm.params.size]  # the run's own values
    sol = _solution(
        cm, T, Y, th_run, method, stats, messages, book, extinctions, fired, path, T_before
    )
    sol.doses = doses
    sol.infusions = [(float(a), float(b), tg, float(r * f)) for a, b, tg, r, f in infused]
    user_atol = float(atol_states) if atol_states.ndim == 0 else atol_states.copy()
    sol.options = {
        "method": method,
        "backend": "scipy",
        "rtol": rtol_given,
        "atol": user_atol,
        "max_step": max_step,
    }
    warn_negative(cm, sol, atol_states)
    return sol


def _tails_so_far(cm, out_t, out_y, a, y, res, atol_states, th) -> str:
    """``negative_tails`` of a failed run: the outputs so far, the state where the failing
    segment started and the outputs the failed attempt reached, as a sentence for the error
    message ("" if none)."""
    n = cm.n_states
    t_part = np.asarray(getattr(res, "t", ()), dtype=np.float64)
    y_part = np.asarray(getattr(res, "y", np.zeros((len(y), 0))), dtype=np.float64)
    if y_part.ndim != 2 or y_part.shape[1] != t_part.size:  # nothing usable reached
        t_part, y_part = np.zeros(0), np.zeros((len(y), 0))
    T = np.concatenate([*out_t, [a], t_part])
    Y = np.concatenate([*(z[:, :n] for z in out_y), y[None, :n], y_part[:n].T])
    text = negative_tails(cm, T, Y, atol_states, th)
    return f" Before the failure, {text}" if text else ""


def _formulas(cm, t_out, th, method, rtol, atol, max_step, regimen, initial) -> Solution:
    """A model with no states: its observables at the output times, with no solver (the
    tolerances are kept in ``sol.options`` but change nothing)."""
    if regimen is not None and (regimen.boluses or regimen.infusions):
        raise ValueError(
            f"'{cm.ir.name}' has no states, so a dose has nowhere to go. In a model given by "
            "formulas, put the dose in a formula as a parameter (D, say); a fit sets it from a "
            "data column (D = DOSE)."
        )
    if initial is not None and np.size(initial):
        raise ValueError(f"'{cm.ir.name}' has no states, so it has no starting state to set.")
    start = time.perf_counter()
    if cm.plan.switch_slot is not None:
        th[cm.plan.switch_slot] = np.nan  # conditions on time use each output time itself
    th[cm.floor_slots] = np.nan
    Y = np.zeros((t_out.size, 0))
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "segments": 0, "extinctions": 0}
    stats["wall_seconds"] = time.perf_counter() - start
    sol = _solution(cm, t_out, Y, th, method, stats, [], None, [])
    sol.options = {
        "method": method,
        "backend": "scipy",
        "rtol": rtol,
        "atol": float(atol) if np.size(atol) == 1 else np.asarray(atol).copy(),
        "max_step": max_step,
    }
    return sol


def _switch_events(cm: CompiledModel, direction: np.ndarray, th, n: int) -> list:
    """One terminal event per state-dependent condition (ADR 0006): ``lhs - rhs``, watched
    in the direction away from where it stands, so a restart exactly on the boundary does not
    see the same crossing again. A value exactly on the boundary (a compartment starting at
    0 for ``C > 0``) is watched until it leaves the boundary, in either direction. The values
    of all conditions are computed once per state."""
    if not len(direction):
        return []
    last: dict = {}

    def values(t, y):
        key = (t, y[:n].tobytes())
        if last.get("key") != key:
            last["key"], last["v"] = key, cm.switch_values(t, y[:n], th)
        return last["v"]

    out = []
    for k, d in enumerate(direction):
        if d == 0:  # exactly on the boundary: watch |v| leaving it, either way

            def crossing(t, y, k=k):
                return abs(float(values(t, y)[k])) - _TINY

            crossing.direction = 1.0
        else:  # shifted by the smallest normal number, so a value that stays on the
            # boundary (a state at rest on its threshold) is not a crossing at every step

            def crossing(t, y, k=k, d=d):
                return float(values(t, y)[k]) - d * _TINY

            crossing.direction = float(d)
        crossing.terminal = True
        out.append(crossing)
    return out


class Path(list):
    """Theta from each time on (``(time, theta)``, in order), as events leave it, and the
    parameters given over time (``over_time``: ``{name: (index, series)}``), which every
    output reads at its own time."""

    over_time: dict = {}
    line_slots: list = []

    def varies(self) -> bool:
        return len(self) > 1 or bool(self.over_time)


def theta_rows(path, T, before=None) -> np.ndarray:
    """Theta at each output time, from ``path`` (``(from time, theta)``, in order); at an
    event time the values just after it, as the state, except on a row read before the doses
    at its time (``before``), which the events there (after the doses) have not reached."""
    starts = np.array([t for t, _ in path])
    T = np.asarray(T)
    after = starts - 4 * EPS * np.abs(starts)  # an output at the event time: after it
    which = np.searchsorted(after, T, side="right") - 1
    if before is not None and np.any(before):
        ahead = starts + 4 * EPS * np.abs(starts)  # a before row at the event time: not yet
        which = np.where(before, np.searchsorted(ahead, T, side="left") - 1, which)
    stack = np.stack([p for _, p in path])
    rows = stack[np.clip(which, 0, len(path) - 1)].copy()
    for i, s in getattr(path, "over_time", {}).values():  # each output at its own time
        rows[:, i] = np.asarray(s.at(T), dtype=np.float64)
    for pair in getattr(path, "line_slots", ()):  # lines: the value itself at the output
        rows[:, list(pair)] = np.nan
    return rows


def _crossings(values, direction, n: int, which, offsets) -> list:
    """One terminal event per comparison of an event's condition (``which``: indices into
    the values), watched as state-dependent switches are (``_switch_events``); ``offsets``:
    how far past 0 each counts (the smallest normal number, or for a held side its release
    distance)."""
    if not len(which):
        return []
    last: dict = {}

    def cached(t, y):
        key = (t, y[:n].tobytes())
        if last.get("key") != key:
            last["key"], last["v"] = key, values(t, y)
        return last["v"]

    out = []
    for k, d, off in zip(which, direction, offsets, strict=True):
        if d == 0:

            def crossing(t, y, k=k):
                return abs(float(cached(t, y)[k])) - _TINY

            crossing.direction = 1.0
        else:

            def crossing(t, y, k=k, d=d, off=off):
                return float(cached(t, y)[k]) - d * off

            crossing.direction = float(d)
        crossing.terminal = True
        out.append(crossing)
    return out


def _group_events(cm: CompiledModel, group_w: list, armed: list[bool], n: int) -> list:
    """One terminal event per extinction group: its total minus its threshold, watched
    downward once the group is armed, upward until then."""
    out = []
    for g, w_g, is_armed in zip(cm.extinction_groups, group_w, armed, strict=True):

        def crossing(t, y, w=w_g, thr=g.threshold):
            return float(y[:n] @ w) - thr

        crossing.terminal = True
        crossing.direction = -1.0 if is_armed else 1.0
        out.append(crossing)
    return out


class _TooManySteps(Exception):
    def __init__(self, t: float, h: float):
        self.t, self.h = t, h


def _counted(method: str, limit: int, order=None):
    """scipy's integrator class for ``method``, stopping after ``limit`` steps. With
    ``order`` (the model's ``_sparse_lu.Ordering``) a sparse iteration matrix is factored
    with the model's ordering method instead of scipy's ``splu(A)``, which always uses
    COLAMD."""
    from scipy.integrate import BDF, Radau

    base = {"BDF": BDF, "Radau": Radau}[method]

    class Counted(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if order is not None and sps.issparse(self.J):

                def lu(A):
                    self.nlu += 1
                    return order.factor(A)

                self.lu = lu  # scipy calls self.lu(A), then self.solve_lu(LU, b) = LU.solve(b)

        def _step_impl(self):
            self._tq_steps = getattr(self, "_tq_steps", 0) + 1
            if self._tq_steps > limit:
                raise _TooManySteps(float(self.t), float(self.h_abs))
            return super()._step_impl()

    return Counted


def _attempt(
    fun, jac, a, b, y, t_eval, method, rtol, atol, max_step, stats, events=(),
    max_steps=100_000, given=None, order=None,
):  # fmt: skip
    """One try at a segment. An error raised inside the integrator (e.g. a singular or
    non-finite matrix) counts as a failure, so it can be retried; the work done is counted
    either way. More than ``max_steps`` steps raises ``SolverError`` at once (another
    method would crawl as well)."""
    try:
        res = _segment(
            fun, jac, a, b, y, t_eval, method, rtol, atol, max_step, events, max_steps, order
        )
    except _TooManySteps as stop:
        rtol_given, atol_states = given if given is not None else (rtol, atol)
        raise SolverError(
            f"The solver took more than {max_steps} steps between t = {a:g} and t = {b:g} and "
            f"reached only t = {stop.t:.6g} (last step {stop.h:.2g}): it is crawling, not "
            "failing. The usual cause is a tolerance near the limit of rounding for a fast "
            f"process (here rtol = {rtol_given:g}, atol = {float(np.min(atol_states)):g}): "
            "loosen rtol (e.g. 1e-8) or atol, or allow more steps (max_steps=...)."
        ) from None
    except CompileError:  # a problem in the model, not the integration
        raise
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as err:
        # RuntimeError: scipy's sparse LU ("Factor is exactly singular")
        return _Failed(f"{type(err).__name__}: {err}")
    for key in ("nfev", "njev", "nlu"):
        stats[key] += int(getattr(res, key))
    return res


@dataclasses.dataclass
class _Failed:
    message: str
    success: bool = False
    t: tuple = ()


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else 0.0


def first_step(fun, a, b, y, method, rtol, atol, max_step) -> float:
    """Starting step for a segment: scipy's rule (``select_initial_step``, Hairer, Nørsett &
    Wanner, Solving ODEs I, II.4), floored at ``FIRST_STEP_FLOOR * (b - a)``."""
    span = b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = atol + np.abs(y) * rtol  # infinite for the ledger variables: they count 0
        f0 = np.asarray(fun(a, y))
        d0, d1 = _rms(y / scale), _rms(f0 / scale)
        h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
        h0 = min(h0, span)
        f1 = np.asarray(fun(a + h0, y + h0 * f0))
        d2 = _rms((f1 - f0) / scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / (_ORDER[method] + 1))
    h = min(100 * h0, h1, max_step)
    return float(min(max(h, FIRST_STEP_FLOOR * span), span, max_step))


def _segment(
    fun, jac, a, b, y, t_eval, method, rtol, atol, max_step, events=(), max_steps=100_000,
    order=None,
):  # fmt: skip
    with warnings.catch_warnings():
        # scipy's BDF allocates its difference table with np.empty and, on the first step,
        # subtracts a row it has not yet written (bdf.py, "D[order + 2] = d - D[order + 1]").
        # If that leftover memory holds a NaN pattern numpy warns; the row is overwritten
        # before it is ever used, so results are unaffected. Only that message from that
        # module is silenced.
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in subtract",
            category=RuntimeWarning,
            module=r"scipy\.integrate\._ivp\.bdf",
        )
        return solve_ivp(
            fun,
            (a, b),
            y,
            method=_counted(method, max_steps, order),
            t_eval=t_eval,
            jac=jac,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            first_step=first_step(fun, a, b, y, method, rtol, atol, max_step),
            events=list(events) or None,
        )


def _solution(
    cm: CompiledModel,
    T,
    Y,
    th,
    method,
    stats,
    messages,
    book=None,
    extinctions=(),
    fired=(),
    path=None,
    before=None,
) -> Solution:
    states = {}
    for name in cm.layout.names:
        sl, shape = cm.layout.slices[name], cm.layout.shapes[name]
        states[name] = Y[:, sl].reshape((T.size, *shape))
    observables, obs_axes = {}, {}
    parameters = {}
    varies = path is not None and (len(path) > 1 or getattr(path, "over_time", None))
    if varies:  # parameters set by events or given over time, at each output time
        rows = theta_rows(path, T, before)
        for name in sorted(set(cm.assigned_params) | set(getattr(path, "over_time", {}))):
            parameters[name] = rows[:, cm.params.index[name].start].copy()
    if cm.observable_exprs:
        if parameters:
            per_time = [
                cm._obs(_time(t), jnp.asarray(y), jnp.asarray(r), cm.geom)
                for t, y, r in zip(T, Y, rows, strict=True)
            ]
        else:
            per_time = cm._over_times(cm._obs, T, Y, th)
        frame = cm.plan.frame
        for name in per_time[0]:
            v = np.stack([np.asarray(o[name]) for o in per_time])
            keep = tuple(a for a, k in zip(frame.axes, v.shape[1:], strict=True) if k > 1)
            obs_axes[name] = keep
            observables[name] = v.reshape((T.size, *(frame.sizes[a] for a in keep)))
    return Solution(
        t=T,
        y=Y,
        states=states,
        observables=observables,
        observable_axes=obs_axes,
        axes=dict(cm.layout.axes),
        theta=th,
        method=method,
        stats=stats,
        messages=messages,
        ledger=book,
        extinctions=list(extinctions),
        events=list(fired),
        parameters=parameters,
        coords=_coords(cm.ir),
        units={
            **{f.name: f.units for f in cm.ir.fields},
            **{c.name: c.units for c in cm.ir.compartments},
        },
        model=cm.ir.name,
    )


def _coords(ir) -> dict[str, dict]:
    out = {}
    for a in ir.axes:
        if a.type == "categorical":
            out[a.name] = {"kind": "categorical", "units": a.units, "values": a.labels}
        else:
            f = np.asarray(a.faces, float)
            out[a.name] = {
                "kind": a.kind,
                "units": a.units,
                "values": 0.5 * (f[1:] + f[:-1]),
                "faces": f,
                "geometry": a.geometry,
            }
    return out
