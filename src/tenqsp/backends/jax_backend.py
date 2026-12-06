# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""JAX backend: the model solved by the JAX BDF (``jax_bdf``) inside one
jitted program (step 4.3; design note ``docs/design/step4_3_jax_bdf.md``).

It does what the scipy backend does, in the same way, so the two agree (V9):

- doses split the run into segments; each segment starts afresh (order 1, scipy's first
  step with the same floor). A bolus is a jump at its boundary; an infusion is a constant
  input between its start and stop, which are boundaries too;
- an output time on a boundary is reported after the doses there (right-continuous);
- the ledger channels are integrated alongside the state with infinite absolute tolerance,
  and ``rtol``/``atol`` are rescaled exactly as in the scipy backend.

JAX needs fixed array sizes, so doses, infusions and output times sit in **slots** whose
number is rounded up to a power of two (design decision 2026-10-24): runs up to that many
share one build, and a run that needs more builds once more at the next size.

Conditions (ADR 0006) as on scipy: switch times of conditions on time are segment boundaries,
computed inside JAX (closed-form roots lambdified to JAX; sampled conditions on the same grid,
bisected to round-off), with each segment's midpoint held in the time slot of theta. Each
state-dependent condition is a terminal event, watched away from where it stands; after it
switches, it is watched for the way back (the scipy backend's rules, same offsets).

Extinction groups as on scipy: each group is a terminal event on its total
(upward until armed, downward after); at a crossing it is zeroed exactly there and the amount
removed is booked in the ledger; groups crossing at the same instant are settled together;
noise-floor groups are floored, through their theta slot, while disarmed.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from tenqsp.backends.jax_bdf import (
    EVENT,
    NOT_FINITE,
    OK,
    STATUS_TEXT,
    bdf,
    empty_record,
    while_running,
)
from tenqsp.backends.scipy_backend import (
    RELEASE,
    Path,
    SolverError,
    _solution,
    dose_hint,
    negative_tails,
    warn_negative,
)
from tenqsp.compile import CompiledModel
from tenqsp.ledger import build_ledger
from tenqsp.regimen import check_at_dose, marked_times, output_rows
from tenqsp.series import split as series_split


def slots(k: int) -> int:
    """The number of slots for ``k`` items: the next power of two, at least 8."""
    return max(8, 1 << max(0, int(k) - 1).bit_length())


# The linear-algebra tier (design note step4_5_sparse_tier.md): a dense LU in JAX up to this
# many states, SuperLU on the host above (``jax_sparse``). Measured 2026-10-24: a dense LU
# of 1,261 states costs 25-70 ms against 2 ms for scipy's sparse LU.
SPARSE_FROM_STATES = 250
# On a GPU the dense LU runs on the GPU and the sparse tier's host calls go back to the CPU:
# measured on an RTX A6000 (step 4.6, design decision 2), the dense tier's batches are 2x
# faster at 353 states, 1.2x at 505, and slower from ~550 (64 members) to ~650 (1,000).
SPARSE_FROM_STATES_GPU = 500


def _platform() -> str:
    return jax.default_backend()


def tier(cm: CompiledModel) -> str:
    """``"dense"`` or ``"sparse"``: how this model's iteration matrix is factorised (by size;
    the threshold depends on the device JAX runs on)."""
    gpu = _platform() == "gpu"
    return (
        "sparse"
        if cm.n_states > (SPARSE_FROM_STATES_GPU if gpu else SPARSE_FROM_STATES)
        else "dense"
    )


def linear_parts(cm: CompiledModel, ledger: bool):
    """``(jac, LinearSolver)`` for this model's tier: ``jac(t, z, th)``."""
    from tenqsp.backends import jax_bdf, jax_sparse

    if tier(cm) == "sparse":
        return (
            lambda t, z, th: cm.jacobian_pieces(t, z, th, ledger=ledger),
            jax_sparse.linear_solver(cm, ledger=ledger),
        )
    return lambda t, z, th: cm.jacobian_jax(t, z, th, ledger=ledger), jax_bdf.DENSE


def _unsupported(cm: CompiledModel) -> str | None:
    if any(f is None for f in cm.switch_roots_jax):
        return "a condition on time whose switch times use a function without a JAX form"
    return None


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
):
    """Integrate with the JAX BDF. Same arguments and result as
    ``solve``, plus ``max_steps`` (per segment). There is
    no Radau fallback inside JAX: a failure raises ``SolverError`` naming where, and
    suggesting ``backend="scipy"``."""
    from tenqsp.steady import has_cuts, regimen_to_run

    regimen = regimen_to_run(cm, regimen, params, theta, t_span)
    if has_cuts(regimen):  # resets or steady-state doses: the run in pieces (``steady``)
        from tenqsp import steady

        return steady.solve(
            solve, cm, t_span, times=times, params=params, theta=theta, method=method,
            rtol=rtol, atol=atol, max_step=max_step, ledger=ledger, regimen=regimen,
            initial=initial, max_steps=max_steps, at_dose=at_dose,
        )  # fmt: skip
    if cm.n_states == 0:  # a model given by formulas of t: the scipy path, which runs no solver
        from tenqsp.backends.scipy_backend import solve as scipy_solve

        sol = scipy_solve(
            cm, t_span, times=times, params=params, theta=theta, method=method, rtol=rtol,
            atol=atol, max_step=max_step, ledger=ledger, regimen=regimen, initial=initial,
            at_dose=at_dose,
        )  # fmt: skip
        sol.options["backend"] = "jax"
        return sol
    run = _prepare(
        cm, t_span, times, params, theta, method, rtol, atol, max_step, ledger, regimen, initial,
        max_steps=max_steps, at_dose=at_dose,
    )  # fmt: skip
    t0, t1, t_out, n, th = run.t0, run.t1, run.t_out, run.n, run.th
    infusions, atol_states, y_initial = run.infusions, run.atol_states, run.y_initial
    program = _program(cm, ledger=ledger, model_doses=regimen is None)
    start = time.perf_counter()
    try:
        out = jax.block_until_ready(program(**run.args))
    finally:
        if tier(cm) == "sparse":  # the run's threads get their cores back, also on an error
            from tenqsp.backends import jax_sparse

            jax_sparse.unpin()
    wall = time.perf_counter() - start
    doses = _check(cm, out, run)
    Z = np.asarray(out["ys"])[: t_out.size]
    Y = Z[:, :n]
    stats = {
        k: int(out[k])
        for k in ("n_steps", "n_rejected", "nfev", "njev", "nlu", "segments", "n_events")
    }
    stats["wall_seconds"] = wall
    n_ext = int(out["rec"]["n"])
    stats["extinctions"] = n_ext
    extinctions, removed = [], []
    rec_t, rec_g = np.asarray(out["rec"]["t"]), np.asarray(out["rec"]["g"])
    rec_amount = np.asarray(out["rec"]["amount"])
    for r_ in range(n_ext):
        g = cm.extinction_groups[int(rec_g[r_])]
        te = float(rec_t[r_])
        extinctions.append((te, g.name))
        for member in dict.fromkeys(g.group):
            removed.append((te, member, float(rec_amount[r_, cm.layout.names.index(member)])))
    fired, jumps, path = _event_records(cm, out, th, t0)
    path = Path(path)
    path.over_time = run.over_time
    path.line_slots = list(getattr(cm.plan, "series_slots", {}).values())
    stats["events"] = len(fired)
    book = None
    lag, frac = run.lag, run.frac
    infused = [  # (start, stop, target, rate, fraction arriving), as arrived
        (ts + lag[i], min(te + lag[i], t1), tg, r, float(frac[i]))
        for ts, te, i, r, tg in infusions
        if ts + lag[i] < t1
    ]
    if ledger:
        amounts = np.asarray(out["b_amount"])[: len(run.b_time)]
        given = [  # (arrival, target, amount given, fraction arriving)
            (float(td + lag[i]), tg, float(a), float(frac[i]))
            for td, tg, a, i in zip(run.b_time, run.b_target, amounts, run.b_index, strict=True)
            if td + lag[i] <= t1
        ]
        book = build_ledger(
            cm,
            t_out,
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
            before=run.out_before,
        )
    sol = _solution(
        cm, t_out, Y, th, "BDF (JAX)", stats, [], book, extinctions, fired, path, run.out_before
    )
    sol.doses = doses
    sol.infusions = [(float(a), float(b), tg, float(r * f)) for a, b, tg, r, f in infused]
    user_atol = float(atol_states) if atol_states.ndim == 0 else atol_states.copy()
    sol.options = {
        "method": "BDF",
        "backend": "jax",
        "rtol": rtol,
        "atol": user_atol,
        "max_step": max_step,
    }
    warn_negative(cm, sol, atol_states)
    return sol


def _event_records(cm, out, th, t0):
    """The events that fired (time, name), their jumps for the ledger (time, state, amount
    added, label) and theta from each firing on (``path``), from the run's records."""
    if not cm.events:
        return [], [], [(t0, np.asarray(th).copy())]
    rec = out["erec"]
    count = int(rec["n"])
    t_ = np.asarray(rec["t"])[:count]
    e_ = np.asarray(rec["e"])[:count]
    amount = np.asarray(rec["amount"])[:count]
    thetas = np.asarray(rec["theta"])[:count]
    fired, jumps, path = [], [], [(t0, np.asarray(th).copy())]
    for r_ in range(count):
        ev = cm.events[int(e_[r_])]
        fired.append((float(t_[r_]), ev.name))
        for target in dict.fromkeys(a[1] for a in ev.assign if a[0] == "state"):
            jumps.append(
                (float(t_[r_]), target, float(amount[r_, cm.layout.names.index(target)]),
                 f"event {ev.name}")
            )  # fmt: skip
        if cm.assigned_params:
            p = thetas[r_].copy()
            path.append((float(t_[r_]), p))
    slot = cm.plan.switch_slot
    for _, p in path:
        if slot is not None:
            p[slot] = np.nan
        p[cm.floor_slots] = np.nan
    return fired, jumps, path


class _Run:
    """The host-side inputs of one run (``_prepare``)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _prepare(
    cm, t_span, times, params, theta, method, rtol, atol, max_step, ledger, regimen, initial=None,
    max_steps: int = 100_000, at_dose: str = "after",
):  # fmt: skip
    """Check the arguments and lay them out in slots for the program (shared by
    ``solve``, ``record`` and the replay). ``initial``: the starting state (one
    number per state; NaN: the model's own initial value), or None."""
    if method != "BDF":
        raise ValueError(f"The JAX backend has method 'BDF' only, not {method!r}.")
    from tenqsp.steady import regimen_to_run

    regimen = regimen_to_run(cm, regimen, params, theta, t_span)
    if regimen is not None and regimen.cuts:  # solve and sim.function cut such a run first
        raise ValueError(
            "A regimen with steady-state doses or resets runs in pieces: use m.solve, a "
            "simulator or sim.function, which cut it there."
        )
    why = _unsupported(cm)
    if why is not None:
        raise NotImplementedError(
            f"The JAX backend does not yet handle {why}; use backend='scipy' for this model."
        )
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
    if regimen is None and cm.dose_parts:
        cm.dose_amounts(th)  # raises for a dose that is not finite (a shape off its axis)
    lag, frac = cm.arrival(th)  # raises for a lag or bioavailability below 0
    if times is None:
        t_out, before_req = np.linspace(t0, t1, 201), np.zeros(201, dtype=bool)
    else:
        if np.ndim(times) != 1 or np.size(times) == 0:
            raise ValueError("times must be a non-empty list of numbers.")
        t_out, before_req = marked_times(times)
    check_at_dose(at_dose)
    if np.any(np.diff(t_out) < 0):
        raise ValueError("times must be in increasing order.")
    if t_out[0] < t0 or t_out[-1] > t1:
        raise ValueError(f"times must lie within t_span {t0, t1}.")
    n = cm.n_states
    n_q = len(cm.ledger_entries) if ledger else 0
    atol_states = np.asarray(atol, dtype=np.float64)
    if atol_states.ndim > 1 or atol_states.size not in (1, n) or np.any(atol_states <= 0):
        raise ValueError(f"atol must be a positive number or {n} positive numbers (one per state).")
    shrink = np.sqrt(n / (n + n_q)) if n_q else 1.0  # as the scipy backend (module docstring)
    atol_all = np.concatenate([np.broadcast_to(atol_states * shrink, (n,)), np.full(n_q, np.inf)])

    # doses: (time, index) on the host; amounts may be formulas of theta (the model's doses)
    # a regimen's dose into a field is spread over cells: one slot per cell, with its share
    # (b_event, b_share: which bolus of the regimen each slot comes from, and its fraction)
    b_event = b_share = i_event = i_share = i_formula = None
    if regimen is None:
        b_time = np.array([td for td, _ in cm.dose_schedule], dtype=np.float64)
        b_index = np.array(cm.dose_index, dtype=np.int64)
        b_target = [tg for _, tg in cm.dose_schedule]
        b_amount = None  # from the model's formulas, in JAX
        infusions = []
    else:
        slots_b = [
            (k, b, int(c), w)
            for k, b in enumerate(regimen.boluses)
            for c, w in zip(*cm.event_cells(b.target, b.where, b.shape, th), strict=True)
        ]
        b_time = np.array([b.time for _, b, _, _ in slots_b], dtype=np.float64)
        b_index = np.array([c for _, _, c, _ in slots_b], dtype=np.int64)
        b_target = [b.target for _, b, _, _ in slots_b]
        b_amount = np.array([b.amount * w for _, b, _, w in slots_b], dtype=np.float64)
        b_event = np.array([k for k, _, _, _ in slots_b], dtype=np.int64)
        b_share = np.array([w for _, _, _, w in slots_b], dtype=np.float64)
        slots_i = [
            (k, f, int(c), w)
            for k, f in enumerate(regimen.infusions)
            for c, w in zip(
                *cm.event_cells(f.target, f.where, f.shape, th, "infusion"), strict=True
            )
        ]
        # an infusion whose duration or rate the model sets: its numbers at theta here, and
        # the formula's place (i_formula; -1: none), from which the program moves its end
        values = cm.rate_values(th) if regimen.infusions else None
        numbers = [cm.infusion_numbers(f, values) for f in regimen.infusions]
        infusions = [
            (f.start, f.start + numbers[k][0], c, numbers[k][1] * w, f.target)
            for k, f, c, w in slots_i
        ]
        i_event = np.array([k for k, _, _, _ in slots_i], dtype=np.int64)
        i_share = np.array([w for _, _, _, w in slots_i], dtype=np.float64)
        i_formula = np.array([numbers[k][2] for k, _, _, _ in slots_i], dtype=np.int64)
    for td, tg in zip(b_time, b_target, strict=True):
        if td < t0:
            raise ValueError(f"A dose into '{tg}' at t = {td:g} is before the start t = {t0:g}.")
    for ts, _, _, _, tg in infusions:
        if ts < t0:
            raise ValueError(
                f"An infusion into '{tg}' starts at t = {ts:g}, before the start t = {t0:g}."
            )

    # the output rows: before or after the doses at a dose time (``at_dose``, tq.before)
    arrival = b_time + lag[b_index] if len(b_time) else np.zeros(0)
    t_out, out_before = output_rows(t_out, before_req, at_dose, arrival[arrival <= t1])
    K, M, T = slots(len(b_time)), slots(len(infusions)), slots(t_out.size)
    # switch times of sampled conditions on time: as many slots as the host finds (+ room)
    sw_slots = slots(cm.switch_times(th, (t0, t1)).size) if cm.switch_sampled else 1
    pad = lambda a, k, v: np.concatenate([a, np.full(k - len(a), v)])  # noqa: E731
    args = dict(
        theta=jnp.asarray(th),
        t0=t0,
        t1=t1,
        t_out=jnp.asarray(pad(t_out, T, np.inf)),
        b_time=jnp.asarray(pad(b_time, K, np.inf)),
        b_index=jnp.asarray(pad(b_index, K, 0).astype(np.int64)),
        b_amount=None if b_amount is None else jnp.asarray(pad(b_amount, K, 0.0)),
        i_start=jnp.asarray(pad(np.array([f[0] for f in infusions]), M, np.inf)),
        i_stop=jnp.asarray(pad(np.array([f[1] for f in infusions]), M, np.inf)),
        i_index=jnp.asarray(pad(np.array([f[2] for f in infusions], dtype=np.int64), M, 0)),
        i_rate=jnp.asarray(pad(np.array([f[3] for f in infusions]), M, 0.0)),
        sw_capacity=jnp.zeros(sw_slots),
        rtol=rtol * shrink,
        atol=jnp.asarray(atol_all),
        max_step=float(max_step),
        max_steps=jnp.asarray(int(max_steps), dtype=jnp.int64),  # an input: no new compile
    )
    if out_before.any():  # (none: the program as without, no new compile)
        args["before"] = jnp.asarray(pad(out_before, T, False).astype(bool))
    if cm.rate_exprs:  # infusion durations or rates the model may set: per slot (-1: none)
        f_ = i_formula if i_formula is not None else np.zeros(0, dtype=np.int64)
        w_ = i_share if i_share is not None else np.zeros(0)
        args["i_formula"] = jnp.asarray(pad(f_, M, -1).astype(np.int64))
        args["i_share"] = jnp.asarray(pad(w_, M, 0.0))
    if over_time:
        args.update(series_args(over_time, getattr(cm.plan, "series_slots", {})))
    y_initial = np.asarray(cm.initial_state(th), dtype=np.float64)
    if initial is not None:
        start = np.asarray(initial, dtype=np.float64)
        if start.shape != y_initial.shape:
            raise ValueError(f"initial= has {start.size} numbers; the model has {n} states.")
        args["y_start"] = jnp.asarray(start)
        y_initial = np.where(np.isnan(start), y_initial, start)
    bad = [k for k, v in cm.unpack(y_initial).items() if not np.all(np.isfinite(v))]
    if bad:
        raise ValueError(
            f"The initial values of {bad} are not finite. A shape function may have no mass on "
            "its axis (e.g. a normal centred far outside the axis), or a formula divides by zero."
        )
    return _Run(
        t0=t0, t1=t1, t_out=t_out, n=n, th=th, b_time=b_time, b_index=b_index,
        b_target=b_target, infusions=infusions, atol_states=atol_states, args=args,
        y_initial=y_initial, model_doses=regimen is None, lag=lag, frac=frac,
        b_event=b_event, b_share=b_share, i_event=i_event, i_share=i_share,
        out_before=out_before,
        over_time=over_time,
    )  # fmt: skip


def series_args(over_time, line_slots=None) -> dict:
    """The program's inputs for parameters given over time: one row per series, padded to
    the longest (times +inf, values the last): ``ser_t``, ``ser_v``, ``ser_n`` (points),
    ``ser_idx`` (theta entry), ``ser_kind`` (0 next, 1 previous, 2 linear), and for a line
    the theta slots of its slope and start (``ser_line``; a step series: its own entry
    twice, written with its own value)."""
    line_slots = line_slots or {}
    rows = list(over_time.values())
    K = slots(max(s.times.size for _, s in rows))
    kinds = {"next": 0, "previous": 1, "linear": 2}
    t = np.full((len(rows), K), np.inf)
    v = np.zeros((len(rows), K))
    for j, (_, s) in enumerate(rows):
        m = s.times.size
        t[j, :m] = s.times
        vals = np.asarray(s.values, dtype=np.float64)
        v[j, :m], v[j, m:] = vals, vals[-1]
    return dict(
        ser_t=jnp.asarray(t),
        ser_v=jnp.asarray(v),
        ser_n=jnp.asarray([s.times.size for _, s in rows], dtype=jnp.int64),
        ser_idx=jnp.asarray([i for i, _ in rows], dtype=jnp.int64),
        ser_kind=jnp.asarray([kinds[s.interpolate] for _, s in rows], dtype=jnp.int64),
        ser_line=jnp.asarray(
            [line_slots[nm] if s.interpolate == "linear" else (i, i)
             for nm, (i, s) in over_time.items()],
            dtype=jnp.int64,
        ).reshape(len(rows), 2),
    )  # fmt: skip


def series_values(ser_t, ser_v, ser_n, ser_kind, a, b):
    """Each series' value on the segment ``(a, b)`` (no change inside): a step series' value
    at its midpoint; a linear one's at ``a``. Differentiable in ``ser_v``."""
    mid = 0.5 * (a + b)

    def one(t, v, n, kind):
        last = n - 1
        i_next = jnp.clip(jnp.searchsorted(t, mid, side="left"), 0, last)
        i_prev = jnp.clip(jnp.searchsorted(t, mid, side="right") - 1, 0, last)
        # linear at a: between point i and i+1 (flat outside)
        i = jnp.clip(jnp.searchsorted(t, a, side="right") - 1, 0, last)
        j = jnp.minimum(i + 1, last)
        span = jnp.where(j > i, t[j] - t[i], 1.0)
        w = jnp.where((j > i) & (a >= t[0]), jnp.clip((a - t[i]) / span, 0.0, 1.0), 0.0)
        lin = jnp.where(a < t[0], v[0], v[i] + w * (v[j] - v[i]))
        return jnp.where(kind == 0, v[i_next], jnp.where(kind == 1, v[i_prev], lin))

    return jax.vmap(one)(ser_t, ser_v, ser_n, ser_kind)


def series_lines(th, ser_t, ser_v, ser_n, ser_kind, ser_idx, ser_line, a, b):
    """``th`` with each series' value on the segment ``(a, b)``, and for a line its slope
    and start ``a`` (``CompiledModel.linear_series``)."""
    th = th.at[ser_idx].set(series_values(ser_t, ser_v, ser_n, ser_kind, a, b))
    mid = 0.5 * (a + b)

    def slope(t, v, n):
        k = jnp.searchsorted(t, mid, side="right") - 1
        inside = (k >= 0) & (k < n - 1)
        k0, k1 = jnp.clip(k, 0, t.shape[0] - 1), jnp.clip(k + 1, 0, t.shape[0] - 1)
        span = jnp.where(inside, t[k1] - t[k0], 1.0)
        return jnp.where(inside, (v[k1] - v[k0]) / span, 0.0)

    lin = ser_kind == 2
    s = jax.vmap(slope)(ser_t, ser_v, ser_n)
    th = th.at[ser_line[:, 0]].set(jnp.where(lin, s, th[ser_line[:, 0]]))
    return th.at[ser_line[:, 1]].set(jnp.where(lin, a, th[ser_line[:, 1]]))


def series_at(ser_t, ser_v, ser_n, ser_kind, T):
    """Each series' value at the times ``T``: ``(series, len(T))``; at a given time that
    point's own value (``tenqsp.series.series.at``)."""

    def one(t, v, n, kind):
        last = n - 1
        i_next = jnp.clip(jnp.searchsorted(t, T, side="left"), 0, last)
        i_prev = jnp.clip(jnp.searchsorted(t, T, side="right") - 1, 0, last)
        i = jnp.clip(i_prev, 0, last)
        j = jnp.minimum(i + 1, last)
        span = jnp.where(j > i, t[j] - t[i], 1.0)
        w = jnp.where(j > i, jnp.clip((T - t[i]) / span, 0.0, 1.0), 0.0)
        lin = jnp.where(T < t[0], v[0], v[i] + w * (v[j] - v[i]))
        return jnp.where(kind == 0, v[i_next], jnp.where(kind == 1, v[i_prev], lin))

    return jax.vmap(one)(ser_t, ser_v, ser_n, ser_kind)


def _check(cm, out, run) -> list:
    """The doses as they arrived (time, target, amount, rise); raises SolverError on a
    failed run."""
    b_target, b_index, t1, th = run.b_target, run.b_index, run.t1, run.th
    b_time = run.b_time + run.lag[b_index]  # arrival times (m.lag)
    atol_states = run.atol_states
    status = int(out["status"])
    arrived = np.asarray(out["b_amount"])[: len(b_time)] * run.frac[b_index]
    measure = np.asarray(cm.measure(th))
    spread = cm.dose_spread if run.model_doses else [False] * len(b_time)
    doses = [  # a field dose's cells with no share are not listed
        (float(td), tg, float(a), float(a / measure[i]))
        for td, tg, a, i, sp_ in zip(b_time, b_target, arrived, b_index, spread, strict=True)
        if td <= t1 and not (sp_ and a == 0)
    ]
    if status == TOO_MANY_EXTINCTIONS:
        raise SolverError(
            f"More than {EXTINCTION_RECORDS} extinctions in one run on the JAX backend; use "
            "backend='scipy' for this run."
        )
    if status == BAD_ARRIVAL:
        raise SolverError(
            "A lag or bioavailability is below 0 or not finite, or an infusion duration or "
            "rate set by the model is not above 0."
        )
    if status == ENDLESS_EVENTS:
        raise SolverError(
            f"Events trigger each other endlessly at t = {float(out['t']):g} (more than "
            f"{MAX_ROUNDS} rounds)."
        )
    if status == TOO_MANY_FIRINGS:
        raise SolverError(
            f"More than {EVENT_RECORDS} event firings in one run on the JAX backend; use "
            "backend='scipy' for this run."
        )
    if status in (BAD_REGIMEN, SWITCH_CAPACITY):  # pragma: no cover - the host checks first
        raise SolverError(f"The run cannot start: status {status}.")
    if status == TOO_MANY_EVENTS:
        raise SolverError(
            f"More than {MAX_EVENTS} switch events by t = {float(out['t']):g}: a condition keeps "
            "flipping back and forth (the model pushes itself back across it). Replace the "
            "switch by a smooth form, e.g. with sigmoid."
        )
    if status != OK:
        hint = ""
        k = int(out["k_switch"])
        if k >= 0 and float(out["t_switch"]) == float(out["a_fail"]):
            hint = (
                f" The condition '{cm.switch_events[k]}' had just switched at t = "
                f"{float(out['a_fail']):g}; if the model pushes itself straight back across it, "
                "the solution slides along the boundary and no step size works. Replace the "
                "switch by a smooth form (e.g. with sigmoid), or model what happens on the "
                "boundary."
            )
        if not hint:
            hint = dose_hint(doses, float(out["t"]), float(atol_states.min()))
        ys = np.asarray(out["ys"])[: run.t_out.size, : run.n]
        reached = run.t_out <= float(out["t"])  # later rows hold no solution
        tails = negative_tails(cm, run.t_out[reached], ys[reached], atol_states, run.th)
        tails = f" Before the failure, {tails}" if tails else ""
        if not hint:
            hint = tails
        if status == NOT_FINITE:  # not the solver's fault: no other solver does better
            raise SolverError(
                f"The JAX solver stopped at t = {float(out['t']):g}: {STATUS_TEXT[status]}. "
                "Check the parameter values and the formulas that divide or take logarithms."
                f"{tails}"
            )
        raise SolverError(
            f"The JAX solver failed at t = {float(out['t']):g} ({STATUS_TEXT[status]}).{hint} "
            "The scipy backend retries a failing segment with Radau: try backend='scipy'."
        )
    return doses


TINY = float(np.finfo(np.float64).tiny)  # as the scipy backend: event offsets
MAX_EVENTS = 10_000  # as the scipy backend
TOO_MANY_EVENTS = 4
TOO_MANY_EXTINCTIONS = 5
ENDLESS_EVENTS = 10  # events triggering each other at one instant, more than MAX_ROUNDS rounds
TOO_MANY_FIRINGS = 11  # more event firings than EVENT_RECORDS
EVENT_RECORDS = 1024  # event firings recorded per run (time, event, amounts added, theta)
MAX_ROUNDS = 100  # as the scipy backend
REPLAY_ROUNDS = 8  # rounds of events at one instant the record keeps (for the replay)
BAD_ARRIVAL = 6  # a lag or bioavailability below 0 (checked on the host before a solve)
BAD_REGIMEN = 7  # a dose or infusion before the start, or a negative amount, rate or duration
SWITCH_CAPACITY = 8  # more switch times than the slots sized at the scenario's values
EXTINCTION_RECORDS = 256  # extinctions recorded per run (time, group, amounts removed)
NO_STEP = 2**62  # "first step" of an unused segment row: after every step, so sorted


def arrive(
    cm, theta, geom, measure, b_time, b_index, b_amount, i_start, i_stop, i_index, i_rate,
    i_formula=None, i_share=None,
):  # fmt: skip
    """Doses as they arrive (``m.lag``, ``m.bioavailability``): bolus times and infusion
    starts and stops shifted by the lag of their place, amounts and rates scaled by its
    bioavailability, as rises of the state's value; and whether any lag or bioavailability
    (or infusion duration or rate set by the model) is below 0 or not finite. Shared by the
    program and the replay.

    An infusion whose duration (or rate) the model sets (``i_formula``: the place of its
    formula in ``cm.rate_exprs``, -1 for none) keeps its amount (rate x duration as given)
    and takes the formula's value at ``theta``: its end moves with the parameter, as a lag
    moves it (``i_share``: its slot's share of the amount, for a rate)."""
    lag, frac = cm._arrival_impl(theta, geom)
    bad_rates = False
    if i_formula is not None and cm.rate_exprs:
        values = cm._rates_impl(theta, geom)
        used = i_formula >= 0
        j = jnp.where(used, i_formula, 0)
        v = values[j]
        is_rate = jnp.asarray(cm.rate_kinds)[j] == 2
        v_ok = jnp.where(used & (v > 0), v, 1.0)  # safe divisors (NaN-free derivatives)
        share = jnp.where(used & (i_share > 0), i_share, 1.0)
        amount = i_rate * jnp.where(used, i_stop - i_start, 0.0)
        rate_new = jnp.where(is_rate, v_ok * share, amount / v_ok)
        dur_new = jnp.where(is_rate, amount / (v_ok * share), v_ok)
        i_stop = jnp.where(used, i_start + dur_new, i_stop)
        i_rate = jnp.where(used, rate_new, i_rate)
        bad_rates = jnp.any(used & ~(jnp.isfinite(v) & (v > 0)))
    b_time = b_time + lag[b_index]
    i_start, i_stop = i_start + lag[i_index], i_stop + lag[i_index]
    rise = b_amount * frac[b_index] / measure[b_index]
    i_rise = i_rate * frac[i_index] / measure[i_index]
    bad = ~jnp.all(jnp.isfinite(lag) & (lag >= 0) & jnp.isfinite(frac) & (frac >= 0))
    return b_time, i_start, i_stop, rise, i_rise, bad | bad_rates


def _program(
    cm: CompiledModel,
    *,
    ledger: bool,
    model_doses: bool,
    record: int = 0,
    steer: bool = False,
    forward: int = 0,
):
    """The jitted solve for this model and these options, built once (shared by every model
    with the same structure, like the rest of the build). ``record``: if positive, the run
    is recorded for the replay (step 4.4a), with room for that many steps and segments.

    ``steer`` (step 4.4d, design note §6.3): the program takes ``dot=``, a direction of its
    inputs (``theta``, ``b_time``, ``b_amount``, ``i_start``, ``i_stop``, ``i_rate``), and the
    derivative of the solution along it steers the steps (``bdf``,
    ``sens=``). The derivative is carried across boundaries with the jump a moving dose or
    infusion boundary makes (the right-hand side before minus after, times how fast the
    boundary moves); across an event it is kept as it is (zero for a group zeroed there):
    it only chooses steps, the derivatives themselves come from the replay.

    ``forward`` (a number of directions p): forward sensitivities, no record and no replay.
    ``dot=`` then holds p directions (a leading axis of p on each entry); the derivative of
    the solution along each is carried with it (all in the error test) and written at the
    output times after the state (``ys``: n + p x n columns, direction by direction). Across
    a moving boundary it jumps as above; across an event, by its time's derivative
    (implicit: dt* = -(dg along the direction) / (dg/dt)), s+ = Z (s- + f- dt*) - f+ dt*,
    with Z the zeroing of the groups that die there. These are the derivatives of the exact
    solution, computed to the solver's tolerance (the replay's are those of the computed
    solution, to round-off)."""
    if record and ledger:
        raise ValueError("A recorded run has no ledger.")
    if steer and ledger:
        raise ValueError("A steered run has no ledger.")
    if forward and (ledger or record or steer):
        raise ValueError("A forward-sensitivity run has no ledger, record or steering.")
    P = forward
    key = ("jax_program", ledger, model_doses) + ((record,) if record else ())
    key += ("steer",) if steer else ()
    key += (("forward", forward),) if forward else ()
    key += ("sparse",) if tier(cm) == "sparse" else ()
    if key in cm._lazy:
        return cm._lazy[key]
    cm.sparse_structure  # noqa: B018 - built here, outside any trace (it is cached on cm)
    jac_of, linear = linear_parts(cm, ledger)
    geom = cm.geom
    rhs = cm._aug_impl if ledger else cm._rhs_impl
    n = cm.n_states
    slot = cm.plan.switch_slot  # conditions on time: constant on a segment (ADR 0006)
    E = len(cm.switch_events)  # state-dependent conditions: events
    groups = cm.extinction_groups  # extinction groups: events too
    G = len(groups)
    members = jnp.asarray(np.array([g.members for g in groups], dtype=bool).reshape(G, n))
    thr = jnp.asarray(np.array([g.threshold for g in groups], dtype=np.float64))
    floorable = [i for i, g in enumerate(groups) if any(g is f for f in cm._floors)]
    floor_group = np.array(floorable, dtype=np.int64)
    floor_nf = np.array([groups[i].noise_floor for i in floorable], dtype=bool)
    floor_slot = np.array(cm.floor_slots, dtype=np.int64)
    names = cm.layout.names
    NE, NA = len(cm.events), len(cm.event_atoms)  # events, and the comparisons they watch
    uses = np.zeros((NE, NA), dtype=bool)
    for k_, e_ in enumerate(cm.events):
        uses[k_, list(e_.atoms)] = True
    once_ = np.array([e_.once for e_ in cm.events], dtype=bool)
    state_name = np.zeros(n, dtype=np.int64)
    for li, name in enumerate(names):
        state_name[cm.layout.slices[name]] = li

    def program(
        theta,
        t0,
        t1,
        t_out,
        b_time,
        b_index,
        b_amount,
        i_start,
        i_stop,
        i_index,
        i_rate,
        sw_capacity,
        rtol,
        atol,
        max_step,
        max_steps,
        y_start=None,
        dot=None,
        before=None,
        ser_t=None,
        ser_v=None,
        ser_n=None,
        ser_idx=None,
        ser_kind=None,
        ser_line=None,
        i_formula=None,
        i_share=None,
    ):
        n_all = atol.shape[0]
        SER = ser_t is not None  # parameters given over time
        ser_t_flat = ser_t.reshape(-1) if SER else jnp.zeros(0)

        def inputs(theta, b_time, b_amount, i_start, i_stop, i_rate, y_st=None):
            measure = cm._measure_impl(theta, geom)
            if model_doses:
                k = b_time.shape[0]
                amounts = cm._dose_impl(theta, geom)
                b_amount = jnp.zeros(k).at[: amounts.shape[0]].set(amounts)
            b_time, i_start, i_stop, rise, i_rise, bad = arrive(
                cm, theta, geom, measure, b_time, b_index, b_amount, i_start, i_stop, i_index,
                i_rate, i_formula, i_share,
            )  # fmt: skip
            y0 = cm._y0_impl(theta, geom)
            if y_st is not None:  # a given starting state (a pre-run's end, or a piece's
                # start: with a tangent, ``dot["y_start"]``; NaN: the model's own value)
                y0 = jnp.where(jnp.isnan(y_st), y0, y_st)
            return (measure, b_amount, b_time, i_start, i_stop, rise, i_rise, y0), bad

        if model_doses:
            b_amount = jnp.zeros_like(b_time)
        primals = (theta, b_time, b_amount, i_start, i_stop, i_rate)
        names_in = ("theta", "b_time", "b_amount", "i_start", "i_stop", "i_rate")
        if y_start is not None:
            primals += (y_start,)
            names_in += ("y_start",)
        carry = steer or P
        if carry:
            lead = (P,) if P else ()
            tangents = tuple(
                jnp.zeros(lead + p.shape) if dot.get(k) is None else dot[k]
                for k, p in zip(names_in, primals, strict=True)
            )

            def jvp_inputs(tangents):
                return jax.jvp(inputs, primals, tangents, has_aux=True)

            if P:  # p directions at once
                got, dgot, bad_arrival = jax.vmap(jvp_inputs, out_axes=(None, 0, None))(tangents)
            else:
                got, dgot, bad_arrival = jvp_inputs(tangents)
            theta_dot = theta_dot_raw = tangents[0]
            if slot is not None:  # constant on each segment: not moved here
                theta_dot = theta_dot.at[..., slot].set(0.0)
            if floor_slot.size:
                theta_dot = theta_dot.at[..., floor_slot].set(0.0)
            _, _, b_time_dot, i_start_dot, i_stop_dot, rise_dot, i_rise_dot, y0_dot = dgot
        else:
            got, bad_arrival = inputs(*primals)
        measure, b_amount, b_time, i_start, i_stop, rise, i_rise, y0 = got
        z = jnp.concatenate([y0, jnp.zeros(n_all - n)])
        if slot is not None:
            sw_times, sw_over = cm.switch_times_jax(
                theta, t0, t1, sw_capacity.shape[0], overflow=True
            )
        else:
            sw_times, sw_over = jnp.full((1,), jnp.inf), jnp.bool_(False)
        sw_dot = jnp.zeros((P, sw_times.shape[0])) if P else None
        if P and slot is not None:  # the switch times move with theta

            def sw_along(thd):
                return jax.jvp(
                    lambda th: cm.switch_times_jax(th, t0, t1, sw_capacity.shape[0]),
                    (theta,),
                    (thd,),
                )[1]

            sw_dot = jnp.where(jnp.isfinite(sw_times), jax.vmap(sw_along)(theta_dot_raw), 0.0)
        # a regimen moved out of range (sim.function at a new x; solve checks on the host)
        bad_regimen = (
            jnp.any(b_time < t0)
            | jnp.any(i_start < t0)
            | jnp.any(i_stop < i_start)
            | jnp.any(b_amount < 0)
            | jnp.any(i_rate < 0)
        )

        W = measure[None, :] * members  # (G, n): a group's total is W[g] @ y
        # a group that stays extinct is held only if this run doses into none of its states
        hit_b = jnp.isfinite(b_time) & (b_time <= t1)
        hit_i = jnp.isfinite(i_start) & (i_start < t1)
        dosed_into = jnp.zeros(n_all, dtype=bool).at[b_index].max(hit_b).at[i_index].max(hit_i)
        holds = jnp.asarray([g.stays_extinct for g in groups], dtype=bool) & ~jnp.any(
            members & dosed_into[None, :n], axis=1
        )

        def totals(z):
            return W @ z[:n]

        def floored(armed, died):
            """Which floorable groups are floored: disarmed, and with a noise floor, or
            staying extinct once they have died (ADR 0005)."""
            fg = floor_group
            return ~armed[fg] & (jnp.asarray(floor_nf) | (holds[fg] & died[fg]))

        def with_floors(th, armed, died):
            if floor_group.size == 0:
                return th
            return th.at[floor_slot].set(jnp.where(floored(armed, died), 1.0, 0.0))

        def extinct(i, te, z, armed, rec, when, zm):
            """Group i to zero (if ``when``), its amount booked as removed; ``zm`` marks the
            groups zeroed."""
            gone = jnp.where(members[i], z[:n] * measure, 0.0)
            by_name = jax.ops.segment_sum(gone, jnp.asarray(state_name), len(names))
            z = jnp.where(when, z.at[:n].set(jnp.where(members[i], 0.0, z[:n])), z)
            armed = jnp.where(when, armed.at[i].set(False), armed)
            k = jnp.minimum(rec["n"], EXTINCTION_RECORDS - 1)
            rec = {
                "t": jnp.where(when, rec["t"].at[k].set(te), rec["t"]),
                "g": jnp.where(when, rec["g"].at[k].set(i), rec["g"]),
                "amount": jnp.where(when, rec["amount"].at[k].set(-by_name), rec["amount"]),
                "n": rec["n"] + jnp.where(when, 1, 0),
            }
            return z, armed, rec, zm.at[i].set(zm[i] | when)

        def apply_doses(z, at):
            hit = b_time == at
            return z.at[b_index].add(jnp.where(hit, rise, 0.0))

        def segment_inputs(a, armed, died, th_run=None):
            """theta and the infusion input of the segment starting at ``a`` (``th_run``: the
            run's theta, with the values events set; default the starting one)."""
            th_run = theta if th_run is None else th_run
            b, _ = next_boundary(a)
            mid = 0.5 * (a + jnp.minimum(b, t1))
            th = th_run if slot is None else th_run.at[slot].set(mid)
            th, _ = over_time(th, None, a, jnp.minimum(b, t1))
            th = with_floors(th, armed, died)
            on = (i_start <= mid) & (mid < i_stop)
            return th, jnp.zeros(n_all).at[i_index].add(jnp.where(on, i_rise, 0.0)), on

        def across(at, at_dot, z_before, z_after, s_before, f_before, armed_after, died_after):
            """The derivative just after the boundary at ``at`` (moving at ``at_dot``): its
            doses' amounts, and the jump of the right-hand side (before minus after)."""
            hit = b_time == at
            th_a, u_a, _ = segment_inputs(at, armed_after, died_after)
            f_after = rhs(at, z_after, th_a, geom) + u_a

            def one(at_dot, s_before, rise_dot):
                s = s_before.at[b_index].add(jnp.where(hit, rise_dot, 0.0))
                return s + (f_before - f_after) * at_dot

            return (
                jax.vmap(one)(at_dot, s_before, rise_dot) if P else one(at_dot, s_before, rise_dot)
            )

        def next_boundary(a):
            """The next boundary after ``a``, and which candidate it is (for the replay:
            dose times, infusion starts, infusion stops, switch times, then t1)."""
            cands = jnp.concatenate(
                [b_time, i_start, i_stop, sw_times, ser_t_flat, jnp.array([t1])]
            )
            later = jnp.where(cands > a, cands, jnp.inf)
            k = jnp.argmin(later)
            return later[k], k

        def over_time(th, thd, a, b):
            """theta (and its derivative) on the segment ``(a, b)`` with the values of the
            parameters given over time (a line's slope and start too)."""
            if not SER:
                return th, thd
            th_new = series_lines(th, ser_t, ser_v, ser_n, ser_kind, ser_idx, ser_line, a, b)
            if thd is None:
                return th_new, None
            touched = jnp.concatenate([ser_idx, ser_line[:, 0], ser_line[:, 1]])
            v_dot = dot.get("ser_v") if dot else None
            if v_dot is None:  # the series' values do not move: their entries are fixed
                return th_new, thd.at[..., touched].set(0.0)

            def along(vd):
                return jax.jvp(
                    lambda v_: series_lines(
                        th, ser_t, v_, ser_n, ser_kind, ser_idx, ser_line, a, b
                    ),
                    (ser_v,),
                    (vd,),
                )[1]

            moved = jax.vmap(along)(v_dot) if P else along(v_dot)
            return th_new, thd.at[..., touched].set(moved[..., touched])

        def switch_values(t, z, th):
            return cm._switch_impl(t, z[:n], th, geom)

        def aim(t, z, th):  # watch each switch for the crossing away from where it stands
            v = switch_values(t, z, th)
            return jnp.where(v > 0, -1.0, jnp.where(v < 0, 1.0, 0.0))

        def seg_cond(s):
            return (s["a"] < t1) & (s["status"] == OK)

        def ev_raw(t, z, th):  # the events' values (groups, switches, then the comparisons
            # of event conditions), theta's measure
            v = (cm._measure_impl(th, geom)[None, :] * members) @ z[:n] - thr
            parts = [v]
            if E:
                parts.append(switch_values(t, z, th))
            if NA:
                parts.append(cm._event_values_impl(t, z[:n], th, geom))
            return jnp.concatenate(parts)

        # ---------------------------------------------------------------- events
        def atom_values(t, z, th):
            return cm._event_values_impl(t, z[:n], th, geom)

        def atom_sides(t, z, th, pin, pin_on, pin_d):
            """The side of 0 of each comparison; a pinned one (just crossed, its value ~0)
            keeps its side until its value is on that side by itself, or has gone back past
            0 by more than ``pin_d`` (round-off: it touched the boundary and turned)."""
            v = atom_values(t, z, th)
            sd = jnp.sign(v)
            pin_on = pin_on & (sd != pin) & (jnp.abs(v) <= pin_d)
            return jnp.where(pin_on, pin, sd), v, pin_on

        def cascade(t, z, th, was, may, pin, pin_on, pin_d, erec):
            """Fire the events whose condition went from false to true, in written order,
            each seeing the ones before; again while one fires (as the scipy backend).
            Returns the new state and theta, and which events fired in which round."""

            def body(c):
                z, th, was, may, pin_on, erec, fires, rnd, _ = c
                sd, v, pin_on = atom_sides(t, z, th, pin, pin_on, pin_d)
                truth = cm.event_truth_jax(sd)
                due = truth & ~was & may  # all found at the round's start fire, in order
                was = truth
                now = jnp.bool_(False)
                for k in range(NE):
                    fire = due[k]
                    y_new, th_new = cm._event_jump_impl(k, t, z[:n], th, geom)
                    added = jax.ops.segment_sum(
                        (y_new - z[:n]) * measure, jnp.asarray(state_name), len(names)
                    )
                    z = jnp.where(fire, z.at[:n].set(y_new), z)
                    th = jnp.where(fire, th_new, th)
                    may = may.at[k].set(may[k] & ~(fire & once_[k]))
                    j = jnp.minimum(erec["n"], EVENT_RECORDS - 1)
                    erec = {
                        "t": jnp.where(fire, erec["t"].at[j].set(t), erec["t"]),
                        "e": jnp.where(fire, erec["e"].at[j].set(k), erec["e"]),
                        "amount": jnp.where(fire, erec["amount"].at[j].set(added), erec["amount"]),
                        "theta": jnp.where(fire, erec["theta"].at[j].set(th), erec["theta"]),
                        "n": erec["n"] + jnp.where(fire, 1, 0),
                    }
                    fires = fires.at[jnp.minimum(rnd, MAX_ROUNDS - 1), k].set(fire)
                    v_new = atom_values(t, z, th)
                    pin_on = pin_on & ~(fire & (v_new != v))  # moved by the jump
                    v = jnp.where(fire, v_new, v)
                    now = now | fire
                # a condition the round made false has fallen; one it made true fires next
                sd, _, pin_on = atom_sides(t, z, th, pin, pin_on, pin_d)
                was = jnp.where(now, was & cm.event_truth_jax(sd), was)
                return z, th, was, may, pin_on, erec, fires, rnd + 1, now

            def cond(c):
                return (c[7] == 0) | (c[8] & (c[7] <= MAX_ROUNDS))

            fires0 = jnp.zeros((MAX_ROUNDS, NE), dtype=bool)
            out = jax.lax.while_loop(
                cond, body, (z, th, was, may, pin_on, erec, fires0, jnp.int64(0), jnp.bool_(True))
            )
            z, th, was, may, pin_on, erec, fires, rnd, still = out
            endless = still & (rnd > MAX_ROUNDS)
            return z, th, was, may, pin_on, erec, fires, rnd, jnp.any(fires), endless

        def settle_map(y, th, t, zm1, dose_hit, rise_in, fires, rounds, zm2):
            """What happens at one instant, as a function of the state and theta with every
            decision fixed (for the derivatives): groups ``zm1`` zeroed, doses, the events that
            fired in each round, then groups ``zm2`` zeroed."""
            if G:
                keep1 = ~jnp.any(zm1[:, None] & members, axis=0)
                y = y.at[:n].set(jnp.where(keep1, y[:n], 0.0))
            y = y.at[b_index].add(jnp.where(dose_hit, rise_in, 0.0))

            def body(r, c):
                y, th = c
                for k in range(NE):
                    y_new, th_new = cm._event_jump_impl(k, t, y[:n], th, geom)
                    f = fires[r, k]
                    y = jnp.where(f, y.at[:n].set(y_new), y)
                    th = jnp.where(f, th_new, th)
                return y, th

            y, th = jax.lax.fori_loop(0, jnp.minimum(rounds, MAX_ROUNDS), body, (y, th))
            if G:
                keep2 = ~jnp.any(zm2[:, None] & members, axis=0)
                y = y.at[:n].set(jnp.where(keep2, y[:n], 0.0))
            return y, th

        def event_jump(r, k, th, u, S, z_ev, zm, armed_ev, died_ev, dosed, b, d_watch):
            """Forward sensitivities just after the event that ended this segment (``forward``
            in the docstring): the event time moves with each direction; the solution's slope
            before and after it is the right-hand side on each side (a switch: read just off
            the crossing, on either side, as the replay does)."""
            t_e, y_e = r.t, r.y
            grad_g = jax.grad(lambda zz: ev_raw(t_e, zz, th)[k])(y_e)
            is_switch = k >= G
            v_dir = d_watch[jnp.maximum(k - G, 0)] if E else 0.0
            f_mid = rhs(t_e, y_e, th, geom) + u
            rate0 = jnp.vdot(grad_g, f_mid)
            # the side the run came from: g had the sign opposite to the watched crossing
            before = jnp.where(v_dir != 0, -v_dir, -jnp.sign(rate0))
            norm = jnp.sqrt(jnp.sum(grad_g**2))
            nudge = 1e-8 * jnp.max(jnp.abs(y_e)) / jnp.where(norm == 0, 1.0, norm)
            off = jnp.where(is_switch, nudge, 0.0) * grad_g
            f_before = rhs(t_e, y_e + before * off, th, geom) + u
            th_n, u_n, _ = segment_inputs(t_e, armed_ev, died_ev)
            f_after = rhs(t_e, z_ev - before * off, th_n, geom) + u_n
            g_t = jax.jvp(lambda tt: ev_raw(tt, y_e, th)[k], (t_e,), (jnp.ones_like(t_e),))[1]
            rate = g_t + jnp.vdot(grad_g, f_before)
            keep = ~jnp.any(zm[:, None] & members, axis=0) if G else jnp.ones(n, dtype=bool)
            keep = jnp.concatenate([keep, jnp.ones(n_all - n, dtype=bool)])
            hit = (b_time == b) & dosed

            def one(s_, theta_dot, rise_dot):
                dg = jax.jvp(lambda zz, tt: ev_raw(t_e, zz, tt)[k], (y_e, th), (s_, theta_dot))[1]
                dt = -dg / jnp.where(rate == 0, 1.0, rate)
                s_new = jnp.where(keep, s_ + f_before * dt, 0.0) - f_after * dt
                return s_new.at[b_index].add(jnp.where(hit, rise_dot, 0.0))

            return jax.vmap(one)(S, theta_dot, rise_dot)

        def across_events(at, at_dot, y_before, z_after, S, Td, f_before, th, armed_after,
                          died_after, th_after, fires, rounds, zm2):  # fmt: skip
            """As ``across``, with the events that fired at the boundary: s+ = J (s- + rise +
            f- at_dot) + J_theta theta_dot - f+ at_dot, J the instant's map (``settle_map``);
            theta_dot changes where events set parameters."""
            hit = b_time == at
            th_a, u_a, _ = segment_inputs(at, armed_after, died_after, th_after)
            f_after = rhs(at, z_after, th_a, geom) + u_a
            none = jnp.zeros(G, dtype=bool)

            def one(at_dot, s_, theta_dot, rise_dot):  # the instant's time moves too (t = ...)
                _, (s_out, thd_out) = jax.jvp(
                    lambda yy, th_, rr, ti: settle_map(
                        yy, th_, ti, none, hit, rr, fires, rounds, zm2
                    ),
                    (y_before, th, rise, at),
                    (s_ + f_before * at_dot, theta_dot, rise_dot, at_dot),
                )
                return s_out - f_after * at_dot, thd_out

            return jax.vmap(one)(at_dot, S, Td, rise_dot) if P else one(at_dot, S, Td, rise_dot)

        def event_jump_events(r, k, th, u, S, Td, z_after, armed_after, died_after, th_after,
                              zm1, dosed, b, d_all, fires, rounds, zm2):  # fmt: skip
            """As ``event_jump``, through the whole instant (groups zeroed, doses, the events
            that fired, groups zeroed again) by the derivative of ``settle_map``."""
            t_e, y_e = r.t, r.y
            grad_g = jax.grad(lambda zz: ev_raw(t_e, zz, th)[k])(y_e)
            is_cond = k >= G  # a switch or an event's comparison
            v_dir = d_all[jnp.maximum(k - G, 0)] if d_all.shape[0] else 0.0
            f_mid = rhs(t_e, y_e, th, geom) + u
            rate0 = jnp.vdot(grad_g, f_mid)
            before = jnp.where(v_dir != 0, -v_dir, -jnp.sign(rate0))
            norm = jnp.sqrt(jnp.sum(grad_g**2))
            nudge = 1e-8 * jnp.max(jnp.abs(y_e)) / jnp.where(norm == 0, 1.0, norm)
            off = jnp.where(is_cond, nudge, 0.0) * grad_g
            g_t = jax.jvp(lambda tt: ev_raw(tt, y_e, th)[k], (t_e,), (jnp.ones_like(t_e),))[1]
            # a condition on time and parameters only (a parameter set by events) does not see
            # the state's nudge: read it just off the crossing in time instead
            on_time = is_cond & (norm == 0) & (g_t != 0)
            dt_off = jnp.where(on_time, 1e-8 * jnp.maximum(1.0, jnp.abs(t_e)), 0.0) * jnp.sign(g_t)
            f_before = rhs(t_e + before * dt_off, y_e + before * off, th, geom) + u
            th_n, u_n, _ = segment_inputs(t_e, armed_after, died_after, th_after)
            f_after = rhs(t_e - before * dt_off, z_after - before * off, th_n, geom) + u_n
            rate = g_t + jnp.vdot(grad_g, f_before)
            hit = (b_time == b) & dosed

            def one(s_, theta_dot, rise_dot):
                dg = jax.jvp(lambda zz, tt: ev_raw(t_e, zz, tt)[k], (y_e, th), (s_, theta_dot))[1]
                dt = -dg / jnp.where(rate == 0, 1.0, rate)
                _, (s_out, thd_out) = jax.jvp(
                    lambda yy, th_, rr, ti: settle_map(
                        yy, th_, ti, zm1, hit, rr, fires, rounds, zm2
                    ),
                    (y_e, th, rise, t_e),
                    (s_ + f_before * dt, theta_dot, rise_dot, dt),
                )
                return s_out - f_after * dt, thd_out

            return jax.vmap(one)(S, Td, rise_dot) if P else one(S, Td, rise_dot)

        def seg_body(s):
            a = s["a"]
            b, b_which = next_boundary(a)
            b = jnp.minimum(b, t1)
            mid = 0.5 * (a + b)
            th_run = s["theta"] if NE else theta  # with the values events have set
            thd = s["thd"] if (NE and carry) else (theta_dot if carry else None)
            th_base = th_run if slot is None else th_run.at[slot].set(mid)
            th_base, thd = over_time(th_base, thd, a, b)
            th = with_floors(th_base, s["armed"], s["died"])
            armed, died = s["armed"], s["died"]
            on = (i_start <= mid) & (mid < i_stop)
            u = jnp.zeros(n_all).at[i_index].add(jnp.where(on, i_rise, 0.0))
            d = jnp.where(s["fresh"], aim(a, s["z"], th), s["d"]) if E else s["d"]
            d_watch = d
            if NE:  # the comparisons of events that may still fire, away from their side
                pin, pin_on, pin_d = s["pin"], s["pin_on"], s["pin_d"]
                sd_fresh, _, pin_fresh = atom_sides(a, s["z"], th, pin, pin_on, pin_d)
                sd = jnp.where(s["fresh"], sd_fresh, s["sd"])
                pin_on = jnp.where(s["fresh"], pin_fresh, pin_on)
                active = jnp.any(s["may"][:, None] & jnp.asarray(uses), axis=0)
                da = -sd  # watched direction of each comparison
            else:
                da = jnp.zeros(0)
            d_all = jnp.concatenate([d, da])  # switches, then comparisons

            def fun(t, z):
                return rhs(t, z, th, geom) + u

            def events(t, z):  # groups, switches, comparisons: the scipy backend's watch list
                v = switch_values(t, z, th) if E else jnp.zeros(0)
                sw = jnp.where(d == 0, jnp.abs(v) - TINY, v - d * TINY)
                parts = [totals(z) - thr, sw]
                if NA:
                    va = atom_values(t, z, th)
                    off = jnp.where(pin_on, pin_d, TINY)  # a held side: its release distance
                    ga = jnp.where(da == 0, jnp.abs(va) - TINY, va - da * off)
                    parts.append(jnp.where(active, ga, 1.0))  # not watched: never crosses
                return jnp.concatenate(parts)

            event_dir = jnp.concatenate(
                [jnp.where(armed, -1.0, 1.0), jnp.where(d == 0, 1.0, d)]
                + ([jnp.where(active & (da != 0), da, 1.0)] if NA else [])
            )

            def jac(t, z):  # the coloured Jacobian (infusions are constant: no part of it)
                return jac_of(t, z, th)

            sens = None
            if carry:
                theta_dot_seg = thd

                def u_along(i_rise_dot):
                    return jnp.zeros(n_all).at[i_index].add(jnp.where(on, i_rise_dot, 0.0))

                u_dot = jax.vmap(u_along)(i_rise_dot) if P else u_along(i_rise_dot)

                def along(t, z, s_, theta_dot, u_dot):
                    return jax.jvp(
                        lambda z_, th_, u_: rhs(t, z_, th_, geom) + u_,
                        (z, th, u),
                        (s_, theta_dot, u_dot),
                    )[1]

                def fun_s(t, z, s_):  # the derivative of fun along (s_, the direction)
                    if not P:
                        return along(t, z, s_, theta_dot_seg, u_dot)
                    S_ = s_.reshape(P, n_all)
                    return jax.vmap(along, in_axes=(None, None, 0, 0, 0))(
                        t, z, S_, theta_dot_seg, u_dot
                    ).reshape(-1)

                sens = (fun_s, s["zs"].reshape(-1))

            r = bdf(
                fun,
                jac,
                a,
                b,
                s["z"],
                t_out,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
                max_steps=max_steps,
                ys=s["ys"],
                i_out=s["i_out"],
                out_before=b,
                out_at_end=before,
                events=events if (E or G or NA) else None,
                event_dir=event_dir if (E or G or NA) else None,
                record=s["steps"] if record else None,
                rec_base=s["n_steps"],
                skip=~seg_cond(s),
                out_step=s["out_step"] if record else None,
                sens=sens,
                sens_out=bool(P),
                linear=linear,
            )
            ok, at_event = r.status == OK, r.status == EVENT
            rec = s["rec"]
            # a boundary reached: its doses, then groups that reach their threshold are armed
            z_ok = apply_doses(r.y, b)
            armed_ok = armed | (totals(z_ok) >= thr)
            # an event: the group that crossed dies (armed) or is armed; every other group is
            # settled at the same instant (several can cross together); then every switch is
            # watched from where it now stands, the one that switched for the way back
            k = jnp.maximum(r.event, 0)
            z_ev, armed_ev = r.y, armed
            zm = jnp.zeros(G, dtype=bool)
            is_group = at_event & (r.event < G)
            for i in range(G):
                hit = is_group & (k == i)
                z_ev, armed_ev, rec, zm = extinct(i, r.t, z_ev, armed_ev, rec, hit & armed[i], zm)
                armed_ev = jnp.where(hit & ~armed[i], armed_ev.at[i].set(True), armed_ev)
            tot = totals(z_ev)
            for j in range(G):
                other = at_event & ~(is_group & (k == j))
                z_ev, armed_ev, rec, zm = extinct(
                    j, r.t, z_ev, armed_ev, rec, other & armed_ev[j] & (tot[j] <= thr[j]), zm
                )
                armed_ev = jnp.where(
                    other & ~armed_ev[j] & (tot[j] >= thr[j]), armed_ev.at[j].set(True), armed_ev
                )
            if E:
                ks = jnp.maximum(r.event - G, 0)
                d_ev = aim(r.t, z_ev, with_floors(th_base, armed_ev, died | zm))
                flip = at_event & (r.event >= G) & (r.event < G + E) & (d[ks] != 0)
                d_ev = d_ev.at[ks].set(jnp.where(flip, -d[ks], d_ev[ks]))
                d = jnp.where(at_event, d_ev, d)
            # an event exactly at the boundary (its root is the segment's end): the boundary's
            # doses too, which the next segment (starting there) would not see
            dosed = at_event & (r.t >= b)
            z_ev = jnp.where(dosed, apply_doses(z_ev, b), z_ev)
            armed_ev = armed_ev | (dosed & (totals(z_ev) >= thr))
            ev_next = {}
            th_next = th_run
            if NE:  # events at this instant: a boundary reached (after its doses) or an event
                inst = ok | at_event
                t_i = jnp.where(ok, b, r.t)
                k_atom = r.event - G - E
                at_atom = at_event & (k_atom >= 0)
                ka = jnp.maximum(k_atom, 0)
                v_at = atom_values(r.t, z_ev, th)[ka]
                side_new = jnp.where(sd[ka] != 0, -sd[ka], jnp.sign(v_at))
                pin_i = jnp.where(at_atom, pin.at[ka].set(side_new), pin)
                pin_on_i = jnp.where(at_atom, pin_on.at[ka].set(True), pin_on)
                # how far back past 0 releases it: round-off of the comparison's two sides, or
                # what it moves over 64 units of round-off of the time, if more
                scale = cm._event_scales_impl(r.t, z_ev[:n], th, geom)[ka]
                _, rate = jax.jvp(
                    lambda t_, z_: atom_values(t_, z_, th)[ka], (r.t, z_ev), (1.0, fun(r.t, z_ev))
                )
                t_size = jnp.maximum(1.0, jnp.abs(r.t))
                release_at = jnp.maximum(
                    jnp.maximum(RELEASE * scale, RELEASE * t_size * jnp.abs(rate)), TINY
                )
                pin_d_i = jnp.where(at_atom, pin_d.at[ka].set(release_at), pin_d)
                z_pre = jnp.where(ok, z_ok, z_ev)
                armed_pre = jnp.where(ok, armed_ok, armed_ev)
                z_c, th_c, was_c, may_c, pin_on_c, erec_c, fires, rounds, fired, endless = cascade(
                    t_i, z_pre, th, s["was"], s["may"], pin_i, pin_on_i, pin_d_i, s["erec"]
                )
                fired = fired & inst
                # groups again: an event may have moved one across its threshold
                zm2 = jnp.zeros(G, dtype=bool)
                rec_c, armed_c = rec, armed_pre
                tot_c = totals(z_c)
                for j in range(G):
                    z_c, armed_c, rec_c, zm2 = extinct(
                        j, t_i, z_c, armed_c, rec_c, fired & armed_c[j] & (tot_c[j] <= thr[j]), zm2
                    )
                    armed_c = jnp.where(
                        fired & ~armed_c[j] & (tot_c[j] >= thr[j]), armed_c.at[j].set(True), armed_c
                    )
                rec = jax.tree_util.tree_map(lambda x, y: jnp.where(inst, x, y), rec_c, rec)
                z_ok = jnp.where(ok, z_c, z_ok)
                z_ev = jnp.where(at_event, z_c, z_ev)
                armed_ok = jnp.where(ok, armed_c, armed_ok)
                armed_ev = jnp.where(at_event, armed_c, armed_ev)
                th_next = jnp.where(inst, th_c, th_run)
                if E:  # events may have moved the switches: aim again (the one that switched
                    # watches for the way back)
                    d_re = aim(r.t, z_ev, with_floors(th_next, armed_ev, died | zm | zm2))
                    flip = at_event & (r.event >= G) & (r.event < G + E) & (d_watch[ks] != 0)
                    d_re = d_re.at[ks].set(jnp.where(flip, -d_watch[ks], d_re[ks]))
                    d = jnp.where(at_event & fired, d_re, d)
                sd_c, _, pin_on_c = atom_sides(t_i, z_c, th_next, pin_i, pin_on_c, pin_d_i)
                ev_next = {
                    "was": jnp.where(inst, was_c, s["was"]),
                    "may": jnp.where(inst, may_c, s["may"]),
                    "pin": jnp.where(inst, pin_i, pin),
                    "pin_on": jnp.where(inst, pin_on_c, pin_on),
                    "pin_d": jnp.where(inst, pin_d_i, pin_d),
                    "sd": jnp.where(inst, sd_c, sd),
                    "erec": jax.tree_util.tree_map(
                        lambda x, y: jnp.where(inst, x, y), erec_c, s["erec"]
                    ),
                    "theta": th_next,
                }
                zm_all = zm | jnp.where(inst, zm2, False)
            else:
                zm_all = zm
            z_end = jnp.where(ok, z_ok, jnp.where(at_event, z_ev, r.y))
            if carry:
                r_s = r.s.reshape(P, n_all) if P else r.s
                sw_d = sw_dot if P else jnp.zeros_like(sw_times)
                lead = (P,) if P else ()
                cands_dot = jnp.concatenate(  # series times are fixed: they do not move
                    [b_time_dot, i_start_dot, i_stop_dot, sw_d,
                     jnp.zeros(lead + (ser_t_flat.shape[0] + 1,))],
                    axis=-1,
                )  # fmt: skip
                b_dot = jnp.where(b < t1, cands_dot[..., b_which], 0.0)
                if NE:
                    died_n = jnp.where(ok, died, died | zm_all)
                    zs_ok, thd_ok = across_events(
                        b, b_dot, r.y, z_ok, r_s, thd, fun(b, r.y), th, armed_ok, died, th_next,
                        fires, rounds, zm2,
                    )  # fmt: skip
                    zs_ev, thd_ev = event_jump_events(
                        r, k, th, u, r_s, thd, z_ev, armed_ev, died_n, th_next, zm, dosed, b,
                        d_all, fires, rounds, zm2,
                    )  # fmt: skip
                    ev_next["thd"] = jnp.where(ok, thd_ok, jnp.where(at_event, thd_ev, thd))
                else:
                    zs_ok = across(b, b_dot, r.y, z_ok, r_s, fun(b, r.y), armed_ok, died)
                    if P and (G or E):
                        zs_ev = event_jump(
                            r, k, th, u, r_s, z_ev, zm, armed_ev, died | zm, dosed, b, d_watch
                        )
                    else:
                        zs_ev = jnp.where(z_ev == r.y, r_s, 0.0)  # zeroed there: no derivative
                zs_end = jnp.where(ok, zs_ok, jnp.where(at_event, zs_ev, r_s))
            armed = jnp.where(ok, armed_ok, jnp.where(at_event, armed_ev, armed))
            died = jnp.where(at_event, died | zm_all, jnp.where(ok, died | (zm_all & ~zm), died))
            switched = at_event & (r.event >= G) & (r.event < G + E)
            extra = {}
            if record:  # this segment, for the replay
                j = jnp.minimum(s["segments"], record)  # past the end: dropped
                put = lambda name, v: s["segs"][name].at[j].set(v, mode="drop")  # noqa: E731
                extra = {
                    "steps": r.record,
                    "out_step": r.out_step,
                    "segs": {
                        "a": put("a", a),
                        "mid": put("mid", mid),
                        "armed": put("armed", s["armed"]),
                        "floored": put("floored", floored(s["armed"], s["died"])),
                        "h0": put("h0", r.h0),
                        "first": put("first", s["n_steps"]),
                        "nsteps": put("nsteps", r.n_steps),
                        "event": put("event", at_event),
                        "t_end": put("t_end", jnp.where(ok, b, r.t)),
                        "zero": put("zero", zm & at_event),
                        "which": put("which", b_which),
                        "ev": put("ev", r.event),
                        "dosed": put("dosed", dosed),
                        **(
                            {
                                "fires": put("fires", (fires & inst)[:REPLAY_ROUNDS]),
                                "rounds": put("rounds", jnp.where(inst, rounds, 0)),
                                "zero2": put("zero2", zm2 & inst),
                                "theta": put("theta", th_run),
                            }
                            if NE
                            else {}
                        ),
                    },
                }
            n_events = s["n_events"] + jnp.where(at_event, 1, 0)
            rows = jnp.arange(t_out.shape[0])
            written = (rows >= s["i_out"]) & (rows < r.i_out)  # this segment's outputs
            status = jnp.where(at_event, OK, r.status)
            status = jnp.where(n_events > MAX_EVENTS, TOO_MANY_EVENTS, status)
            status = jnp.where(rec["n"] > EXTINCTION_RECORDS, TOO_MANY_EXTINCTIONS, status)
            if NE:
                status = jnp.where(endless & inst, ENDLESS_EVENTS, status)
                status = jnp.where(ev_next["erec"]["n"] > EVENT_RECORDS, TOO_MANY_FIRINGS, status)
            return {
                "a": jnp.where(ok, b, r.t),
                "z": z_end,
                "d": d,
                "armed": armed,
                "died": died,
                "rec": rec,
                "fresh": ok,  # a new boundary segment starts: aim again there
                "ys": r.ys,
                "i_out": r.i_out,
                **(
                    {"ths": jnp.where(written[:, None], th_run, s["ths"])}
                    if NE and cm.assigned_params
                    else {}
                ),
                **(
                    {"thds": jnp.where(written[:, None, None], thd, s["thds"])}
                    if NE and cm.assigned_params and P
                    else {}
                ),
                "status": status,
                "a_fail": jnp.where(ok | at_event, s["a_fail"], a),
                "t_switch": jnp.where(switched, r.t, s["t_switch"]),
                "k_switch": jnp.where(switched, r.event - G, s["k_switch"]),
                "n_events": n_events,
                "n_steps": s["n_steps"] + r.n_steps,
                "n_rejected": s["n_rejected"] + r.n_rejected,
                "nfev": s["nfev"] + r.nfev,
                "njev": s["njev"] + r.njev,
                "nlu": s["nlu"] + r.nlu,
                "segments": s["segments"] + 1,
                "most_steps": jnp.maximum(s["most_steps"], r.n_steps),
                **extra,
                **({"zs": zs_end} if carry else {}),
                **ev_next,
            }

        zero = jnp.int64(0)
        z_start = apply_doses(z, t0)
        state = {
            "a": jnp.asarray(t0, dtype=jnp.float64),
            "z": z_start,
            "d": jnp.zeros(E),
            "armed": totals(z_start) >= thr,  # a group at its threshold at the start is armed
            "died": jnp.zeros(G, dtype=bool),  # gone extinct in this run (ADR 0005)
            "rec": {
                "t": jnp.full(EXTINCTION_RECORDS, jnp.nan),
                "g": jnp.full(EXTINCTION_RECORDS, -1, dtype=jnp.int64),
                "amount": jnp.zeros((EXTINCTION_RECORDS, len(names))),
                "n": zero,
            },
            "fresh": jnp.bool_(True),
            "ys": jnp.full((t_out.shape[0], n_all * (1 + P)), jnp.nan),
            "i_out": zero,
            **(
                {"ths": jnp.zeros((t_out.shape[0], theta.shape[0]))}
                if NE and cm.assigned_params
                else {}
            ),
            **(
                {"thds": jnp.zeros((t_out.shape[0], P, theta.shape[0]))}
                if NE and cm.assigned_params and P
                else {}
            ),
            "status": jnp.select(
                [bad_arrival, bad_regimen, sw_over], [BAD_ARRIVAL, BAD_REGIMEN, SWITCH_CAPACITY], OK
            ).astype(jnp.int64),
            "a_fail": jnp.asarray(jnp.nan),
            "t_switch": jnp.asarray(jnp.nan),
            "k_switch": jnp.int64(-1),
            "n_events": zero,
            "n_steps": zero,
            "n_rejected": zero,
            "nfev": zero,
            "njev": zero,
            "nlu": zero,
            "segments": zero,
            "most_steps": zero,  # the most steps in one segment (max_steps is per segment)
        }
        if NE:  # events: never at the start (their conditions after the doses at t0)
            pin0 = jnp.zeros(NA)
            sd0, _, _ = atom_sides(t0, z_start, theta, pin0, jnp.zeros(NA, dtype=bool), pin0)
            state.update(
                theta=theta,
                was=cm.event_truth_jax(sd0),
                may=jnp.ones(NE, dtype=bool),
                pin=pin0,
                pin_on=jnp.zeros(NA, dtype=bool),
                pin_d=jnp.zeros(NA),
                sd=sd0,
                erec={
                    "t": jnp.full(EVENT_RECORDS, jnp.nan),
                    "e": jnp.full(EVENT_RECORDS, -1, dtype=jnp.int64),
                    "amount": jnp.zeros((EVENT_RECORDS, len(names))),
                    "theta": jnp.zeros((EVENT_RECORDS, theta.shape[0])),
                    "n": zero,
                },
            )
        if NE and carry:
            state["thd"] = theta_dot
        if carry:  # the start: the initial values, then any doses at t0
            th_0, u_0, _ = segment_inputs(t0, state["armed"], state["died"])
            f_0 = rhs(t0, z, th_0, geom) + u_0
            # a dose at t0 that moves: the start runs undosed until it (f before)
            at_t0 = b_time == t0
            state["zs"] = across(
                t0,
                jnp.where(jnp.any(at_t0), b_time_dot[..., jnp.argmax(at_t0)], 0.0),
                z,
                z_start,
                jnp.concatenate([y0_dot, jnp.zeros(y0_dot.shape[:-1] + (n_all - n,))], axis=-1),
                f_0,
                state["armed"],
                state["died"],
            )
        if record:
            state["steps"] = empty_record(record, n_all)
            state["out_step"] = jnp.full(t_out.shape[0], -1, dtype=jnp.int64)
            state["segs"] = {
                "a": jnp.full(record, jnp.nan),
                "mid": jnp.full(record, jnp.nan),
                "armed": jnp.zeros((record, G), dtype=bool),
                "floored": jnp.zeros((record, floor_group.size), dtype=bool),
                "h0": jnp.ones(record),
                "first": jnp.full(record, NO_STEP, dtype=jnp.int64),
                "nsteps": jnp.zeros(record, dtype=jnp.int64),
                "event": jnp.zeros(record, dtype=bool),
                "t_end": jnp.full(record, jnp.nan),
                "zero": jnp.zeros((record, G), dtype=bool),
                "which": jnp.zeros(record, dtype=jnp.int64),
                "ev": jnp.full(record, -1, dtype=jnp.int64),
                "dosed": jnp.zeros(record, dtype=bool),
            }
            if NE:  # the events that fired at the segment's end, round by round
                state["segs"].update(
                    fires=jnp.zeros((record, REPLAY_ROUNDS, NE), dtype=bool),
                    rounds=jnp.zeros(record, dtype=jnp.int64),
                    zero2=jnp.zeros((record, G), dtype=bool),
                    theta=jnp.zeros((record, theta.shape[0])),
                )
        s = (
            while_running(seg_cond, seg_body, state, unkept="steps")
            if record
            else (jax.lax.while_loop(seg_cond, seg_body, state))
        )
        # output times at the end: after the doses there (scipy backend: the same)
        last = (t_out == t1)[:, None] & (jnp.arange(t_out.shape[0]) >= s["i_out"])[:, None]
        z_last = jnp.concatenate([s["z"], s["zs"].reshape(-1)]) if P else s["z"]
        ys = jnp.where(last, z_last, s["ys"])
        if before is not None:  # rows at the start read before its doses: the initial values
            first = (before & (t_out == t0))[:, None]
            z_first = z
            if P:
                y0s = jnp.concatenate([y0_dot, jnp.zeros(y0_dot.shape[:-1] + (n_all - n,))], -1)
                z_first = jnp.concatenate([z, y0s.reshape(-1)])
            ys = jnp.where(first, z_first, ys)
        if NE and cm.assigned_params:  # theta in force at each output (parameters events set)
            s["ths"] = jnp.where(last, s["theta"], s["ths"])
            if P:
                s["thds"] = jnp.where(last[:, :, None], s["thd"], s["thds"])
        return {**s, "ys": ys, "t": s["a"], "b_amount": b_amount}

    jitted = jax.jit(program)
    cm._lazy[key] = jitted
    return jitted


# ----------------------------------------------------------------------------- stacked batches
# Stacked batches (ADR 0010): the scenarios of one build as one system, with one step-size
# sequence, the error norm of the least easy unit, and the iteration matrix as blocks, one per
# unit (dense: an explicit inverse up to INVERSE_UP_TO states, an LU per block above).
INVERSE_UP_TO = 16


def stacked_linear(units: int, n: int):
    """The ``LinearSolver`` of a stacked batch of ``units`` dense blocks of ``n`` states: the
    Jacobian is ``(units, n, n)`` and is never assembled into one matrix."""
    from tenqsp.backends import jax_bdf

    eye = jnp.eye(n)
    if n <= INVERSE_UP_TO:

        def factor(J, c):
            return jnp.linalg.inv(eye[None] - c * J)

        def solve(F, b):
            return jnp.sum(F * b.reshape(units, 1, n), axis=2).reshape(-1)

        return jax_bdf.LinearSolver(
            factor=factor, solve=solve, empty=lambda J: jnp.broadcast_to(eye, J.shape)
        )

    def factor_lu(J, c):
        return jax.vmap(jsl.lu_factor)(eye[None] - c * J)

    def solve_lu(F, b):
        return jax.vmap(jsl.lu_solve)(F, b.reshape(units, n)).reshape(-1)

    return jax_bdf.LinearSolver(
        factor=factor_lu,
        solve=solve_lu,
        empty=lambda J: jax.vmap(jsl.lu_factor)(jnp.broadcast_to(eye, J.shape)),
    )


def stacked_unsupported(cm: CompiledModel) -> str | None:
    """Why this model's batches cannot be stacked (None: they can)."""
    if cm.events:
        return "the model has events (when …: blocks)"
    if cm.extinction_groups or cm.switch_events:
        return "the model has events (an extinction threshold or a condition on its state)"
    if cm.plan.switch_slot is not None:
        return "the model has conditions on time (the stacked run has no switch times yet)"
    if cm.floor_slots:
        return "the model has noise floors"
    if tier(cm) == "sparse":
        return (
            f"the model has {cm.n_states} states (stacked batches use dense blocks, up to "
            f"{SPARSE_FROM_STATES})"
        )
    if cm.n_states == 0:
        return "the model has no states"
    return None


def _stacked_program(cm: CompiledModel, *, model_doses: bool, forward: int = 0, units: int):
    """The jitted solve of ``units`` scenarios as one stacked system (ADR 0010), for a model
    ``stacked_unsupported`` allows. The inputs are those of ``_program`` with a leading axis
    of units (``theta (U, ...)``, ``t1 (U,)``, ``b_time (U, k)``, ..., ``atol (U, n)``,
    ``y_start (U, n)``; ``dot`` entries ``(U, p, ...)``), except ``t0``, ``rtol``,
    ``max_step`` and ``max_steps`` (one for all) and ``t_out`` (the sorted union of the units'
    output times, written for all). Returns ``ys (T, U * n * (1 + p))`` (the state of every
    unit, then the derivatives direction by direction, each with every unit), the status and
    the most steps in one segment (one for all) and the counts."""
    P = forward
    key = ("jax_stacked", model_doses, ("forward", P), units)
    if key in cm._lazy:
        return cm._lazy[key]
    from tenqsp.backends.jax_bdf import bdf

    U, n = units, cm.n_states
    geom = cm.geom
    rhs = cm._rhs_impl
    linear = stacked_linear(U, n)

    def jac_one(t, z, th):
        return cm.jacobian_jax(t, z, th, ledger=False)

    def program(theta, t0, t1, t_out, b_time, b_index, b_amount, i_start, i_stop, i_index,
                i_rate, rtol, atol, max_step, max_steps, y_start=None, dot=None):  # fmt: skip
        def inputs(theta, b_time, b_amount, i_start, i_stop, i_rate, b_index, i_index, y_st):
            measure = cm._measure_impl(theta, geom)
            if model_doses:
                k = b_time.shape[0]
                amounts = cm._dose_impl(theta, geom)
                b_amount = jnp.zeros(k).at[: amounts.shape[0]].set(amounts)
            b_time, i_start, i_stop, rise, i_rise, bad = arrive(
                cm, theta, geom, measure, b_time, b_index, b_amount, i_start, i_stop, i_index,
                i_rate,
            )  # fmt: skip
            y0 = cm._y0_impl(theta, geom)
            if y_st is not None:
                y0 = jnp.where(jnp.isnan(y_st), y0, y_st)
            return (b_amount, b_time, i_start, i_stop, rise, i_rise, y0), bad

        if model_doses:
            b_amount = jnp.zeros_like(b_time)
        primals = (theta, b_time, b_amount, i_start, i_stop, i_rate)
        names_in = ("theta", "b_time", "b_amount", "i_start", "i_stop", "i_rate")

        def unit_inputs(prim, b_idx, i_idx, y_st, tang):
            f = lambda *pr: inputs(*pr, b_idx, i_idx, y_st)  # noqa: E731
            if not P:
                return f(*prim), None
            got, dgot, bad = jax.vmap(
                lambda tg: jax.jvp(f, prim, tg, has_aux=True), out_axes=(None, 0, None)
            )(tang)
            return (got, bad), dgot

        if P:
            tangents = tuple(
                jnp.zeros((U, P) + p.shape[1:]) if dot.get(k) is None else dot[k]
                for k, p in zip(names_in, primals, strict=True)
            )
        else:
            tangents = tuple(jnp.zeros((U, 0)) for _ in primals)
        y_st = y_start if y_start is not None else jnp.full((U, n), jnp.nan)
        (got, bad_arrival), dgot = jax.vmap(unit_inputs)(primals, b_index, i_index, y_st, tangents)
        b_amount, b_time, i_start, i_stop, rise, i_rise, y0 = got  # each (U, ...)
        if P:
            theta_dot = tangents[0]  # (U, P, n_theta)
            _, b_time_dot, i_start_dot, i_stop_dot, rise_dot, i_rise_dot, y0_dot = dgot
        bad_regimen = (
            jnp.any(b_time < t0) | jnp.any(i_start < t0) | jnp.any(i_stop < i_start)
            | jnp.any(b_amount < 0) | jnp.any(i_rate < 0)
        )  # fmt: skip
        T1 = jnp.max(t1)

        def apply_doses(Z, at):
            hit = b_time == at  # (U, k)
            return jax.vmap(lambda z, bi, h, r: z.at[bi].add(jnp.where(h, r, 0.0)))(
                Z, b_index, hit, rise
            )

        def infusion_input(mid):
            on = (i_start <= mid) & (mid < i_stop)  # (U, M)
            u = jax.vmap(lambda ii, o, r: jnp.zeros(n).at[ii].add(jnp.where(o, r, 0.0)))(
                i_index, on, i_rise
            )
            return u, on

        def rates(t, Z, u):
            return jax.vmap(lambda z, th, uu: rhs(t, z, th, geom) + uu)(Z, theta, u)

        def next_boundary(a):
            cands = jnp.concatenate([b_time.reshape(-1), i_start.reshape(-1),
                                     i_stop.reshape(-1), jnp.array([T1])])  # fmt: skip
            later = jnp.where(cands > a, cands, jnp.inf)
            return jnp.min(later)

        def jumps(at, Z_before, Z_after, S_before, u_before, u_after):
            """The derivatives just after the boundary at ``at``: each unit's doses there
            (their amounts' derivatives), and the jump of its right-hand side (before minus
            after) times how fast the boundary moves for it (the derivative of the first of
            its own dose or infusion times at ``at``; 0 for a unit with none there)."""
            hit = b_time == at  # (U, k)
            cands = jnp.concatenate([b_time, i_start, i_stop], axis=1)  # (U, C)
            cdot = jnp.concatenate([b_time_dot, i_start_dot, i_stop_dot], axis=2)  # (U, P, C)
            is_at = cands == at
            first = jnp.argmax(is_at, axis=1)
            at_dot = jnp.take_along_axis(cdot, first[:, None, None], axis=2)[..., 0]
            at_dot = jnp.where(jnp.any(is_at, axis=1)[:, None], at_dot, 0.0)  # (U, P)
            f_before = rates(at, Z_before, u_before)
            f_after = rates(at, Z_after, u_after)

            def one(s_u, at_d, h, r_d, bi, fb, fa):  # one unit: s_u (P, n)
                s_u = jax.vmap(lambda s_, rd: s_.at[bi].add(jnp.where(h, rd, 0.0)))(s_u, r_d)
                return s_u + (fb - fa)[None, :] * at_d[:, None]

            S = jnp.swapaxes(S_before, 0, 1)  # (U, P, n)
            S = jax.vmap(one)(S, at_dot, hit, rise_dot, b_index, f_before, f_after)
            return jnp.swapaxes(S, 0, 1)  # (P, U, n)

        def seg_cond(s):
            return (s["a"] < T1) & (s["status"] == OK)

        def seg_body(s):
            a = s["a"]
            b = jnp.minimum(next_boundary(a), T1)
            mid = 0.5 * (a + b)
            u, on = infusion_input(mid)

            def fun(t, zf):
                return rates(t, zf.reshape(U, n), u).reshape(-1)

            def jac(t, zf):
                return jax.vmap(lambda z, th: jac_one(t, z, th))(zf.reshape(U, n), theta)

            sens = None
            if P:
                u_dot = jax.vmap(  # (U, P, n)
                    lambda ii, o, rd: jax.vmap(
                        lambda r: jnp.zeros(n).at[ii].add(jnp.where(o, r, 0.0))
                    )(rd)
                )(i_index, on, i_rise_dot)

                def fun_s(t, zf, sf):
                    Z = zf.reshape(U, n)
                    S = sf.reshape(P, U, n)

                    def unit(z, th, uu, s_u, thd, ud):  # s_u (P, n)
                        return jax.vmap(
                            lambda s_, td, du: jax.jvp(
                                lambda z_, th_, u_: rhs(t, z_, th_, geom) + u_,
                                (z, th, uu), (s_, td, du),
                            )[1]
                        )(s_u, thd, ud)  # fmt: skip

                    out = jax.vmap(unit)(Z, theta, u, jnp.swapaxes(S, 0, 1), theta_dot, u_dot)
                    return jnp.swapaxes(out, 0, 1).reshape(-1)

                sens = (fun_s, s["zs"].reshape(-1))

            r = bdf(
                fun, jac, a, b, s["z"].reshape(-1), t_out,
                rtol=rtol, atol=atol.reshape(-1), max_step=max_step, max_steps=max_steps,
                ys=s["ys"], i_out=s["i_out"], out_before=b,
                sens=sens, sens_out=bool(P), linear=linear, units=U,
            )  # fmt: skip
            ok = r.status == OK
            Z_end = r.y.reshape(U, n)
            Z_ok = apply_doses(Z_end, b)
            out = {
                "a": jnp.where(ok, b, r.t),
                "z": jnp.where(ok, Z_ok, Z_end),
                "ys": r.ys,
                "i_out": r.i_out,
                "status": r.status,
                "n_steps": s["n_steps"] + r.n_steps,
                "n_rejected": s["n_rejected"] + r.n_rejected,
                "nfev": s["nfev"] + r.nfev,
                "njev": s["njev"] + r.njev,
                "nlu": s["nlu"] + r.nlu,
                "segments": s["segments"] + 1,
                "most_steps": jnp.maximum(s["most_steps"], r.n_steps),
            }
            if P:
                S_end = r.s.reshape(P, U, n)
                u_next, _ = infusion_input(0.5 * (b + jnp.minimum(next_boundary(b), T1)))
                out["zs"] = jnp.where(ok, jumps(b, Z_end, Z_ok, S_end, u, u_next), S_end)
            return out

        zero = jnp.int64(0)
        Z_start = apply_doses(y0, t0)
        state = {
            "a": jnp.asarray(t0, dtype=jnp.float64),
            "z": Z_start,
            "ys": jnp.full((t_out.shape[0], U * n * (1 + P)), jnp.nan),
            "i_out": zero,
            "status": jnp.select(
                [jnp.any(bad_arrival), bad_regimen], [BAD_ARRIVAL, BAD_REGIMEN], OK
            ).astype(jnp.int64),
            "n_steps": zero,
            "n_rejected": zero,
            "nfev": zero,
            "njev": zero,
            "nlu": zero,
            "segments": zero,
            "most_steps": zero,
        }
        if P:  # the start: the initial values' derivatives, then any doses at t0
            S0 = jnp.swapaxes(y0_dot, 0, 1)  # (P, U, n)
            u0, _ = infusion_input(0.5 * (t0 + jnp.minimum(next_boundary(t0), T1)))
            state["zs"] = jumps(t0, y0, Z_start, S0, u0, u0)
        s = jax.lax.while_loop(seg_cond, seg_body, state)
        last = (t_out == T1)[:, None] & (jnp.arange(t_out.shape[0]) >= s["i_out"])[:, None]
        z_last = s["z"].reshape(-1)
        if P:
            z_last = jnp.concatenate([z_last, s["zs"].reshape(-1)])
        ys = jnp.where(last, z_last, s["ys"])
        return {**s, "ys": ys, "t": s["a"]}

    jitted = jax.jit(program)
    cm._lazy[key] = jitted
    return jitted
