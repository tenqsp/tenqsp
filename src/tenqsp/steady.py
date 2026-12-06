# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Steady-state doses and resets: a run cut into pieces.

A reset (``tq.reset(at=t)``, NONMEM's EVID 3) or a dose given at steady state with the state
replaced (``steady=True``, SS=1) at ``t`` makes the run after ``t`` independent of the state
before it. The run is cut there into consecutive **pieces**, each an ordinary run from a
starting state, and their outputs, ledgers and event lists are joined. At one time the order
is: the reset, then the steady state replacing the state, then a steady state added
(``steady="add"``, SS=2: the next piece starts from the end of the one before plus the steady
state minus the run's starting values), then the doses there (the steady dose among them).

**The steady state** ``y*`` is the fixed point of ``Phi``: the state one interval after
starting from ``y`` just before the steady dose(s), giving them, with the parameters as at
``t``. It is found by repeating cycles until two in a row end in the same state within the
tolerances, allowing for how slowly they converge (and jumping ahead along a steady rate of
convergence); after ``MAX_CYCLES`` cycles it is an error.

Output rows exactly at a cut time read the state after the cut and the doses there (as after
a dose). Rows read before the doses there (``at_dose="before"``, ``tq.before``) read, at a
steady state, the steady state itself (it stands for the dosing history: the trough before
the steady dose is the steady trough), with an added one on top of the state there; at a
reset alone, the state before the reset (the end of the piece before; at the start of the
run, its starting values). Doses given before a reset or a replacing
steady state are forgotten, including the rest of an infusion running then and a dose whose
lag has not brought it in yet; before an added steady state such a dose is refused.

Derivatives (``sim.function``, forward): the starting state of a piece is an input of the
JAX program with a tangent; ``dy*/dtheta = (I - Phi_y)^-1 Phi_theta`` (implicit function
theorem), with ``Phi_y`` and ``Phi_theta`` from one forward-sensitivity run over an interval.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from tenqsp.regimen import Bolus, Infusion, Regimen, Reset, before, check_at_dose, output_rows

MAX_CYCLES = 1000  # dosing intervals tried before a steady state is given up
NOISE = 0.1  # a change between two cycles this far below the tolerances: converged
MAX_STATES = 500  # derivatives through a steady state solve a dense n x n system: at most
# this many states
JUMP_AHEAD = 0.01  # a rate of convergence steady within 1 % over three cycles: jump ahead


@dataclasses.dataclass
class Cut:
    """What happens at ``time`` before the doses: a reset, a steady state replacing the
    state (the doses ``replace``, every ``interval``), a steady state added (``add``)."""

    time: float
    reset: bool = False
    replace: tuple = ()
    add: tuple = ()
    interval: float | None = None

    @property
    def forgets(self) -> bool:
        """The run after the cut does not depend on the state before it."""
        return self.reset or bool(self.replace)

    def describe(self) -> str:
        parts = (["a reset"] if self.reset else []) + (
            ["a steady-state dose"] if self.replace or self.add else []
        )
        return " and ".join(parts) + f" at t = {self.time:g}"


@dataclasses.dataclass
class Piece:
    """One stretch of the run: ``[start, end]``, its doses (``regimen``, plain), the cut at
    its start (None for the first piece without one), the global output rows it gives
    (``rows``), the times to ask its solve for (``times``, tq.before marks kept), and the
    index of its end row (the state just before the next cut) in those, if it has a next."""

    start: float
    end: float
    regimen: Regimen
    cut: Cut | None
    rows: np.ndarray
    times: list
    end_row: int | None

    @property
    def span_end(self) -> float:
        """The end of its solve: a piece at the very end of the run (a cut at the last
        output time) gets a short span, read only at its start."""
        if self.end > self.start:
            return self.end
        return self.start + 1e-6 * max(1.0, abs(self.start))


@dataclasses.dataclass
class Plan:
    pieces: list[Piece]
    base_rows: np.ndarray  # rows read before a cut at the start: the starting values
    t: np.ndarray  # every output row's time
    before: np.ndarray  # and whether it is read before the doses (and cuts) there


def has_cuts(regimen) -> bool:
    return isinstance(regimen, Regimen) and regimen.cuts


def numeric_infusions(cm, regimen, th):
    """``regimen`` with each infusion whose duration or rate the model sets given as plain
    numbers at ``th`` (for what needs no derivatives: pre-runs)."""
    if not isinstance(regimen, Regimen) or not any(f.model for f in regimen.infusions):
        return regimen
    values = cm.rate_values(th)
    out = []
    for e in regimen.events:
        if isinstance(e, Infusion) and e.model is not None:
            dur, rate, _ = cm.infusion_numbers(e, values)
            e = dataclasses.replace(e, duration=dur, rate=rate, model=None, total=None,
                                    formula=None)  # fmt: skip
        out.append(e)
    return Regimen(out)


def regimen_to_run(cm, regimen, params, theta, t_span):
    """The regimen a run uses: as given, or (None) the model's own doses as a regimen when
    they include an infusion, a dose at steady state or a reset (``doses_as_regimen``),
    amounts at the parameters at the start; otherwise None (the model's doses)."""
    if regimen is not None or not getattr(cm, "doses_as_regimen", False):
        return regimen
    from tenqsp.series import split as series_split

    if params is not None and theta is not None:
        raise ValueError(
            "Give either params= (changes by name) or theta= (whole vector), not both."
        )
    plain, _ = series_split(cm, params, float(t_span[0]))
    return cm.model_regimen(cm._th(cm.theta(plain) if theta is None else theta))


def _cells(cm, e, th):
    role = "infusion" if isinstance(e, Infusion) else "dose"
    return cm.event_cells(e.target, e.where, e.shape, th, role)


def cuts_of(regimen: Regimen, t0: float, t1: float) -> list[Cut]:
    """The cuts at times in ``[t0, t1]``, in time order (later ones are past the run)."""
    by_time: dict[float, Cut] = {}
    for e in regimen.events:
        if isinstance(e, Reset):
            kind = "reset"
        elif e.steady is not None:
            kind = e.steady
        else:
            continue
        if e.time < t0:
            what = "A reset" if kind == "reset" else "A dose at steady state"
            raise ValueError(f"{what} at t = {e.time:g} is before the start t = {t0:g}.")
        if e.time > t1:
            continue
        c = by_time.setdefault(e.time, Cut(e.time))
        if kind == "reset":
            c.reset = True
            continue
        if c.interval is not None and not math.isclose(c.interval, e.interval, rel_tol=1e-12):
            raise ValueError(
                f"Two doses at steady state at t = {e.time:g} with different intervals "
                f"({c.interval:g} and {e.interval:g}): one steady state needs one interval."
            )
        c.interval = e.interval
        if kind == "replace":
            c.replace += (e,)
        else:
            c.add += (e,)
    return [by_time[t] for t in sorted(by_time)]


def make_plan(cm, regimen, t0, t1, times, at_dose, th, over_time) -> Plan:
    """Cut the run at its resets and steady-state doses (see the module docstring), check
    what cannot be done, and give each piece its output rows."""
    from tenqsp.regimen import marked_times
    from tenqsp.series import change_times

    if cm.n_states == 0:
        raise ValueError(
            f"'{cm.ir.name}' has no states (it is given by formulas of t): there is no state "
            "to reset or to bring to steady state."
        )
    check_at_dose(at_dose)
    cuts = cuts_of(regimen, t0, t1)
    lag, _ = cm.arrival(th)
    values = cm.rate_values(th) if regimen.infusions else None  # durations set by the model

    def duration(e):
        return cm.infusion_numbers(e, values)[0]

    for c in cuts:
        steady = c.replace + c.add
        if not steady:
            continue
        if cm.events:
            raise ValueError(
                f"A dose at steady state at t = {c.time:g}: the model has events (when ...: "
                "blocks), and a steady state would have to replay them every cycle. Give "
                "the doses that lead to it instead (or start from sim.pre_run(...))."
            )
        moved = change_times(over_time, c.time, c.time + c.interval) if over_time else []
        if moved:
            raise ValueError(
                f"A dose at steady state at t = {c.time:g} (every {c.interval:g}): a parameter "
                f"given over time changes at t = {moved[0]:g}, inside the cycle; the steady "
                "state needs the parameters constant over one interval."
            )
        for e in steady:
            cells, _ = _cells(cm, e, th)
            late = max((float(lag[i]) for i in cells), default=0.0)
            if isinstance(e, Bolus) and late >= c.interval:
                raise ValueError(
                    f"A dose at steady state into '{e.target}' at t = {c.time:g}: its lag "
                    f"({late:g}) is not shorter than the interval ({c.interval:g})."
                )
            if isinstance(e, Infusion) and late + duration(e) > c.interval * (1 + 1e-12):
                set_by = f" (its {e.model} set by the model)" if e.model is not None else ""
                raise ValueError(
                    f"An infusion at steady state into '{e.target}' at t = {c.time:g}: its lag "
                    f"plus duration ({late + duration(e):g}){set_by} is longer than the "
                    f"interval ({c.interval:g})."
                )

    starts = [t0] + [c.time for c in cuts if c.time > t0]
    cut_at = {c.time: c for c in cuts}
    plain = [e for e in regimen.events if not isinstance(e, Reset)]

    # an added steady state keeps the state before it: a dose still on its way is refused
    for k in range(1, len(starts)):
        c = cut_at[starts[k]]
        if c.forgets:
            continue
        for e in plain:
            if not starts[k - 1] <= e.time < starts[k]:
                continue
            cells, _ = _cells(cm, e, th)
            late = max((float(lag[i]) for i in cells), default=0.0)
            end = e.time + late if isinstance(e, Bolus) else e.time + duration(e) + late
            if end > c.time or (isinstance(e, Bolus) and end == c.time):
                raise ValueError(
                    f"A dose into '{e.target}' given at t = {e.time:g} is still arriving at "
                    f"t = {c.time:g}, where a steady state is added: give it after, or let "
                    "it end before."
                )

    # the output rows: a cut is a dose time for at_dose and tq.before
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
    arrivals = []
    for e in regimen.boluses:
        cells, _ = _cells(cm, e, th)
        arrivals += [e.time + float(lag[i]) for i in cells]
    dose_times = [x for x in arrivals if x <= t1] + [c.time for c in cuts]
    t_rows, before_rows = output_rows(t_req, before_req, at_dose, dose_times)

    # a row before the doses at a cut: at a steady state, the steady state (it stands for
    # the dosing history, so the trough before the dose is the steady trough): read at the
    # start of the cut's own piece; at a reset alone, the state before it: the end of the
    # piece before (at t0, the starting values)
    reset_only = {c.time for c in cuts if not (c.replace or c.add)}
    starts_a = np.asarray(starts)
    owner = np.searchsorted(starts_a, t_rows, side="right") - 1
    at_reset = np.array([t in reset_only for t in t_rows.tolist()], dtype=bool)
    at_start = before_rows & at_reset & (owner >= 1) & (t_rows == starts_a[np.maximum(owner, 0)])
    owner = np.where(at_start, owner - 1, owner)
    base = before_rows & at_reset & (t_rows == t0)
    pieces = []
    for k, a in enumerate(starts):
        last = k == len(starts) - 1
        b = t1 if last else starts[k + 1]
        rows = np.flatnonzero((owner == k) & ~base)
        times_k = [before(t) if bf else float(t) for t, bf in zip(t_rows[rows], before_rows[rows],
                                                                 strict=True)]  # fmt: skip
        end_row = None
        if not last:
            times_k.append(before(b))
            end_row = len(times_k) - 1
        if last and not times_k:
            continue  # a cut at the very end, read before it only
        events = Regimen(
            dataclasses.replace(e, steady=None, interval=None)
            for e in plain
            if e.time >= a and (last or e.time < b)
        )
        pieces.append(Piece(a, b, events, cut_at.get(a), rows, times_k, end_row))
    return Plan(pieces, np.flatnonzero(base), t_rows, before_rows)


# ----------------------------------------------------------------------- host solves


def _steady_rule(err, err_prev, q_prev, since):
    """One cycle's decision (shared by the host and JAX iterations, written for numpy):
    ``(converged, q, jump)`` from the change ``err`` (in units of the tolerances) and the one
    before (NaN after a start or a jump)."""
    q = err / err_prev if (np.isfinite(err_prev) and err_prev > 0) else np.nan
    known = np.isfinite(q)
    remaining_ok = (not known) or q >= 1 or err * q / (1 - q) <= 1 or err <= NOISE
    converged = err == 0 or (err <= 1 and remaining_ok)
    jump = (
        known
        and np.isfinite(q_prev)
        and since >= 3
        and 0 < q < 0.999
        and abs(q - q_prev) <= JUMP_AHEAD * q
    )
    return converged, q, jump


def _jumped(y1, d, q):
    """Ahead along a steady rate ``q``: ``y1 + d q / (1 - q)``; None if that leaves a state
    that was not negative below 0, or is not finite."""
    y = y1 + d * (q / (1 - q))
    if not np.all(np.isfinite(y)) or np.any((y1 >= 0) & (y < 0)):
        return None
    return y


def steady_state(backend_solve, cm, cut: Cut, events, y_start, params, theta, opts):
    """The steady state ``y*`` of ``events`` (given at ``cut.time``, every ``cut.interval``)
    and the number of cycles it took (host: one solve per cycle)."""
    from tenqsp.backends.scipy_backend import SolverError

    reg = Regimen(dataclasses.replace(e, steady=None, interval=None) for e in events)
    t, tau = cut.time, cut.interval
    rtol = opts.get("rtol", 1e-6)
    atol = np.asarray(opts.get("atol", 1e-6), dtype=np.float64)
    keep = {k: v for k, v in opts.items() if k not in ("at_dose", "ledger")}
    y = np.asarray(y_start, dtype=np.float64)
    err_prev, q_prev, since = np.nan, np.nan, 0
    for k in range(1, MAX_CYCLES + 1):
        sol = backend_solve(
            cm, (t, t + tau), times=[t + tau], params=params, theta=theta, regimen=reg,
            initial=y, ledger=False, **keep,
        )  # fmt: skip
        y1 = np.asarray(sol.y[-1], dtype=np.float64)
        d = y1 - y
        err = float(np.max(np.abs(d) / (atol + rtol * np.abs(y1)), initial=0.0))
        since += 1
        converged, q, jump = _steady_rule(err, err_prev, q_prev, since)
        if converged:
            return y1, k
        y_next = _jumped(y1, d, q) if jump else None
        if y_next is not None:
            y, err_prev, q_prev, since = y_next, np.nan, np.nan, 0
        else:
            y, err_prev, q_prev = y1, err, q
    raise SolverError(
        f"No steady state for the dose(s) at t = {t:g} (every {tau:g}) after {MAX_CYCLES} "
        "dosing intervals: the state still changes from one interval to the next by more "
        "than the tolerances. Check that it settles (sim.pre_run(..., until='steady') shows "
        "how), or give the doses that lead to it instead."
    )


def base_state(cm, th, initial) -> np.ndarray:
    """The run's starting values: the model's own, with ``initial`` (NaN: the model's)."""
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
    return y


def solve(backend_solve, cm, t_span, *, times=None, params=None, theta=None, regimen=None,
          initial=None, at_dose="after", ledger=True, **opts):  # fmt: skip
    """A run with resets or steady-state doses (``backend_solve``: the backend's own solve,
    given each piece as an ordinary run)."""
    from tenqsp.series import split as series_split

    t0, t1 = (float(x) for x in t_span)
    if not t1 > t0:
        raise ValueError(f"t_span must be increasing, got {tuple(t_span)}.")
    if params is not None and theta is not None:
        raise ValueError(
            "Give either params= (changes by name) or theta= (whole vector), not both."
        )
    plain_params, over_time = series_split(cm, params, t0)
    th = np.array(cm._th(cm.theta(plain_params) if theta is None else theta))
    cm.check_values(th)
    plan = make_plan(cm, regimen, t0, t1, times, at_dose, th, over_time)
    y_base = base_state(cm, th, initial)
    prev_end = y_base
    done = []  # (piece, solution, starting state, jumps [(label, before, after)])
    cycles = 0
    for piece in plan.pieces:
        y, jumps, cut = prev_end, [], piece.cut
        if cut is not None:
            if cut.reset:
                jumps.append(("reset", y, y_base))
                y = y_base
            if cut.replace:
                ys, k = steady_state(backend_solve, cm, cut, cut.replace, y_base, params, theta,
                                     opts)  # fmt: skip
                cycles += k
                jumps.append(("steady state", y, ys))
                y = ys
            if cut.add:
                ya, k = steady_state(backend_solve, cm, cut, cut.add, y_base, params, theta, opts)
                cycles += k
                y_new = y + ya - y_base
                jumps.append(("steady state", y, y_new))
                y = y_new
        sol = backend_solve(
            cm, (piece.start, piece.span_end), times=piece.times, params=params, theta=theta,
            regimen=piece.regimen, initial=y, at_dose="after", ledger=ledger, **opts,
        )  # fmt: skip
        if piece.end_row is not None:
            prev_end = np.asarray(sol.y[piece.end_row], dtype=np.float64)
        done.append((piece, sol, y, jumps))
    return _join(cm, plan, done, y_base, th, t0, ledger, cycles)


def _join(cm, plan, done, y_base, th, t0, ledger, cycles):
    """One solution from the pieces' (in row order; each piece's end row dropped)."""
    from tenqsp.backends.scipy_backend import _solution
    from tenqsp.ledger import Ledger, build_ledger

    first = done[0][1]
    parts = []  # (solution rows as arrays) per block of rows, in order
    nb = plan.base_rows.size
    base_sol = None
    if nb:  # rows before a cut at the start: the starting values
        T = np.full(nb, t0)
        Y = np.tile(y_base, (nb, 1))
        base_sol = _solution(cm, T, Y, th, first.method, {}, [])
        if ledger:
            base_sol.ledger = build_ledger(cm, T, Y, np.zeros((nb, len(cm.ledger_entries))), th,
                                           y_base, [], t0, before=np.ones(nb, bool))  # fmt: skip
        parts.append((base_sol, slice(0, nb)))
    for piece, sol, _, _ in done:
        keep = slice(0, len(piece.times) - (1 if piece.end_row is not None else 0))
        parts.append((sol, keep))

    def cat(get):
        return np.concatenate([np.asarray(get(s))[k] for s, k in parts], axis=0)

    T = cat(lambda s: s.t)
    states = {name: cat(lambda s, n=name: s.states[n]) for name in first.states}
    observables = {name: cat(lambda s, n=name: s.observables[n]) for name in first.observables}
    names = dict.fromkeys(n for s, _ in parts for n in s.parameters)
    parameters = {}
    for name in names:
        col = cm.params.index[name].start
        parameters[name] = np.concatenate([
            np.asarray(s.parameters[name])[k] if name in s.parameters
            else np.full(len(range(*k.indices(len(s.t)))), float(s.theta[col]))
            for s, k in parts
        ])  # fmt: skip
    stats: dict = {}
    for _, s, _, _ in done:
        for key, v in s.stats.items():
            stats[key] = stats.get(key, 0) + v
    stats["steady_cycles"] = cycles
    from tenqsp.results import Solution

    out = Solution(
        t=T,
        y=cat(lambda s: s.y),
        states=states,
        observables=observables,
        observable_axes=first.observable_axes,
        axes=first.axes,
        theta=first.theta,
        method=first.method,
        stats=stats,
        messages=[m for _, s, _, _ in done for m in s.messages],
        extinctions=[x for _, s, _, _ in done for x in s.extinctions],
        events=[x for _, s, _, _ in done for x in s.events],
        parameters=parameters,
        doses=[x for _, s, _, _ in done for x in s.doses],
        infusions=[x for _, s, _, _ in done for x in s.infusions],
        coords=first.coords,
        units=first.units,
        model=first.model,
        options=first.options,
    )
    if ledger:
        out.ledger = _join_ledgers(cm, parts, done, base_sol, y_base, th, t0, T)
        assert isinstance(out.ledger, Ledger)
    return out


def _join_ledgers(cm, parts, done, base_sol, y_base, th, t0, T):
    """The pieces' books as one: each piece's cumulative amounts carried on from the end of
    the one before, and what a cut changes booked at its time ("reset", "steady state")."""
    from tenqsp.ledger import Ledger

    initial = {k: float(v) for k, v in cm.amounts(y_base, th).items()}
    names = list(cm.layout.names)
    kinds: dict[str, dict[str, str]] = {n: {} for n in names}
    blocks = []  # per block of rows: (ledger, row slice, offsets {name: {label: value}})
    offset: dict[str, dict[str, float]] = {n: {} for n in names}

    def book(label, kind, before_y, after_y):
        a0, a1 = cm.amounts(before_y, th), cm.amounts(after_y, th)
        for n in names:
            offset[n][label] = offset[n].get(label, 0.0) + float(a1[n]) - float(a0[n])
            kinds[n][label] = kind

    i = 0
    if base_sol is not None:
        blocks.append((base_sol.ledger, parts[0][1], {n: dict(offset[n]) for n in names}))
        i = 1
    for piece, sol, _, jumps in done:
        for label, y_before, y_after in jumps:
            book(label, "reset" if label == "reset" else "steady state", y_before, y_after)
        L = sol.ledger
        blocks.append((L, parts[i][1], {n: dict(offset[n]) for n in names}))
        i += 1
        for n in names:
            kinds[n].update(L.kinds[n])
            if piece.end_row is not None:
                for label, v in L.moved[n].items():
                    offset[n][label] = offset[n].get(label, 0.0) + float(v[piece.end_row])
    amount = {n: np.concatenate([np.asarray(L.amount[n])[k] for L, k, _ in blocks]) for n in names}
    moved: dict[str, dict[str, np.ndarray]] = {n: {} for n in names}
    rates: dict[str, dict[str, np.ndarray]] = {n: {} for n in names}
    for n in names:
        labels = dict.fromkeys(lb for L, _, off in blocks for lb in [*L.moved[n], *off[n]])
        for lb in labels:
            moved[n][lb] = np.concatenate([
                np.asarray(L.moved[n][lb])[k] + off[n].get(lb, 0.0) if lb in L.moved[n]
                else np.full(len(range(*k.indices(len(L.t)))), off[n].get(lb, 0.0))
                for L, k, off in blocks
            ])  # fmt: skip
        for lb in dict.fromkeys(lb for L, _, _ in blocks for lb in L.rates[n]):
            rates[n][lb] = np.concatenate([
                np.asarray(L.rates[n][lb])[k] if lb in L.rates[n]
                else np.zeros(len(range(*k.indices(len(L.t)))))
                for L, k, _ in blocks
            ])  # fmt: skip
    return Ledger(t=T, initial=initial, amount=amount, moved=moved, rates=rates, kinds=kinds,
                  t0=t0)  # fmt: skip
