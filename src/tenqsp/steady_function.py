# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``sim.function`` for scenarios with resets or steady-state doses (see ``steady``).

Each scenario is laid out as pieces (``steady.make_plan``), every piece a run of the JAX
program from a starting state given as an input with a tangent (``dot["y_start"]``). The
pieces run in one ``jax.lax.scan``; what a piece starts from is data (the run's starting
values, the end of the piece before, a steady state, plus an added steady state), so
scenarios of different shapes (plain ones among them) share one build and one ``jax.vmap``
call. The steady state is a ``jax.lax.while_loop`` of cycles (the rule of ``steady``); its
derivatives come from the implicit function theorem, ``dy*/dx = (I - Phi_y)^-1 Phi_x``, with
``Phi_y`` and ``Phi_x`` from one forward-sensitivity run over an interval (``n + p``
directions); the steady state is given that derivative by one Newton step from a
first-order start (exact to second order, plain JAX), so a second derivative differentiates
the run, ``D`` included, forward. Derivatives are forward only.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from tenqsp import steady as st
from tenqsp.backends import jax_backend as jb
from tenqsp.backends import jax_order
from tenqsp.backends.jax_bdf import OK
from tenqsp.regimen import Regimen

STEADY_NOT_REACHED = 12  # status: no steady state within steady.MAX_CYCLES cycles
STEADY_TEXT = f"no steady state within {st.MAX_CYCLES} dosing intervals"
_PICKS = ("x_theta", "x_dose_amount", "x_dose_time", "x_inf_rate", "x_inf_amount",
          "x_inf_duration", "x_inf_start")  # fmt: skip
_DROP = 2**30  # a slot index past every array (int32): a padded pick sets nothing ("drop")
_NATIVE_SECOND = (
    "The native backend carries first derivatives only: second derivatives (jax.hessian, "
    "jax.jacfwd of a gradient) need backend='jax'."
)


def has_cuts(scenarios) -> bool:
    return any(st.has_cuts(sc.regimen) for sc in scenarios)


def refuse_options(derivatives, record_room, batch, backend):
    """What a function of scenarios with resets or steady-state doses cannot do (raises),
    and the derivatives it then uses."""
    why = "a regimen with steady-state doses or resets"
    if backend not in ("jax", "native"):
        raise ValueError(f"backend= is 'jax' (the default) or 'native', not {backend!r}.")
    if batch == "stacked":
        raise ValueError(f"batch='stacked' is not possible here: {why}. Use batch='vmap'.")
    if derivatives == "reverse":
        raise ValueError(
            f"derivatives='reverse' is not available for {why}: the replay of a run in "
            "pieces is not built yet. Use derivatives='forward' (the default here)."
        )
    if record_room is not None:
        raise ValueError(
            "record_room= sizes the record of reverse derivatives, which a regimen with "
            "steady-state doses or resets does not use; leave it out."
        )
    return "forward" if derivatives == "auto" else derivatives


@dataclasses.dataclass
class _Layout:
    """One scenario as pieces: every run's slots (``runs``: the pieces, then the cycle runs
    of a replacing and of an added steady state per piece), and what each piece does."""

    runs: list  # (run, where, regimen) per piece
    phi_r: list  # (run, where, regimen) per piece (a short dummy where unused)
    phi_a: list
    kind: list  # 0: from the starting values, 1: the end of the piece before, 2: steady state
    use_r: list
    use_a: list
    succ: list  # what follows the piece: 0 nothing, 1 a cut that forgets, 2 an added one
    end_row: list
    rows_p: np.ndarray
    rows_l: np.ndarray
    t_out: np.ndarray
    init: np.ndarray
    names: tuple
    x0: np.ndarray
    dummy: tuple  # a short run from the starting values (unused slots)
    n_real: int  # pieces before padding


def _translate(where, regimen: Regimen, local_b: list[int], local_i: list[int]):
    """The ``wrt`` targets of the whole regimen as targets of a piece's own doses (``local_b``,
    ``local_i``: the whole regimen's dose numbers that the piece holds, in its order)."""
    out = []
    for w in where:
        if w[0] == "dose":
            out.append(("dose", local_b.index(w[1]), w[2]) if w[1] in local_b else ("none",))
        elif w[0] == "infusion":
            out.append(("infusion", local_i.index(w[1]), w[2]) if w[1] in local_i else ("none",))
        else:
            out.append(w)
    return out


def _local(regimen: Regimen, keep) -> tuple[Regimen, list[int], list[int]]:
    """The doses of ``regimen`` for which ``keep(event)``, as plain doses, and their numbers
    in the whole regimen."""
    import dataclasses as dc

    b = [j for j, e in enumerate(regimen.boluses) if keep(e)]
    i = [j for j, e in enumerate(regimen.infusions) if keep(e)]
    events = [dc.replace(regimen.boluses[j], steady=None, interval=None) for j in b]
    events += [dc.replace(regimen.infusions[j], steady=None, interval=None) for j in i]
    return Regimen(events), b, i


def _layout(sim, cm, sc, wrt) -> _Layout:
    from tenqsp.gradients import _resolve, _x0
    from tenqsp.series import frozen
    from tenqsp.series import split as series_split
    from tenqsp.simulate import _ModelDoses

    if isinstance(sc.regimen, _ModelDoses):
        raise ValueError(
            "Some scenarios give a regimen and others use the model's own doses; give "
            "every scenario a regimen (tq.Regimen() for none)."
        )
    if sc.times is None:
        raise ValueError("Give the output times in the scenario: times=[...].")
    regimen = sc.regimen
    opts = sim.options
    rtol, atol = opts.get("rtol", 1e-6), opts.get("atol", 1e-6)
    max_step, max_steps = opts.get("max_step", np.inf), opts.get("max_steps", 100_000)
    t0 = 0.0 if sc.start is None else float(sc.start)
    t1 = float(sc.times[-1])
    params = sc.params or None
    plain, _ = series_split(cm, params, t0)
    th = np.array(cm._th(cm.theta(plain)))
    cm.check_values(th)
    plan = st.make_plan(cm, regimen, t0, t1, list(sc.times), opts.get("at_dose", "after"), th)
    names, where = _resolve(cm, wrt, regimen)
    cut_times = {p.cut.time for p in plan.pieces if p.cut is not None}
    for name, w in zip(names, where, strict=True):
        moving = (w[0] == "dose" and w[2] == "time") or (w[0] == "infusion" and w[2] == "start")
        if moving:
            e = (regimen.boluses if w[0] == "dose" else regimen.infusions)[w[1]]
            if e.time in cut_times:
                raise ValueError(
                    f"wrt: '{name}' is given at t = {e.time:g}, where a reset or a steady state "
                    "cuts the run; its time cannot move (the cut would move with it)."
                )
    n = cm.n_states
    init = sc.initial_vector(cm)
    init = np.full(n, np.nan) if init is None else init

    def prepare(a, b, times, reg, params=params):
        return jb._prepare(cm, (a, b), times, params, None, "BDF", rtol, atol, max_step, False,
                           reg, init, max_steps=max_steps, at_dose="after")  # fmt: skip

    def dummy():
        return (prepare(t0, t0 + 1.0, [t0 + 1.0], Regimen()), [("none",)] * len(where),
                Regimen())  # fmt: skip

    runs, phi_r, phi_a, kind, use_r, use_a, succ, end_row = ([] for _ in range(8))
    pieces = plan.pieces
    for k, piece in enumerate(pieces):
        last = k == len(pieces) - 1
        a, b = piece.start, piece.end
        open_end = piece.end_row is None  # (as the plan: the doses given in the piece)
        reg, lb, li = _local(regimen, lambda e, a=a, b=b, o=open_end: e.time >= a and
                             (o or e.time < b))  # fmt: skip
        runs.append((prepare(a, piece.span_end, piece.times, reg),
                     _translate(where, regimen, lb, li), reg))  # fmt: skip
        cut = piece.cut
        for events, into, use in (
            (cut.replace if cut else (), phi_r, use_r),
            (cut.add if cut else (), phi_a, use_a),
        ):
            if events:
                ids = {id(e) for e in events}
                reg_s, lb, li = _local(regimen, lambda e, ids=ids: id(e) in ids)
                # the cycles: every parameter as it is at the cut (series held there)
                into.append((prepare(cut.time, cut.time + cut.interval,
                                     [cut.time + cut.interval], reg_s,
                                     frozen(params, cut.time)),
                             _translate(where, regimen, lb, li), reg_s))  # fmt: skip
                use.append(True)
            else:
                into.append(dummy())
                use.append(False)
        if cut is None:
            kind.append(0 if k == 0 else 1)
        elif cut.replace:
            kind.append(2)
        elif cut.reset:
            kind.append(0)
        else:
            kind.append(1)  # an added steady state alone: from the end of the one before
        nxt = pieces[k + 1].cut if not last else None
        succ.append(0 if nxt is None else (1 if nxt.forgets else 2))
        end_row.append(piece.end_row if piece.end_row is not None else 0)
    K = len(pieces)
    rows_p = np.full(plan.t.size, -1, dtype=np.int64)  # -1: the starting values (base rows)
    rows_l = np.zeros(plan.t.size, dtype=np.int64)
    for k, piece in enumerate(pieces):
        rows_p[piece.rows] = k
        rows_l[piece.rows] = np.arange(piece.rows.size)
    x0 = _x0(runs[0][0], where, regimen)
    return _Layout(runs, phi_r, phi_a, kind, use_r, use_a, succ, end_row, rows_p, rows_l,
                   plan.t, init, names, x0, dummy(), K)  # fmt: skip


class PiecedFunctionBatch:
    """``sim.function([...], wrt=...)`` where some scenario has resets or steady-state
    doses: the interface of ``FunctionBatch`` (``fs(X)``, ``fs.status``, ``fs.steps``,
    ``fs.t``, ``fs.mask``, ``fs.n_times``), forward or no derivatives, ``batch="vmap"``,
    ``backend="jax"``."""

    def __init__(self, sim, scenarios, *, wrt, derivatives="auto", record_room=None,
                 batch="vmap", check=True, backend="jax", single=False):  # fmt: skip
        from tenqsp.gradients import _derivatives_option, _setup
        from tenqsp.simulate import Scenario

        derivatives = _derivatives_option(derivatives)
        derivatives = refuse_options(derivatives, record_room, batch, backend)
        scenarios = tuple(scenarios)
        if not scenarios:
            raise ValueError("Give at least one scenario.")
        for sc in scenarios:
            if not isinstance(sc, Scenario):
                raise TypeError(f"Every scenario is a tq.Scenario, not {sc!r}.")
        cm = _setup(sim, scenarios)
        self._cm, self.model, self.outputs = cm, sim.model, sim.outputs
        self.scenarios = scenarios
        self.derivatives = derivatives
        self.batch, self.backend, self.capacity, self.record_room = "vmap", backend, 0, None
        self._need = 0
        if (
            derivatives
            and cm.n_states > st.MAX_STATES
            and any(
                p.cut is not None and (p.cut.replace or p.cut.add)
                for sc in scenarios
                for p in _plan_pieces(sim, cm, sc)
            )
        ):
            raise ValueError(
                f"Derivatives through a steady state solve a dense system of the model's "
                f"{cm.n_states} states (at most {st.MAX_STATES}); use derivatives=False, or give "
                "the doses that lead to the steady state instead."
            )
        layouts = []
        for i, sc in enumerate(scenarios):
            try:
                layouts.append(_layout(sim, cm, sc, wrt))
            except ValueError as e:
                if single:
                    raise
                raise ValueError(f"scenario {i + 1} ({_label(sc)}): {e}") from None
        self.names = layouts[0].names
        self.x0 = np.stack([lay.x0 for lay in layouts])
        self._data, self._K, self._R = _stack(cm, layouts)
        self.n_times = np.array([lay.t_out.size for lay in layouts])
        T = int(self.n_times.max())
        self.mask = np.arange(T)[None, :] < self.n_times[:, None]
        self.t = np.full((len(layouts), T), np.nan)
        for i, lay in enumerate(layouts):
            self.t[i, : lay.t_out.size] = lay.t_out
        self._T, self._mask = T, jnp.asarray(self.mask)
        p = len(self.names) if derivatives else 0
        if backend == "native":
            _refuse_native(cm, derivatives, layouts)
        one = _impl_for(cm, self.outputs, p, n_states=cm.n_states, backend=backend)
        key = ("pieced batch", one)
        if key not in cm._lazy:
            cm._lazy[key] = jax.jit(jax.vmap(one))
        self._impl = cm._lazy[key]
        self._one = one
        if check:
            _, codes, _ = self._impl(jnp.asarray(self.x0), self._data)
            for i, c in enumerate(np.asarray(codes)):
                if int(c) != OK:
                    from tenqsp.backends.scipy_backend import SolverError

                    who = "The scenario" if single else (
                        f"Scenario {i + 1} ({_label(scenarios[i])})")  # fmt: skip
                    raise SolverError(f"{who} does not run at its values: {_status_text(int(c))}.")

    def __len__(self) -> int:
        return len(self.scenarios)

    def __call__(self, X, *, rtol=None, atol=None, max_steps=None, with_steps=False):
        out, _, most = self._impl(self._x(X), _tolerances(self._data, rtol, atol, max_steps))
        result = {}
        for k, v in out.items():
            v = v[:, : self._T]
            m = self._mask.reshape(self._mask.shape + (1,) * (v.ndim - 2))
            result[k] = jnp.where(m, v, jnp.nan)
        return (result, jax.lax.stop_gradient(most)) if with_steps else result

    def status(self, X, *, rtol=None, atol=None, max_steps=None) -> tuple[str, ...]:
        _, codes, _ = self._impl(self._x(X), _tolerances(self._data, rtol, atol, max_steps))
        return tuple(_status_text(int(c)) for c in np.asarray(codes))

    def steps(self, X, *, rtol=None, atol=None, max_steps=None) -> tuple[int, ...]:
        X = jax.lax.stop_gradient(self._x(X))
        _, _, most = self._impl(X, _tolerances(self._data, rtol, atol, max_steps))
        return tuple(int(m) for m in np.asarray(most))

    def _x(self, X):
        X = jnp.asarray(X, dtype=jnp.float64)
        if X.shape != self.x0.shape:
            raise ValueError(
                f"X has one row per scenario and one column per name: shape {self.x0.shape} "
                f"({len(self)} scenarios; {list(self.names)}), not {X.shape}."
            )
        return X

    def __repr__(self) -> str:
        return (
            f"<tq FunctionBatch of {list(self.names)} -> {list(self.outputs)}: "
            f"{len(self)} scenarios, up to {self._T} times, vmap, in pieces>"
        )


class PiecedFunction:
    """``sim.function(scenario, wrt=...)`` for a scenario with resets or steady-state doses:
    the interface of ``Function`` (forward or no derivatives)."""

    def __init__(self, sim, scenario=None, *, wrt, derivatives="auto", record_room=None):
        from tenqsp.simulate import Scenario

        sc = scenario if scenario is not None else Scenario()
        if not isinstance(sc, Scenario):
            raise TypeError(f"The first argument is a tq.Scenario, not {sc!r}.")
        b = PiecedFunctionBatch(sim, [sc], wrt=wrt, derivatives=derivatives,
                                record_room=record_room, check=False, single=True)  # fmt: skip
        self.scenario, self.outputs, self.model = sc, sim.outputs, sim.model
        self.names, self.derivatives = b.names, b.derivatives
        self.capacity, self.record_room, self._need = 0, None, 0
        self.x0 = b.x0[0]
        self._data = jax.tree.map(lambda a: a[0], b._data)
        self._n_t = int(b.n_times[0])
        self._t = b.t[0, : self._n_t]
        self._cm = b._cm
        key = ("pieced single", b._one)
        if key not in b._cm._lazy:
            b._cm._lazy[key] = jax.jit(b._one)
        self._impl = b._cm._lazy[key]
        code = self.status(self.x0)
        if code != "ok":
            from tenqsp.backends.scipy_backend import SolverError

            raise SolverError(f"The scenario does not run at its values: {code}.")

    def __call__(self, x, *, rtol=None, atol=None, max_steps=None, with_steps=False):
        data = _tolerances(self._data, rtol, atol, max_steps)
        out, _, most = self._impl(jnp.asarray(x, dtype=jnp.float64), data)
        out = {k: v[: self._n_t] for k, v in out.items()}
        return (out, jax.lax.stop_gradient(most)) if with_steps else out

    def status(self, x, *, rtol=None, atol=None, max_steps=None) -> str:
        data = _tolerances(self._data, rtol, atol, max_steps)
        _, code, _ = self._impl(jnp.asarray(x, dtype=jnp.float64), data)
        return _status_text(int(code))

    def steps(self, x, *, rtol=None, atol=None, max_steps=None) -> int:
        x = jax.lax.stop_gradient(jnp.asarray(x, dtype=jnp.float64))
        _, _, most = self._impl(x, _tolerances(self._data, rtol, atol, max_steps))
        return int(most)

    def unpack(self, x) -> dict[str, float]:
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (len(self.names),):
            raise ValueError(f"x has {len(self.names)} entries ({list(self.names)}).")
        return dict(zip(self.names, (float(v) for v in x), strict=True))

    @property
    def t(self) -> np.ndarray:
        return self._t

    def __repr__(self) -> str:
        return (f"<tq Function of {list(self.names)} -> {list(self.outputs)} at {self._n_t} "
                "times, in pieces>")  # fmt: skip


def _plan_pieces(sim, cm, sc):
    from tenqsp.series import split as series_split

    if not isinstance(sc.regimen, Regimen) or sc.times is None or not sc.regimen.cuts:
        return []
    t0 = 0.0 if sc.start is None else float(sc.start)
    plain, _ = series_split(cm, sc.params or None, t0)
    th = np.array(cm._th(cm.theta(plain)))
    return st.make_plan(cm, sc.regimen, t0, float(sc.times[-1]), list(sc.times),
                        sim.options.get("at_dose", "after"), th).pieces  # fmt: skip


def _label(sc) -> str:
    return f"'{sc.name}'" if sc.name else "no name"


def _status_text(code: int) -> str:
    from tenqsp.gradients import _STATUS

    if code == OK:
        return "ok"
    if code == STEADY_NOT_REACHED:
        return STEADY_TEXT
    return _STATUS.get(code, f"status {code}")


def _tolerances(data, rtol, atol, max_steps):
    from tenqsp.gradients import _tolerances as one

    if rtol is None and atol is None and max_steps is None:
        return data
    data = dict(data)
    for key in ("pieces", "phi_r", "phi_a"):
        data[key] = one(data[key], rtol, atol, max_steps)
    return data


def _refuse_native(cm, derivatives, layouts) -> None:
    """``backend='native'`` where the native solver cannot run these pieces (raises), as
    ``gradients.FunctionBatch`` refuses it for runs without cuts."""
    from tenqsp.backends.native import program as native
    from tenqsp.gradients import _model_set

    runs = [t[0] for lay in layouts for g in (lay.runs, lay.phi_r, lay.phi_a) for t in g]
    why = native.unsupported(cm, derivatives)
    if why is None and any(getattr(run, "over_time", None) for run in runs):
        why = "a parameter given over time (tq.series); use backend='jax'"
    if why is None and any(_model_set(run) for run in runs):
        why = "an infusion whose duration or rate the model sets; use backend='jax'"
    if why is not None:
        raise ValueError(f"backend='native' is not possible here: {why}.")


# ------------------------------------------------------------------------------- layout


def _stack(cm, layouts):
    """Every scenario's runs padded to one shape and stacked: ``data`` with a leading
    scenario axis (and a piece axis inside), the most pieces, the most output rows."""
    from tenqsp.gradients import _PADDED, _align_series, _data, _pad_run

    K = max(len(lay.runs) for lay in layouts)
    R = max(lay.t_out.size for lay in layouts)
    for lay in layouts:  # padding pieces: the short dummy run (never read)
        while len(lay.runs) < K:
            for g in (lay.runs, lay.phi_r, lay.phi_a):
                g.append(lay.dummy)
            lay.kind.append(0)
            lay.use_r.append(False)
            lay.use_a.append(False)
            lay.succ.append(0)
            lay.end_row.append(0)
    triples = [t for lay in layouts for g in (lay.runs, lay.phi_r, lay.phi_a) for t in g]
    unique = list({id(r): r for r, _, _ in triples}.values())
    for r in unique:
        if "before" not in r.args:
            r.args["before"] = jnp.zeros(r.args["t_out"].shape[0], dtype=bool)
    sizes = {k: max(r.args[k].shape[0] for r in unique) for k in _PADDED
             if unique[0].args.get(k) is not None}  # fmt: skip
    for r in unique:
        _pad_run(r, sizes)
    _align_series(unique, getattr(cm.plan, "series_slots", {}))
    datas = {id(t): _data(*t) for t in triples}
    longest = {k: max(d[k][0].shape[0] for d in datas.values()) for k in _PICKS}

    def padded(d):
        d = dict(d)
        for k in _PICKS:
            i, j, s = d[k]
            extra = longest[k] - i.shape[0]
            if extra:
                d[k] = (
                    jnp.concatenate([i, jnp.zeros(extra, dtype=jnp.int64)]),
                    jnp.concatenate([j, jnp.full(extra, _DROP, dtype=jnp.int64)]),
                    jnp.concatenate([s, jnp.zeros(extra, dtype=jnp.float64)]),
                )
        return d

    def group(g):
        return jax.tree.map(lambda *a: jnp.stack(a), *[padded(datas[id(t)]) for t in g])

    per = []
    for lay in layouts:
        rows_p = np.zeros(R, dtype=np.int64)
        rows_l = np.zeros(R, dtype=np.int64)
        rows_p[: lay.t_out.size] = np.where(lay.rows_p < 0, K, lay.rows_p)
        rows_l[: lay.t_out.size] = lay.rows_l
        t_out = np.full(R, np.inf)
        t_out[: lay.t_out.size] = lay.t_out
        per.append({
            "pieces": group(lay.runs),
            "phi_r": group(lay.phi_r),
            "phi_a": group(lay.phi_a),
            "kind": jnp.asarray(lay.kind, dtype=jnp.int64),
            "use_r": jnp.asarray(lay.use_r),
            "use_a": jnp.asarray(lay.use_a),
            "succ": jnp.asarray(lay.succ, dtype=jnp.int64),
            "end_row": jnp.asarray(lay.end_row, dtype=jnp.int64),
            "active": jnp.asarray(np.arange(K) < lay.n_real),
            "rows_p": jnp.asarray(rows_p),
            "rows_l": jnp.asarray(rows_l),
            "t_out": jnp.asarray(t_out),
            "init": jnp.asarray(lay.init),
        })  # fmt: skip
    return jax.tree.map(lambda *a: jnp.stack(a), *per), K, R


# ------------------------------------------------------------------------------ program


def _impl_for(cm, outputs, p: int, n_states: int, backend: str = "jax"):
    """``impl(x, data) -> ({output: (R, ...)}, status, most steps)`` for one scenario laid
    out as pieces (``_stack``, one row of it); ``p`` directions of forward derivatives (0:
    none). Built once per model structure, outputs, ``p`` and backend: ``"native"`` solves
    each run, and each steady state (its cycles and its run with directions) in one call,
    with the native solver (ADR 0011), first derivatives only."""
    from tenqsp.gradients import (
        _FORWARD_SECOND,
        _REGIMEN,
        _inputs,
        _no_derivatives,
        _outputs_of,
        _with_series,
    )

    key = ("pieced function", tuple(outputs), p, jb.tier(cm), backend)
    if key in cm._lazy:
        return cm._lazy[key]
    n = n_states
    geom = cm.geom
    native = backend == "native"
    if native:
        from tenqsp.backends.native import program as nat

        prog0 = nat.native_run(cm, 0)
        prog_p = nat.native_run(cm, p) if p else None
        prog_pn = None
        nsteady = nat.native_steady(cm, p + n if p else 0)
    else:
        prog0 = jb._program(cm, ledger=False, model_doses=False)
        prog_p = jb._program(cm, ledger=False, model_doses=False, forward=p) if p else None
        prog_pn = jb._program(cm, ledger=False, model_doses=False, forward=p + n) if p else None
    outputs_of = _outputs_of(cm, outputs)
    events = bool(cm.events and cm.assigned_params)

    def y_base_of(x, d):
        args, _ = _inputs(x, jax.tree.map(lambda a: a[0], d["pieces"]), False)
        y0 = cm._y0_impl(args["theta"], geom)
        return jnp.where(jnp.isnan(d["init"]), y0, d["init"])

    def directions(x, dk, size):
        """The p directions (each entry of x moved by its size) of a run's inputs."""

        def moved(xx):
            args, _ = _inputs(xx, dk, False)
            return {k: args[k] for k in _REGIMEN}

        dot = jax.vmap(lambda e: jax.jvp(moved, (x,), (e,))[1])(jnp.diag(size))
        return {k: jnp.where(jnp.isfinite(v), v, 0.0) for k, v in dot.items()}

    def phi(x, dk, y, size):
        """One run over an interval from ``y`` with p + n directions: the state at its end
        ``Phi(x, y)`` (n,), ``Phi_x`` (n, p, along the directions of the sizes) and
        ``Phi_y`` (n, n), and the run's status and steps."""
        args_x, _ = _inputs(x, dk, False)
        dot = directions(x, dk, size)
        dot = {k: jnp.concatenate([v, jnp.zeros((n, *v.shape[1:]))]) for k, v in dot.items()}
        dot["y_start"] = jnp.concatenate([jnp.zeros((p, n)), jnp.eye(n)])
        out = prog_pn(**{**args_x, "y_start": y}, dot=dot)
        S = out["ys"][0, n:].reshape(p + n, n)
        return out["ys"][0, :n], S[:p].T, S[p:].T, out["status"], out["most_steps"]

    def steady(x, dk, y_from, enabled, size):
        """The steady state of the run ``dk`` (one interval), from ``y_from``: (y*, its p
        directions (p, n), status, most steps)."""
        args, _ = _inputs(jax.lax.stop_gradient(x), dk, False)
        rtol, atol = args["rtol"], args["atol"][:n]
        y_from = jax.lax.stop_gradient(y_from)  # y*'s derivative comes from the Newton step
        if native:  # the cycles and the run with directions in one native call
            dot = None
            if p:
                dot = directions(x, dk, size)
                dot = {k: jnp.concatenate([v, jnp.zeros((n, *v.shape[1:]))])
                       for k, v in dot.items()}  # fmt: skip
                dot["y_start"] = jnp.concatenate([jnp.zeros((p, n)), jnp.eye(n)])
            y, y_end, S, status, most, _ = nsteady(args, dot, y_from, enabled)
            if not p:
                return y, jnp.zeros((0, n)), status, most
            A = jnp.eye(n) - S[p:].T  # I - Phi_y
            y1 = y + jnp.linalg.solve(A, y_end - y)  # the Newton step's polish, as below
            D = jnp.linalg.solve(A, S[:p].T).T
            return jnp.where(enabled, y1, y), jnp.where(enabled, D, 0.0), status, most

        def cycle(y):
            out = prog0(**{**args, "y_start": y})
            return out["ys"][0, :n], out["status"], out["most_steps"]

        def cond(c):
            return ~c["done"] & (c["k"] < st.MAX_CYCLES) & (c["status"] == OK)

        def body(c):
            y1, status, most = cycle(c["y"])
            d = y1 - c["y"]
            err = jnp.max(jnp.abs(d) / (atol + rtol * jnp.abs(y1)))
            since = c["since"] + 1
            known_prev = jnp.isfinite(c["err"]) & (c["err"] > 0)
            q = jnp.where(known_prev, err / jnp.where(known_prev, c["err"], 1.0), jnp.nan)
            known = jnp.isfinite(q)
            qs = jnp.where(known & (q < 1), q, 0.5)
            remaining_ok = ~known | (q >= 1) | (err * qs / (1 - qs) <= 1) | (err <= st.NOISE)
            converged = (err == 0) | ((err <= 1) & remaining_ok)
            jump = (
                known
                & jnp.isfinite(c["q"])
                & (since >= 3)
                & (q > 0)
                & (q < 0.999)
                & (jnp.abs(q - c["q"]) <= st.JUMP_AHEAD * q)
            )
            y_j = y1 + d * (qs / (1 - qs))
            jump = jump & jnp.all(jnp.isfinite(y_j)) & ~jnp.any((y1 >= 0) & (y_j < 0))
            y_next = jnp.where(converged, y1, jnp.where(jump, y_j, y1))
            return {
                "y": y_next,
                "err": jnp.where(jump, jnp.nan, err),
                "q": jnp.where(jump, jnp.nan, q),
                "since": jnp.where(jump, 0, since),
                "k": c["k"] + 1,
                "done": converged,
                "status": status,
                "most": jnp.maximum(c["most"], most),
            }

        zero = jnp.int64(0)
        c = jax.lax.while_loop(cond, body, {
            "y": y_from, "err": jnp.nan, "q": jnp.nan, "since": zero, "k": zero,
            "done": ~enabled, "status": jnp.asarray(OK, dtype=jnp.int64), "most": zero,
        })  # fmt: skip
        status = jnp.where(
            (c["status"] == OK) & ~c["done"], STEADY_NOT_REACHED, c["status"]
        ).astype(jnp.int64)
        y = c["y"]
        if not p:
            return y, jnp.zeros((0, n)), status, c["most"]
        # The derivatives by the implicit function theorem, D = (I - Phi_y)^-1 Phi_x, made
        # exact to second order without a custom rule: from y0, the steady state moved by
        # D0 dx (right to first order), one Newton step on y = Phi(x, y) is right to second
        # order; it is plain JAX, so every transformation (jvp, linearize, vmap) sees it.
        # At x itself the step only polishes y within the tolerances.
        xs, ys = jax.lax.stop_gradient(x), jax.lax.stop_gradient(y)
        _, Jx0, Jy0, s0, m0 = phi(xs, dk, ys, size)
        D0 = jax.lax.stop_gradient(jnp.linalg.solve(jnp.eye(n) - Jy0, Jx0))  # (n, p)
        y0 = ys + D0 @ ((x - xs) / size)
        y_end, J_x, J_y, s1, m1 = phi(x, dk, y0, size)
        A = jnp.eye(n) - J_y
        y1 = y0 + jnp.linalg.solve(A, y_end - y0)
        D = jnp.linalg.solve(A, J_x).T  # (p, n): along each direction
        y = jnp.where(enabled, y1, y)
        D = jnp.where(enabled, D, 0.0)
        s_phi = jnp.where(s0 != OK, s0, s1)
        status = jnp.where(s_phi != OK, s_phi, status)
        return y, D, status, jnp.maximum(c["most"], jnp.maximum(m0, m1))

    def crossing(args, t1, succ):
        """A dose of this piece moved past its end, where a cut follows (BAD_REGIMEN)."""
        lag, _ = cm._arrival_impl(args["theta"], geom)
        bt, st_, sp = args["b_time"], args["i_start"], args["i_stop"]
        given = (jnp.isfinite(bt) & (bt >= t1)).any() | (jnp.isfinite(st_) & (st_ >= t1)).any()
        arr_b = bt + lag[args["b_index"]]
        arr_i = sp + lag[args["i_index"]]
        arriving = (jnp.isfinite(bt) & (arr_b >= t1)).any() | (
            jnp.isfinite(st_) & (arr_i > t1)
        ).any()
        return (succ >= 1) & given | (succ == 2) & arriving

    def solve(x, data):
        """States at the output rows (R, n), their directions (R, p, n), theta set by events
        per row, its directions, status, most steps."""
        size = jnp.where(x != 0, jnp.abs(x), 1.0)
        y_base = y_base_of(x, data)
        if p:
            D_base = jax.vmap(lambda e: jax.jvp(lambda xx: y_base_of(xx, data), (x,), (e,))[1])(
                jnp.diag(size)
            )
        else:
            D_base = jnp.zeros((0, n))

        def body(carry, xs):
            prev, D_prev, status, most = carry
            dk, dr, da, kind, use_r, use_a, succ, end_row, active = xs
            y_r, D_r, s_r, m_r = jax.lax.cond(
                use_r, lambda: steady(x, dr, y_base, use_r, size),
                lambda: (y_base, jnp.zeros_like(D_base), jnp.asarray(OK, dtype=jnp.int64),
                         jnp.int64(0)),
            )  # fmt: skip
            y_a, D_a, s_a, m_a = jax.lax.cond(
                use_a, lambda: steady(x, da, y_base, use_a, size),
                lambda: (y_base, jnp.zeros_like(D_base), jnp.asarray(OK, dtype=jnp.int64),
                         jnp.int64(0)),
            )  # fmt: skip
            base = jnp.select([kind == 0, kind == 1], [y_base, prev], y_r)
            D_b = jnp.select([kind == 0, kind == 1], [D_base, D_prev], D_r) if p else D_base
            y_start = jnp.where(use_a, base + y_a - y_base, base)
            D_start = jnp.where(use_a, D_b + D_a - D_base, D_b)
            args, _ = _inputs(x if p else _no_derivatives(x), dk, False)
            args = {**args, "y_start": y_start}
            if p:
                dot = directions(x, dk, size)
                dot["y_start"] = D_start
                out = prog_p(**args, dot=dot)
            else:
                out = prog0(**args)
            ys = out["ys"]
            Y = ys[:, :n]
            S = ys[:, n:].reshape(ys.shape[0], p, n)
            if events:
                TH = out["ths"]
                THD = out["thds"] if p else jnp.zeros((ys.shape[0], 0, TH.shape[1]))
            else:
                TH = jnp.zeros((ys.shape[0], 0))
                THD = jnp.zeros((ys.shape[0], p, 0))
            bad_cut = crossing(args, args["t1"], succ)
            s_piece = jnp.where(bad_cut, jb.BAD_REGIMEN, out["status"])
            first_bad = jnp.select(
                [status != OK, use_r & (s_r != OK), use_a & (s_a != OK), s_piece != OK],
                [status, s_r, s_a, s_piece], OK,
            ).astype(jnp.int64)  # fmt: skip
            status = jnp.where(active, first_bad, status)
            most = jnp.where(active, jnp.maximum(most, jnp.maximum(out["most_steps"],
                                                                   jnp.maximum(m_r, m_a))),
                             most)  # fmt: skip
            end = jnp.where(active, Y[end_row], prev)
            D_end = jnp.where(active, S[end_row], D_prev)
            return (end, D_end, status, most), (Y, S, TH, THD)

        xs = (data["pieces"], data["phi_r"], data["phi_a"], data["kind"], data["use_r"],
              data["use_a"], data["succ"], data["end_row"], data["active"])  # fmt: skip
        init = (y_base, D_base, jnp.asarray(OK, dtype=jnp.int64), jnp.int64(0))
        (_, _, status, most), (Ys, Ss, THs, THDs) = jax.lax.scan(body, init, xs)
        T = Ys.shape[1]
        args0, _ = _inputs(x, jax.tree.map(lambda a: a[0], data["pieces"]), False)
        Ys = jnp.concatenate([Ys, jnp.broadcast_to(y_base, (1, T, n))])
        Ss = jnp.concatenate([Ss, jnp.broadcast_to(D_base, (1, T, p, n))])
        th0 = args0["theta"]
        if events:
            THs = jnp.concatenate([THs, jnp.broadcast_to(th0, (1, T, th0.shape[0]))])
            THDs = jnp.concatenate([THDs, jnp.zeros((1, T, p, th0.shape[0]))])
        else:
            THs = jnp.concatenate([THs, jnp.zeros((1, T, 0))])
            THDs = jnp.concatenate([THDs, jnp.zeros((1, T, p, 0))])
        rp, rl = data["rows_p"], data["rows_l"]
        real = jnp.isfinite(data["t_out"])
        Y = jnp.where(real[:, None], Ys[rp, rl], Ys[rp[0], rl[0]])
        S = jnp.where(real[:, None, None], Ss[rp, rl], 0.0) / size[None, :p, None]
        TH = THs[rp, rl]
        THD = jnp.where(real[:, None, None] & jnp.isfinite(THDs[rp, rl]), THDs[rp, rl], 0.0)
        THD = THD / size[None, :p, None]
        return Y, S, TH, THD, status, most

    def finish(x, data, Y, TH, status, most):
        args0, _ = _inputs(x, jax.tree.map(lambda a: a[0], data["pieces"]), False)
        bad = jnp.where(status == OK, 0.0, jnp.nan)
        Y = Y * jnp.where(status == OK, 1.0, jnp.nan) + bad * jnp.sum(x)
        th_rows = TH if events else None
        over = _with_series(args0, data["t_out"])
        return outputs_of(args0["theta"], Y, data["t_out"], th_rows, over), status, most

    if not p:

        def impl(x, data):
            x = _no_derivatives(x)
            Y, _, TH, _, status, most = solve(x, data)
            return finish(jax.lax.stop_gradient(x), data, Y, TH, status, most)

        cm._lazy[key] = impl
        return impl

    @jax.custom_jvp
    def states(x, data):
        Y, _, TH, _, status, most = solve(x, data)
        return Y, TH, status, most

    @states.defjvp
    def states_jvp(primals, tangents):
        x, data = primals
        if native:
            x = jax_order.refuse(x, _NATIVE_SECOND)
        Y, S, TH, THD, status, most = solve(x, data)
        S = jax_order.forward_only(S, _FORWARD_SECOND)
        dY = jnp.einsum("tpn,p->tn", S, tangents[0])
        dTH = jnp.einsum("tpk,p->tk", THD, tangents[0])
        none = lambda a: np.zeros(a.shape, dtype=jax.dtypes.float0)  # noqa: E731 - counts
        return (Y, TH, status, most), (dY, dTH, none(status), none(most))

    def impl(x, data):
        Y, TH, status, most = states(x, data)
        return finish(x, data, Y, TH, status, most)

    cm._lazy[key] = impl
    return impl
