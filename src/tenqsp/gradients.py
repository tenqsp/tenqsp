# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Derivatives of a simulation (step 4.4d; design note ``docs/design/step4_4d_api.md``).

- ``Function`` (``sim.function(scenario, wrt=[...])``): the simulation as a JAX
  function of the numbers named in ``wrt``, ``f(x) -> {output: array}``. At each ``x`` it runs
  the JAX solver (no derivative through its choice of steps), and the derivatives come in
  one of two ways (``derivatives=``; "auto" picks forward up to ``FORWARD_MAX`` numbers in
  ``wrt``, reverse above, design decision 2026-10-31):

  - ``"forward"``: the run carries the derivative of the solution along each ``wrt`` number
    (forward sensitivities, ``jax_backend._program(forward=p)``), and ``jax.jvp``,
    ``jax.jacfwd`` and ``jax.grad`` read them. Cost grows with the number of names; no
    record. Every derivative's error steers the steps, as the solution's does.
  - ``"reverse"``: the run is recorded and replayed (``jax_replay``), and the replay's
    arithmetic carries the derivatives; ``jax.grad`` costs the same whatever the number of
    names. The steps are chosen for the derivatives too (design note §6.3, design decision
    2026-10-25): the run carries the derivative along one direction mixing every ``wrt``
    number (each moved in proportion to its value, with fixed random signs and weights, so
    none cancels another), whose error steers the steps as the solution's does.

  Either way ``f`` is pure JAX: ``jax.grad``, ``jax.jacfwd``, ``jax.jit`` and ``jax.vmap``
  all work on it. A run that fails gives NaN outputs (and NaN derivatives) rather than an
  error, so an optimizer can step back; ``f.status(x)`` says why.
- ``Sensitivity`` (``sim.sensitivity(scenario, wrt=[...])``): d output / d each name at
  every output time, once, at the scenario's values (forward mode); a failing run raises.

``wrt`` names (design note §4): a parameter (``"CL"``; a per-category parameter ``"k"``
expands to every entry, ``"k[R]"`` is one), or a number of the scenario's regimen, counted
from 1 in time order: ``"dose 1 amount"``, ``"dose 1 time"``, ``"infusion 1 rate"``,
``"infusion 1 amount"``, ``"infusion 1 duration"``, ``"infusion 1 start"``. Changing an
infusion's duration keeps its rate (the stop moves) unless its amount is in ``wrt`` too
(then the amount is kept); its rate or amount keep the duration; its start keeps the
duration (both ends move).

Everything structural is fixed by the scenario (outputs, output times, the number of doses
and where they go, the names in ``wrt``); a new scenario of the same shape shares the build.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from tenqsp.backends import jax_backend as jb
from tenqsp.backends import jax_order, jax_replay
from tenqsp.backends.jax_bdf import OK, STATUS_TEXT

DERIVATIVES = ("auto", "forward", "reverse")
FORWARD_MAX = 40  # "auto": forward sensitivities up to this many wrt numbers, reverse above
# (design decision 2026-10-31: forward is cheaper below it for gradients, and for every
# full Jacobian measured; docs/benchmarks.md, "Forward or reverse")
RECORD_ROOM = 2  # the record holds 2x the steps of the run at the scenario's values, by
# default (``record_room=``; design decision 2026-11-12, replacing 4x / 2x above 2,000 states:
# memory grows with states x room, and a gradient at x0 uses only 1x)
REUSE_WITHIN = 1.5  # a build whose record is at most this much larger is shared
BATCH = ("vmap", "stacked")  # FunctionBatch's batch= (ADR 0010; "vmap" the default)
# batch="stacked" is refused where the scenarios' doses fall at so many different times that
# the shared run restarts far more often than any one scenario would: more distinct dose and
# infusion times among all of them than this many times the most of any one, plus this many
STACK_TIMES_FACTOR = 4


def record_slots(k: int) -> int:
    """The record's size for ``k`` steps: a power of two up to 128, then the next multiple of
    a quarter of a power of two (128, 160, 192, 224, 256, 320, ...), so the room past ``k``
    is at most a quarter more than asked, not up to double. Always a multiple of the
    replay's block (32) from 128 on."""
    k = max(1, int(k))
    if k <= 128:
        return jb.slots(k)
    step = (1 << ((k - 1).bit_length() - 1)) // 4
    return -(-k // step) * step


RECORD_FULL = 100  # status: a run needing more steps than the record holds
_STATUS = {
    **STATUS_TEXT,
    jb.TOO_MANY_EVENTS: f"more than {jb.MAX_EVENTS} switch events (a condition flips back and "
    "forth)",
    jb.TOO_MANY_EXTINCTIONS: f"more than {jb.EXTINCTION_RECORDS} extinctions",
    jb.BAD_ARRIVAL: "a lag or bioavailability below 0 or not finite, or an infusion duration "
    "or rate set by the model not above 0",
    jb.BAD_REGIMEN: "a dose or infusion moved before the start (or across a reset or "
    "steady-state time), or a negative amount, rate or duration",
    12: "no steady state within the most dosing intervals tried",
    jb.SWITCH_CAPACITY: "more switch times than at the scenario's values (make a new "
    "sim.function(...) at this x)",
    RECORD_FULL: (
        "too many steps for the record (make a new sim.function(...) at this x, or at this "
        "tolerance; derivatives='forward' keeps no record)"
    ),
}
_DOSE = re.compile(r"dose\s+(\d+)\s+(amount|time)")
_INFUSION = re.compile(r"infusion\s+(\d+)\s+(rate|amount|duration|start)")


class Function:
    """The simulation as a JAX function of the numbers named in ``wrt`` (see the module
    docstring). ``f.names``: what each entry of ``x`` is; ``f.x0``: their values in the
    scenario; ``f(x)``: ``{output: array (n_t, ...)}``; ``f.unpack(x)``: ``x`` by name;
    ``f.status(x)``: ``"ok"`` or why the run at ``x`` failed (outputs NaN);
    ``f.steps(x)``: the most solver steps of that run between two doses or events;
    ``f.derivatives``: ``"forward"``, ``"reverse"`` or ``False``.

    ``f(x, rtol=..., atol=...)`` runs that call at other tolerances than the simulator's
    (for checking that the tolerance is tight enough), with no new build or compile; see
    ``_tolerances``."""

    def __init__(
        self, sim, scenario=None, *, wrt: Sequence[str], derivatives="auto", record_room=None
    ):
        from tenqsp.simulate import Scenario

        derivatives = _derivatives_option(derivatives)
        sc = scenario if scenario is not None else Scenario()
        if not isinstance(sc, Scenario):
            raise TypeError(f"The first argument is a tq.Scenario, not {sc!r}.")
        cm = _setup(sim, [sc])
        run, regimen = _run_of(sim, cm, sc)
        self.scenario, self.outputs = sc, sim.outputs
        self.model = sim.model
        self._cm = cm
        self.names, where = _resolve(cm, wrt, regimen)
        self._run, self._regimen = run, regimen
        self.x0 = _x0(run, where, regimen)
        self._data = _data(run, where, regimen)
        self._n_t = run.t_out.size
        self.derivatives = _choose(derivatives, len(self.names))
        self.record_room = _room_option(record_room, self.derivatives)
        need = _probe(cm, run, self._data, self.x0, self.derivatives)
        self._need = need
        self._impl, self.capacity = _program_for(
            cm,
            run.model_doses,
            self.derivatives,
            self.outputs,
            len(self.names),
            need,
            self.record_room,
        )

    def __call__(self, x, *, rtol=None, atol=None, max_steps=None, with_steps=False):
        """``{output: array}`` at ``x``; ``rtol``, ``atol``, ``max_steps``: this call's (None:
        the simulator's). ``with_steps=True``: ``(outputs, steps)``, ``steps`` as
        ``self.steps`` gives it, from the same run (traceable: inside ``jax.jit`` too)."""
        data = _tolerances(self._data, rtol, atol, max_steps)
        out, _, most = self._impl(jnp.asarray(x, dtype=jnp.float64), data)
        out = {k: v[: self._n_t] for k, v in out.items()}
        return (out, jax.lax.stop_gradient(most)) if with_steps else out

    def status(self, x, *, rtol=None, atol=None, max_steps=None) -> str:
        """``"ok"``, or why the run at ``x`` failed (its outputs are NaN)."""
        data = _tolerances(self._data, rtol, atol, max_steps)
        _, code, _ = self._impl(jnp.asarray(x, dtype=jnp.float64), data)
        code = int(code)
        if code == RECORD_FULL:
            return _record_full_text(self.capacity, self._need, self.record_room)
        return "ok" if code == OK else _STATUS.get(code, f"status {code}")

    def steps(self, x, *, rtol=None, atol=None, max_steps=None) -> int:
        """The most solver steps that the run of ``f(x)`` takes between two doses or events:
        the simulator's ``max_steps`` is a limit on this number. Counted also when the run
        fails. For setting ``max_steps`` from the work a run takes at reasonable values."""
        x = jax.lax.stop_gradient(jnp.asarray(x, dtype=jnp.float64))  # a count
        _, _, most = self._impl(x, _tolerances(self._data, rtol, atol, max_steps))
        return int(most)

    def unpack(self, x) -> dict[str, float]:
        """``x`` by name."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (len(self.names),):
            raise ValueError(f"x has {len(self.names)} entries ({list(self.names)}).")
        return dict(zip(self.names, (float(v) for v in x), strict=True))

    @property
    def t(self) -> np.ndarray:
        return self._run.t_out

    def __repr__(self) -> str:
        return f"<tq Function of {list(self.names)} -> {list(self.outputs)} at {self._n_t} times>"


class FunctionBatch:
    """The simulation of several scenarios as one JAX function: ``fs = sim.function([sc1,
    sc2, ...], wrt=["CL", "V"])``, then ``fs(X)`` with ``X`` one row of values per scenario
    (``fs.x0``: their values in the scenarios) -> ``{output: array (scenarios, times,
    ...)}``. Each scenario keeps its own regimen, output times, start and starting state;
    every one runs in one ``jax.vmap`` call of one build. The scenarios are padded to the
    largest number of doses, infusions and output times among them with slots the solver
    never reaches (at t = +inf), so the padding changes no value and no derivative. Each
    scenario's outputs fill ``fs.n_times[i]`` times (``fs.t[i]``, ``fs.mask[i]``); the
    rest of the row is NaN. ``fs.status(X)``: one ``"ok"`` or reason per scenario;
    ``fs.steps(X)``: one step count per scenario. The names in ``wrt`` are those of
    ``sim.function``; a dose number must exist in every scenario.
    ``fs(X, rtol=..., atol=...)``: other tolerances for this call, as for ``sim.function``."""

    def __init__(
        self, sim, scenarios, *, wrt: Sequence[str], derivatives="auto", record_room=None,
        batch="vmap", check=True, backend="jax",
    ):  # fmt: skip
        from tenqsp.simulate import Scenario

        derivatives = _derivatives_option(derivatives)
        if batch not in BATCH:
            raise ValueError(f"batch= is 'vmap' (the default) or 'stacked', not {batch!r}.")
        scenarios = tuple(scenarios)
        if not scenarios:
            raise ValueError("Give at least one scenario.")
        for sc in scenarios:
            if not isinstance(sc, Scenario):
                raise TypeError(f"Every scenario is a tq.Scenario, not {sc!r}.")
        cm = _setup(sim, scenarios)
        self.scenarios, self.outputs, self.model = scenarios, sim.outputs, sim.model
        runs = [_run_of(sim, cm, sc) for sc in scenarios]
        doses = {run.model_doses for run, _ in runs}
        if len(doses) > 1:
            raise ValueError(
                "Some scenarios give a regimen and others use the model's own doses; give "
                "every scenario a regimen (tq.Regimen() for none)."
            )
        names = None
        resolved = []
        for i, (_run, regimen) in enumerate(runs):
            try:
                n_i, where = _resolve(cm, wrt, regimen)
            except ValueError as e:
                raise ValueError(f"scenario {i + 1} ({_label(scenarios[i])}): {e}") from None
            if names is not None and n_i != names:  # pragma: no cover - same wrt, same names
                raise ValueError(f"scenario {i + 1}: wrt names {n_i}, the first {names}.")
            names = n_i
            resolved.append(where)
        self.names = names
        if any("before" in run.args for run, _ in runs):  # one layout for every scenario
            for run, _ in runs:
                if "before" not in run.args:
                    run.args["before"] = jnp.zeros(run.args["t_out"].shape[0], dtype=bool)
        sizes = {  # b_amount is None with the model's own doses (amounts from its formulas)
            k: max(run.args[k].shape[0] for run, _ in runs)
            for k in _PADDED
            if runs[0][0].args.get(k) is not None
        }
        for run, _ in runs:
            _pad_run(run, sizes)
        _align_series([run for run, _ in runs], getattr(cm.plan, "series_slots", {}))
        self.x0 = np.stack([_x0(run, w, reg) for (run, reg), w in zip(runs, resolved, strict=True)])
        datas = [_data(run, w, reg) for (run, reg), w in zip(runs, resolved, strict=True)]
        for i, d in enumerate(datas[1:], start=2):
            same = jax.tree.map(lambda a, b: a.shape == b.shape, datas[0], d)
            if not all(jax.tree.leaves(same)):
                raise ValueError(
                    f"scenario {i} ({_label(scenarios[i - 1])}) cannot share a build with the "
                    "first: a dose named in wrt reaches a different number of cells. Make one "
                    "function per kind of scenario."
                )
        self._data = jax.tree.map(lambda *a: jnp.stack(a), *datas)
        self.derivatives = _choose(derivatives, len(names))
        self.record_room = _room_option(record_room, self.derivatives)
        # reverse derivatives size their record from a run of each scenario (which also
        # checks that it runs); otherwise the batch is checked below, in one call of its build
        need = 0
        if self.derivatives == "reverse":
            need = max(
                _probe(cm, run, d, x0, self.derivatives)
                for (run, _), d, x0 in zip(runs, datas, self.x0, strict=True)
            )
        self._need = need
        impl, self.capacity = _program_for(
            cm,
            runs[0][0].model_doses,
            self.derivatives,
            self.outputs,
            len(names),
            need,
            self.record_room,
        )
        if backend not in ("jax", "native"):
            raise ValueError(f"backend= is 'jax' (the default) or 'native', not {backend!r}.")
        if backend == "native":  # the solve compiled by numba (ADR 0011)
            from tenqsp.backends.native import program as native

            why = native.unsupported(cm, self.derivatives)
            if why is None and any(getattr(run, "over_time", None) for run, _ in runs):
                why = "a parameter given over time (tq.series); use backend='jax'"
            if why is None and any(_model_set(run) for run, _ in runs):
                why = "an infusion whose duration or rate the model sets; use backend='jax'"
            if why is not None:
                raise ValueError(f"backend='native' is not possible here: {why}.")
            if batch != "vmap":
                raise ValueError("backend='native' runs each scenario with its own steps: "
                                 "batch='vmap'.")  # fmt: skip
            impl = native.native_sens_program(
                cm, runs[0][0].model_doses, self.outputs, len(names) if self.derivatives else 0
            )
        self.backend = backend
        key = ("batch", impl)
        if key not in cm._lazy:
            cm._lazy[key] = jax.jit(jax.vmap(impl))
        self._impl = cm._lazy[key]
        self._cm = cm
        self.n_times = np.array([run.t_out.size for run, _ in runs])
        T = int(self.n_times.max())
        self.mask = np.arange(T)[None, :] < self.n_times[:, None]
        self.t = np.full((len(runs), T), np.nan)
        for i, (run, _) in enumerate(runs):
            self.t[i, : run.t_out.size] = run.t_out
        self._T, self._mask = T, jnp.asarray(self.mask)
        # stacked or one jax.vmap call (ADR 0010)
        why = _why_not_stacked(cm, self.derivatives, runs, len(scenarios))
        if batch == "stacked" and why is not None:
            raise ValueError(f"batch='stacked' is not possible here: {why}. Use batch='vmap'.")
        self.batch = batch
        self._vmap_impl = self._impl
        if self.batch == "stacked":
            t_all = np.stack([np.asarray(run.args["t_out"], dtype=np.float64) for run, _ in runs])
            union = np.unique(t_all[np.isfinite(t_all)])
            rows = np.where(np.isfinite(t_all), np.searchsorted(union, t_all), 0)
            stacked = _stacked_impl(
                cm, runs[0][0].model_doses, self.derivatives, self.outputs, len(names),
                len(scenarios), union.size, rows.shape[1],
            )  # fmt: skip
            # the layout of the times is an input: new times of the same shape compile nothing
            layout = (jnp.asarray(union, dtype=jnp.float64), jnp.asarray(rows, dtype=jnp.int64))
            self._impl = lambda X, data: stacked(X, data, *layout)
        if check and self.derivatives != "reverse":
            self._check_runs(runs)

    def _check_runs(self, runs) -> None:
        """Every scenario runs at its own values: one call of the build (its compile is then
        reused by calls of ``fs``); a scenario that does not run raises, with the solver's
        reason. ``check=False`` leaves it to the first call (``fs.status`` says why)."""
        _, codes, _ = self._impl(jnp.asarray(self.x0), self._data)
        if np.all(np.asarray(codes) == OK):
            return
        if self.batch == "stacked":
            _, codes, _ = self._vmap_impl(jnp.asarray(self.x0), self._data)
        for i, c in enumerate(np.asarray(codes)):
            if int(c) != OK:
                run = runs[i][0]
                probe = jb._program(self._cm, ledger=False, model_doses=run.model_doses)
                args, _ = _inputs(jnp.asarray(self.x0[i]), jax.tree.map(lambda a, i=i: a[i],
                                                                        self._data),
                                  run.model_doses)  # fmt: skip
                try:
                    jb._check(self._cm, probe(**args), run)
                except Exception as e:  # noqa: BLE001 - re-raised with the scenario named
                    raise type(e)(f"scenario {i + 1} ({_label(self.scenarios[i])}): {e}") from None
                raise jb.SolverError(f"scenario {i + 1} ({_label(self.scenarios[i])}) does not "
                                  f"run at its values: {_STATUS.get(int(c), int(c))}.")  # fmt: skip

    def __len__(self) -> int:
        return len(self.scenarios)

    def __call__(self, X, *, rtol=None, atol=None, max_steps=None, with_steps=False):
        """``{output: (scenarios, times, ...)}`` at ``X``; ``rtol``, ``atol``, ``max_steps``:
        this call's (None: the simulator's). ``with_steps=True``: ``(outputs, steps)``, one
        count per scenario as ``self.steps`` gives it, from the same run (traceable)."""
        out, _, most = self._impl(self._x(X), _tolerances(self._data, rtol, atol, max_steps))
        result = {}
        for k, v in out.items():
            v = v[:, : self._T]
            m = self._mask.reshape(self._mask.shape + (1,) * (v.ndim - 2))
            result[k] = jnp.where(m, v, jnp.nan)
        return (result, jax.lax.stop_gradient(most)) if with_steps else result

    def status(self, X, *, rtol=None, atol=None, max_steps=None) -> tuple[str, ...]:
        """``"ok"``, or why the run failed (its outputs are NaN), for each scenario. (A stacked
        run that fails gives NaN for every scenario; this then runs them one by one, to say
        which failed and why.)"""
        data = _tolerances(self._data, rtol, atol, max_steps)
        _, codes, _ = self._impl(self._x(X), data)
        if self.batch == "stacked" and np.any(np.asarray(codes) != OK):
            _, codes, _ = self._vmap_impl(self._x(X), data)
        full = _record_full_text(self.capacity, self._need, self.record_room or RECORD_ROOM)
        return tuple(
            full
            if int(c) == RECORD_FULL
            else ("ok" if int(c) == OK else _STATUS.get(int(c), f"status {int(c)}"))
            for c in np.asarray(codes)
        )

    def steps(self, X, *, rtol=None, atol=None, max_steps=None) -> tuple[int, ...]:
        """The most solver steps between two doses or events, for each scenario (see
        ``Function.steps``)."""
        X = jax.lax.stop_gradient(self._x(X))  # a count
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
            f"{len(self)} scenarios, up to {self._T} times, {self.batch}>"
        )


# padded across a batch (jax_backend._prepare's slot layout): name -> padding value
_PADDED = ("t_out", "before", "b_time", "b_index", "b_amount", "i_start", "i_stop", "i_index",
           "i_rate", "sw_capacity", "i_formula", "i_share")  # fmt: skip
_PAD_VALUE = {"t_out": np.inf, "b_time": np.inf, "i_start": np.inf, "i_stop": np.inf,
              "i_formula": -1}  # fmt: skip
_MODEL_RATES = ("i_formula", "i_share")  # infusions whose duration or rate the model sets


def _model_set(run) -> bool:
    """Whether the run has an infusion whose duration or rate the model sets."""
    f = run.args.get("i_formula")
    return f is not None and bool(np.any(np.asarray(f) >= 0))


def _pad_run(run, sizes) -> None:
    """Pad a run's slots to ``sizes`` (more slots of the kind the solver never reaches)."""
    for k, n in sizes.items():
        a = run.args.get(k)
        if a is None or a.shape[0] == n:
            continue
        fill = jnp.full((n - a.shape[0], *a.shape[1:]), _PAD_VALUE.get(k, 0), dtype=a.dtype)
        run.args[k] = jnp.concatenate([a, fill])


def _align_series(runs, line_slots=None) -> None:
    """Give every run of a batch the same parameters given over time, with the same number
    of points (one shape, one build): a run without a series for one of them gets a
    constant one at its own value."""
    names = {}
    for run in runs:
        for name, (i, _) in getattr(run, "over_time", {}).items():
            names[name] = i
    if not names:
        return
    from tenqsp.series import series

    for run in runs:
        own = dict(getattr(run, "over_time", {}))
        for name, i in names.items():
            if name not in own:
                own[name] = (i, series([run.t0], [float(run.th[i])]))
        run.over_time = {name: own[name] for name in sorted(names, key=names.get)}
        run.args.update(jb.series_args(run.over_time, line_slots))
    K = max(run.args["ser_t"].shape[1] for run in runs)
    for run in runs:
        t, v = run.args["ser_t"], run.args["ser_v"]
        if t.shape[1] < K:
            extra = K - t.shape[1]
            run.args["ser_t"] = jnp.concatenate([t, jnp.full((t.shape[0], extra), jnp.inf)], 1)
            run.args["ser_v"] = jnp.concatenate([v, jnp.repeat(v[:, -1:], extra, axis=1)], 1)


def _label(sc) -> str:
    return f"'{sc.name}'" if sc.name else "no name"


def _derivatives_option(derivatives):
    if derivatives is True:  # the default before "auto" existed
        derivatives = "auto"
    if derivatives is not False and derivatives not in DERIVATIVES:
        raise TypeError(
            "derivatives= is 'auto' (the default), 'forward', 'reverse' or False, "
            f"not {derivatives!r}."
        )
    return derivatives


def _room_option(record_room, derivatives: str):
    """``record_room=``: None (the default, ``RECORD_ROOM``) or a number >= 1; reverse only."""
    if record_room is None:
        return RECORD_ROOM if derivatives == "reverse" else None
    if isinstance(record_room, bool) or not isinstance(record_room, int | float):
        raise TypeError(f"record_room= is a number (at least 1), not {record_room!r}.")
    if not np.isfinite(record_room) or record_room < 1:
        raise ValueError(f"record_room= is at least 1 (got {record_room}).")
    if derivatives != "reverse":
        how = "derivatives=False" if derivatives is False else f"derivatives='{derivatives}'"
        raise ValueError(
            f"record_room= sizes the record of reverse derivatives; this function uses {how}, "
            "which keeps no record. Pass derivatives='reverse', or leave record_room out."
        )
    return float(record_room)


def _record_full_text(capacity: int, need: int, room: float) -> str:
    more = max(2, int(np.ceil(room * 2)))
    return (
        f"too many steps for the record: this run needs more than the {capacity:,} it holds "
        f"({room:g}x the {need:,} of the run at x0). Make the function with "
        f"record_room={more} (about {more / room:.2g}x the memory), or a new sim.function(...) "
        "with x0 near this x (or at this tolerance); derivatives='forward' keeps no record"
    )


def _choose(derivatives, n_names: int):
    if derivatives == "auto":
        return "forward" if n_names <= FORWARD_MAX else "reverse"
    return derivatives


def _setup(sim, scenarios=()):
    """The compiled model (with a line for each parameter a scenario gives as a linear
    series); derivatives come from the JAX BDF. (The step limit, the simulator's
    ``max_steps``, is an input of the programs, like the tolerances: in ``_run_of``.)"""
    from tenqsp.series import linear_names

    options = dict(sim.options)
    if options.get("method", "BDF") != "BDF":
        raise ValueError("Derivatives come from the JAX BDF; the method must be 'BDF'.")
    return sim.model.compile(linear_series=linear_names([sc.params for sc in scenarios]))


def _run_of(sim, cm, sc):
    """A scenario's inputs laid out in slots (``jax_backend._prepare``), and its regimen
    (None: the model's own doses)."""
    from tenqsp.simulate import _ModelDoses

    if sc.times is None:
        raise ValueError("Give the output times in the scenario: times=[...].")
    options = sim.options
    regimen = None if isinstance(sc.regimen, _ModelDoses) else sc.regimen
    t0 = 0.0 if sc.start is None else sc.start
    run = jb._prepare(
        cm,
        (t0, sc.times[-1]),
        list(sc.times),  # (a list: keeps tq.before marks)
        sc.params or None,
        None,
        "BDF",
        options.get("rtol", 1e-6),
        options.get("atol", 1e-6),
        options.get("max_step", np.inf),
        False,
        regimen,
        sc.initial_vector(cm),
        max_steps=options.get("max_steps", 100_000),
        at_dose=options.get("at_dose", "after"),
    )
    return run, regimen


def _probe(cm, run, data, x0, derivatives) -> int:
    """Run once at ``x0``: a scenario that does not run at all is an error here. Returns the
    steps the run took (what sizes the record, for reverse derivatives)."""
    if cm.n_states == 0:  # a model given by formulas: nothing to run
        return 0
    steer = derivatives == "reverse"
    probe = jb._program(cm, ledger=False, model_doses=run.model_doses, steer=steer)
    args, dot = _inputs(jnp.asarray(x0), data, run.model_doses)
    out = probe(**args, dot=dot) if steer else probe(**args)
    jb._check(cm, out, run)
    return max(int(out["n_steps"]), int(out["segments"])) if steer else 0


def _program_for(cm, model_doses, derivatives, outputs, p: int, need: int, room=None):
    """The jitted program and the record's capacity (0 without a record)."""
    if cm.n_states == 0:
        return _formula_program(cm, model_doses, outputs, bool(derivatives)), 0
    if derivatives == "forward":  # sensitivities carried along the run: no record
        return _sens_program(cm, model_doses, outputs, p), 0
    if not derivatives:  # the solve alone: no record, no replay (step 4.6, decision 1)
        return _forward_program(cm, model_doses, outputs), 0
    # the run at the scenario's values (steered as f's) sets the room in the record; a build
    # of this shape whose record is a little larger (REUSE_WITHIN) is shared, not rebuilt
    capacity = record_slots(int(np.ceil(room * need)))
    built = sorted(
        k[2]
        for k in cm._lazy
        if isinstance(k, tuple)
        and k[:2] == ("jax_function", model_doses)
        and k[3:] == (tuple(outputs), jb.tier(cm))
        and capacity <= k[2] <= REUSE_WITHIN * capacity
    )
    capacity = built[0] if built else capacity
    return _function_program(cm, model_doses, capacity, outputs), capacity


def _why_not_stacked(cm, derivatives, runs, units: int) -> str | None:
    """Why these scenarios cannot run as one stacked system (ADR 0010; None: they can)."""
    if units < 2:
        return "one scenario (stacking needs two or more)"
    why = jb.stacked_unsupported(cm)
    if why is not None:
        return why
    if derivatives == "reverse":
        return "reverse derivatives (the replay of a stacked run is not available)"
    if any("before" in run.args for run, _ in runs):
        return "outputs read before a dose (at_dose, tq.before)"
    if any(_model_set(run) for run, _ in runs):
        return "an infusion whose duration or rate the model sets"
    if any(getattr(run, "over_time", None) for run, _ in runs):
        return "a parameter given over time (tq.series)"
    if len({float(run.args["t0"]) for run, _ in runs}) > 1:
        return "the scenarios start at different times"
    times = [
        {float(t) for k in ("b_time", "i_start") for t in np.asarray(run.args[k])
         if np.isfinite(t)}
        for run, _ in runs
    ]  # fmt: skip
    most = max(len(t) for t in times)
    distinct = len(set().union(*times))
    if distinct > STACK_TIMES_FACTOR * most + STACK_TIMES_FACTOR:
        return (
            f"the scenarios dose at {distinct} different times (at most {most} each): the "
            "shared run would restart at every one"
        )
    return None


def _stacked_impl(cm, model_doses, derivatives, outputs, p, units, n_union, n_times):
    """``impl(X, data, union, rows) -> ({output: (units, T, ...)}, status (units,), most steps
    (units,))`` for a stacked batch (``jax_backend._stacked_program``): the run writes every
    unit's state at the union of their output times (``union``, ``n_union`` of them), and each
    unit's rows are picked out (``rows``, (units, n_times)). Derivatives as
    ``_sens_program``'s (forward sensitivities, read by a custom JVP) or none
    (``derivatives=False``). One status for all: a stacked run that fails fails every unit
    (``FunctionBatch.status`` then reruns them one by one)."""
    P = p if derivatives == "forward" else 0
    key = ("jax_stacked_function", model_doses, tuple(outputs), P, units, n_union, n_times)
    if key in cm._lazy:
        return cm._lazy[key]
    run_program = jb._stacked_program(cm, model_doses=model_doses, forward=P, units=units)
    outputs_of = _outputs_of(cm, outputs)
    n, U = cm.n_states, units
    who = jnp.arange(U)[:, None]

    def call(args, dot, t_union, rows_j):
        out = run_program(
            theta=args["theta"], t0=args["t0"][0], t1=args["t1"], t_out=t_union,
            b_time=args["b_time"], b_index=args["b_index"], b_amount=args["b_amount"],
            i_start=args["i_start"], i_stop=args["i_stop"], i_index=args["i_index"],
            i_rate=args["i_rate"], rtol=args["rtol"][0], atol=args["atol"],
            max_step=jnp.min(args["max_step"]), max_steps=jnp.max(args["max_steps"]),
            y_start=args["y_start"], dot=dot,
        )  # fmt: skip
        ys = out["ys"]
        Y = ys[:, : U * n].reshape(-1, U, n)[rows_j, who, :]  # (U, T, n)
        S = ys[:, U * n :].reshape(-1, P, U, n)[rows_j, :, who, :] if P else None  # (U,T,P,n)
        return Y, S, out["status"], out["most_steps"]

    def args_of(X, data):
        return jax.vmap(lambda x, d: _inputs(x, d, model_doses)[0])(X, data)

    def finish(X, data, Y, status, most):
        real = jnp.isfinite(data["t_out"])  # (U, T)
        Y = jnp.where(real[..., None], Y, Y[:, :1])
        args = args_of(X, data)  # theta with X's derivatives, for the outputs
        bad = jnp.where(status == OK, 0.0, jnp.nan)
        Y = Y * jnp.where(status == OK, 1.0, jnp.nan) + bad * jnp.sum(X)
        outs = jax.vmap(outputs_of)(args["theta"], Y, data["t_out"])
        return outs, jnp.broadcast_to(status, (U,)), jnp.broadcast_to(most, (U,))

    if not P:

        def impl(X, data, t_union, rows_j):
            args = args_of(_no_derivatives(X), data)
            Y, _, status, most = call(args, None, t_union, rows_j)
            return finish(jax.lax.stop_gradient(X), data, Y, status, most)

        jitted = jax.jit(impl)
        cm._lazy[key] = jitted
        return jitted

    def solve(X, data, t_union, rows_j):
        def moved(x, d):
            args, _ = _inputs(x, d, model_doses)
            return {k: args[k] for k in _REGIMEN if args[k] is not None}

        args = args_of(X, data)
        # each direction is one entry of x moved in proportion to its value (one scale)
        size = jnp.where(X != 0, jnp.abs(X), 1.0)  # (U, p)
        dot = jax.vmap(
            lambda x, d, sz: jax.vmap(lambda e: jax.jvp(lambda xx: moved(xx, d), (x,), (e,))[1])(
                jnp.diag(sz)
            )
        )(X, data, size)  # fmt: skip
        dot = {k: jnp.where(jnp.isfinite(v), v, 0.0) for k, v in dot.items()}
        Y, S, status, most = call(args, dot, t_union, rows_j)
        S = S / size[:, None, :, None]
        real = jnp.isfinite(data["t_out"])
        S = jnp.where(real[..., None, None], S, 0.0)
        return Y, S, status, most

    @jax.custom_jvp
    def states(X, data, t_union, rows_j):
        Y, _, status, most = solve(X, data, t_union, rows_j)
        return Y, status, most

    @states.defjvp
    def states_jvp(primals, tangents):
        X, data, t_union, rows_j = primals
        Y, S, status, most = solve(X, data, t_union, rows_j)
        S = jax_order.forward_only(S, _FORWARD_SECOND)
        dY = jnp.einsum("utpn,up->utn", S, tangents[0])
        none = lambda a: np.zeros(a.shape, dtype=jax.dtypes.float0)  # noqa: E731 - counts
        return (Y, status, most), (dY, none(status), none(most))

    def impl(X, data, t_union, rows_j):
        Y, status, most = states(X, data, t_union, rows_j)
        return finish(X, data, Y, status, most)

    jitted = jax.jit(impl)
    cm._lazy[key] = jitted
    return jitted


class Sensitivity:
    """d output / d each name in ``wrt`` at every output time, at the scenario's values:
    ``s["conc"]["CL"]`` (shape ``(n_t, ...)``), ``s.t``, ``s.values["conc"]`` (the outputs),
    ``s.table()`` (a pandas DataFrame). With ``relative=True`` each is
    ``d y / d theta x theta / y`` ("% change per % change"), NaN where ``y`` is 0."""

    def __init__(self, f: Function, relative: bool = False):
        x0 = jnp.asarray(f.x0)
        values = {k: np.asarray(v) for k, v in f(x0).items()}
        if f.status(x0) != "ok":  # pragma: no cover - the probe in Function raised already
            raise jb.SolverError(f"The run failed: {f.status(x0)}.")
        jac = jax.jacfwd(f)(x0)
        self.t = f.t
        self.names = f.names
        self.relative = relative
        self.values = values
        self._d: dict[str, dict[str, np.ndarray]] = {}
        for out, J in jac.items():
            J = np.asarray(J)  # (n_t, ..., n_x)
            per = {}
            for i, name in enumerate(self.names):
                d = J[..., i]
                if relative:
                    y = values[out]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        d = np.where(y == 0, np.nan, d * float(f.x0[i]) / y)
                per[name] = d
            self._d[out] = per

    def __getitem__(self, output: str) -> dict[str, np.ndarray]:
        if output not in self._d:
            raise KeyError(f"'{output}' is not an output; the outputs are {list(self._d)}.")
        return self._d[output]

    def table(self):
        """One row per output time, one column per (output, name): outputs with one value
        per time (an output over axes is in ``s[output]``)."""
        import pandas as pd

        cols = {}
        for out, per in self._d.items():
            for name, d in per.items():
                if d.ndim == 1:
                    cols[(out, name)] = d
        if not cols:
            raise ValueError("No output has one value per time; read them with s[output].")
        df = pd.DataFrame(cols, index=pd.Index(self.t, name="t"))
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["output", "wrt"])
        return df

    def __repr__(self) -> str:
        kind = " (relative)" if self.relative else ""
        return (
            f"<tq Sensitivity{kind}: d {list(self._d)} / d {list(self.names)} at "
            f"{self.t.size} times>"
        )


# ----------------------------------------------------------------------------- names


def _entries(cm) -> dict[str, int]:
    """Every parameter entry by name, with its place in theta: ``"CL"``, ``"k[R]"``."""
    out = {}
    for name, sl in cm.params.index.items():
        if cm.params.over[name] is None:
            out[name] = sl.start
        else:
            for j, lab in enumerate(cm.params.labels[name]):
                lab = lab if isinstance(lab, str) else ", ".join(lab)
                out[f"{name}[{lab}]"] = sl.start + j
    return out


def _refuse_series_wrt(scenario, wrt) -> None:
    """A parameter in ``wrt`` that a scenario gives over time (``tq.series``) is refused: the
    series sets it at every time, so a derivative with respect to it is not defined."""
    from tenqsp.series import series

    many = isinstance(scenario, list | tuple)
    scenarios = list(scenario) if many else [scenario]
    names = [wrt] if isinstance(wrt, str) else list(wrt)
    base = [re.split(r"\s*\[", w.strip())[0] for w in names if isinstance(w, str)]
    for i, sc in enumerate(scenarios):
        params = getattr(sc, "params", None) or {}
        for name in base:
            if isinstance(params.get(name), series):
                who = f"scenario {i + 1} ({_label(sc)})" if many else "this scenario"
                raise ValueError(
                    f"wrt: '{name}' is given over time (tq.series) in {who}, so its "
                    "derivative is not defined here. Derivatives with respect to a series' "
                    "values are not supported yet; leave it out of wrt, or give it as one "
                    "number."
                )


def _resolve(cm, wrt, regimen) -> tuple[tuple[str, ...], list[tuple]]:
    """The names in ``wrt``, expanded (``"k"`` -> ``"k[S]"``, ``"k[R]"``), and where each
    goes: ``("theta", i)``, ``("dose", j, "amount"|"time")`` or ``("infusion", j, what)``."""
    if isinstance(wrt, str):
        wrt = [wrt]
    wrt = list(wrt)
    if not wrt:
        raise ValueError("wrt= names at least one parameter or regimen number.")
    entries = _entries(cm)
    boluses = regimen.boluses if regimen is not None else ()
    infusions = regimen.infusions if regimen is not None else ()
    names, where = [], []
    for w in wrt:
        if not isinstance(w, str):
            raise TypeError(f"wrt= takes names (text), not {w!r}.")
        text = " ".join(w.split())
        if text in cm.params.index and cm.params.over[text] is not None:
            for lab in cm.params.labels[text]:
                lab = lab if isinstance(lab, str) else ", ".join(lab)
                names.append(f"{text}[{lab}]")
                where.append(("theta", entries[f"{text}[{lab}]"]))
            continue
        key = re.sub(r"\[\s*", "[", re.sub(r"\s*\]", "]", re.sub(r"\s*,\s*", ", ", text)))
        if key in entries:
            names.append(key)
            where.append(("theta", entries[key]))
            continue
        m_d, m_i = _DOSE.fullmatch(text), _INFUSION.fullmatch(text)
        if m_d or m_i:
            if regimen is None:
                raise ValueError(
                    f"wrt: '{w}' is a number of the regimen, and this scenario uses the "
                    "model's own doses. Give the doses as a regimen in the scenario (tq.bolus, "
                    "tq.infusion), or differentiate the parameters the model's doses use."
                )
            k = int((m_d or m_i).group(1))
            have, what = (boluses, "dose") if m_d else (infusions, "infusion")
            if not 1 <= k <= len(have):
                raise ValueError(
                    f"wrt: '{w}': the regimen has {len(have)} {what}(s) (counted from 1, in "
                    "time order; print(scenario.regimen) lists them)."
                )
            names.append(f"{what} {k} {(m_d or m_i).group(2)}")
            where.append((what, k - 1, (m_d or m_i).group(2)))
            continue
        raise ValueError(_unknown(w, cm, entries, boluses, infusions))
    if len(set(names)) != len(names):
        raise ValueError(f"wrt: a name is given twice: {names}.")
    for j in {x[1] for x in where if x[0] == "infusion"}:
        whats = {x[2] for x in where if x[0] == "infusion" and x[1] == j}
        f = infusions[j]
        if f.model is not None and whats & {"rate", "duration"}:
            raise ValueError(
                f"wrt: infusion {j + 1}: its {f.model} is set by the model, so its rate and "
                "duration follow from the model's parameters; differentiate those, or the "
                "infusion's amount or start."
            )
        if {"rate", "amount"} <= whats:
            raise ValueError(
                f"wrt: infusion {j + 1}: give its rate or its amount, not both (with the "
                "duration held, one follows from the other)."
            )
    return tuple(names), where


def _unknown(w, cm, entries, boluses, infusions) -> str:
    structural = {
        **{a.name: "an axis (its grid is structural)" for a in cm.ir.axes},
        **{f.name: "a field" for f in cm.ir.fields},
        **{c.name: "a compartment" for c in cm.ir.compartments},
        **{d.name: "a formula (differentiate the parameters it uses)" for d in cm.ir.definitions},
        **{o.name: "an observable" for o in cm.ir.observables},
    }
    valid = [*cm.params.index, *entries]
    valid += [f"dose {k + 1} {q}" for k in range(len(boluses)) for q in ("amount", "time")]
    valid += [
        f"infusion {k + 1} {q}"
        for k in range(len(infusions))
        for q in ("rate", "amount", "duration", "start")
    ]
    hint = [v for v in valid if v.lower() == w.lower()] or difflib.get_close_matches(w, valid, n=3)
    extra = f" Did you mean {', '.join(repr(h) for h in hint)}?" if hint else ""
    if w in structural:
        return f"wrt: '{w}' is {structural[w]}, not something to differentiate.{extra}"
    return (
        f"wrt: '{w}' is not a parameter or a number of the regimen.{extra} Parameters: "
        f"{list(cm.params.index)}; doses: 'dose 1 amount', 'dose 1 time', …; infusions: "
        "'infusion 1 rate' (amount, duration, start)."
    )


def _x0(run, where, regimen) -> np.ndarray:
    out = []
    for w in where:
        if w[0] == "theta":
            out.append(run.th[w[1]])
        elif w[0] == "dose":
            b = regimen.boluses[w[1]]
            out.append(b.amount if w[2] == "amount" else b.time)
        else:
            f = regimen.infusions[w[1]]
            values = {"rate": f.rate, "amount": f.amount, "duration": f.duration, "start": f.start}
            out.append(values[w[2]])
    return np.asarray(out, dtype=np.float64)


def _tolerances(data, rtol, atol, max_steps=None) -> dict:
    """``data`` with the tolerances and step limit of one call (None: the simulator's). They
    are inputs of the compiled program, so a new value reruns it without a new compile.
    ``rtol`` is one positive number; ``atol`` one, or one per state; ``max_steps`` one
    positive whole number. With ``derivatives="reverse"`` the record's room was sized at the
    simulator's tolerances: a much tighter ``rtol`` can need more steps than it holds, and
    that run gives NaN with the status "record full"."""
    if rtol is None and atol is None and max_steps is None:
        return data
    data = dict(data)
    if max_steps is not None:
        m = jnp.asarray(max_steps)
        try:
            ok = bool(jnp.all(m >= 1)) and float(jnp.max(m)) == float(jnp.round(jnp.max(m)))
        except jax.errors.ConcretizationTypeError:  # a traced value (inside jit): not checked
            ok = True
        if not ok:
            raise ValueError(f"max_steps must be a whole number of at least 1, got {max_steps!r}.")
        data["max_steps"] = jnp.broadcast_to(m.astype(data["max_steps"].dtype),
                                             data["max_steps"].shape)  # fmt: skip
    if rtol is not None:
        r = _positive(rtol, "rtol")
        data["rtol"] = jnp.broadcast_to(r, data["rtol"].shape)
    if atol is not None:
        a = _positive(atol, "atol")
        n = data["atol"].shape[-1]
        if a.ndim > 1 or a.size not in (1, n):
            raise ValueError(f"atol must be a positive number or {n} positive numbers (one per "
                             "state).")  # fmt: skip
        data["atol"] = jnp.broadcast_to(a, data["atol"].shape)
    return data


def _positive(v, what: str) -> jax.Array:
    a = jnp.asarray(v, dtype=jnp.float64)
    try:
        ok = bool(jnp.all(a > 0) & jnp.all(jnp.isfinite(a)))
    except jax.errors.ConcretizationTypeError:  # a traced value (inside jit): not checked
        return a
    if not ok:
        raise ValueError(f"{what} must be positive and finite, got {v!r}.")
    return a


_SER = ("ser_t", "ser_v", "ser_n", "ser_idx", "ser_kind", "ser_line")  # parameters given over time


def _with_series(args, t_out):
    """The parameters given over time at each output time: ``(theta entries, values (T,
    series))``, or None."""
    if "ser_t" not in args:
        return None
    at = jb.series_at(args["ser_t"], args["ser_v"], args["ser_n"], args["ser_kind"], t_out)
    return args["ser_idx"], at.T


def _data(run, where, regimen) -> dict:
    """Everything the program needs that is not structure: the base inputs, and where each
    entry of x goes (index arrays, so scenarios of one shape share the build)."""
    a = run.args

    # a regimen's dose into a field fills several slots (one per cell, each with its share
    # of the amount or rate); an entry of x goes to every slot of its dose
    event = {"dose": run.b_event, "infusion": run.i_event}
    share = {"dose": run.b_share, "infusion": run.i_share}

    def pick(kind, what=None, scaled=False):
        rows = []
        for i, w in enumerate(where):
            if w[0] != kind or (what is not None and w[2] != what):
                continue
            if kind == "theta":
                rows.append((i, w[1], 1.0))
                continue
            for slot in np.flatnonzero(event[kind] == w[1]):
                rows.append((i, int(slot), float(share[kind][slot]) if scaled else 1.0))
        return (
            jnp.asarray(np.array([r[0] for r in rows], dtype=np.int64)),
            jnp.asarray(np.array([r[1] for r in rows], dtype=np.int64)),
            jnp.asarray(np.array([r[2] for r in rows], dtype=np.float64)),
        )

    M = a["i_start"].shape[0]
    n_slots = len(run.i_event) if run.i_event is not None else 0
    dur = np.zeros(M)
    by_amount = np.zeros(M, dtype=bool)
    for slot in range(n_slots):  # (as run: a duration set by the model at its values)
        dur[slot] = run.infusions[slot][1] - run.infusions[slot][0]
    for w in where:
        if w[0] == "infusion" and w[2] == "amount":
            by_amount[:n_slots][run.i_event == w[1]] = True
    rng, k = np.random.default_rng(20261025), len(where)  # the same direction every time
    return {
        "theta": a["theta"],
        "t0": jnp.asarray(a["t0"], dtype=jnp.float64),
        "t1": jnp.asarray(a["t1"], dtype=jnp.float64),
        "t_out": a["t_out"],
        # outputs read before the doses at their time (at_dose, tq.before)
        "before": a.get("before", jnp.zeros(a["t_out"].shape[0], dtype=bool)),
        "b_time": a["b_time"],
        "b_index": a["b_index"],
        "b_amount": a["b_amount"] if a["b_amount"] is not None else jnp.zeros(0),
        "i_start": a["i_start"],
        "i_dur": jnp.asarray(dur),
        "i_index": a["i_index"],
        "i_rate": a["i_rate"],
        "i_by_amount": jnp.asarray(by_amount),
        "sw_capacity": a["sw_capacity"],
        # a given starting state (a pre-run's end; NaN: the model's): fixed, not in x
        "y_start": a.get("y_start", jnp.full(run.n, jnp.nan)),
        "rtol": jnp.asarray(a["rtol"], dtype=jnp.float64),
        "atol": a["atol"],
        "max_step": jnp.asarray(a["max_step"], dtype=jnp.float64),
        "max_steps": a["max_steps"],
        "x_theta": pick("theta"),
        "x_dose_amount": pick("dose", "amount", scaled=True),
        "x_dose_time": pick("dose", "time"),
        "x_inf_rate": pick("infusion", "rate", scaled=True),
        "x_inf_amount": pick("infusion", "amount", scaled=True),
        "x_inf_duration": pick("infusion", "duration"),
        "x_inf_start": pick("infusion", "start"),
        # the direction that steers the steps (module docstring): fixed signs and weights
        "steer": jnp.asarray(rng.choice([-1.0, 1.0], k) * rng.uniform(0.5, 1.5, k)),
        **{key: a[key] for key in _SER if key in a},
        **{key: a[key] for key in _MODEL_RATES if key in a},
    }


def _inputs(x, data, model_doses):
    """The program's inputs at ``x``, and the direction (``dot=``) that steers its steps."""

    def scatter(x):
        put = lambda base, idx: (  # noqa: E731
            base.at[idx[1]].set(x[idx[0]] * idx[2], mode="drop") if idx[0].shape[0] else base
        )
        theta = put(data["theta"], data["x_theta"])
        b_time = put(data["b_time"], data["x_dose_time"])
        b_amount = put(data["b_amount"], data["x_dose_amount"])
        start = put(data["i_start"], data["x_inf_start"])
        dur = put(data["i_dur"], data["x_inf_duration"])
        rate = put(data["i_rate"], data["x_inf_rate"])
        amount = put(data["i_rate"] * data["i_dur"], data["x_inf_amount"])
        by_amount = data["i_by_amount"]
        rate = jnp.where(by_amount, amount / jnp.where(by_amount, dur, 1.0), rate)
        stop = jnp.where(jnp.isfinite(data["i_start"]), start + dur, jnp.inf)
        return {
            "theta": theta,
            "b_time": b_time,
            "b_amount": b_amount,
            "i_start": start,
            "i_stop": stop,
            "i_rate": rate,
        }

    x_sg = jax.lax.stop_gradient(x)
    v = data["steer"] * jnp.where(x_sg != 0, jnp.abs(x_sg), 1.0)
    _, dot = jax.jvp(scatter, (x_sg,), (v,))
    moved = scatter(x)  # with x's derivatives, for the replay
    dot = {k: jnp.where(jnp.isfinite(d), d, 0.0) for k, d in dot.items()}
    if model_doses:
        dot["b_amount"] = None
    args = {
        "theta": moved["theta"],
        "t0": data["t0"],
        "t1": data["t1"],
        "t_out": data["t_out"],
        "before": data["before"],
        "b_time": moved["b_time"],
        "b_index": data["b_index"],
        "b_amount": None if model_doses else moved["b_amount"],
        "i_start": moved["i_start"],
        "i_stop": moved["i_stop"],
        "i_index": data["i_index"],
        "i_rate": moved["i_rate"],
        "sw_capacity": data["sw_capacity"],
        "y_start": data["y_start"],
        "rtol": data["rtol"],
        "atol": data["atol"],
        "max_step": data["max_step"],
        "max_steps": data["max_steps"],
        **{key: data[key] for key in _SER if key in data},
        **{key: data[key] for key in _MODEL_RATES if key in data},
    }
    return args, dot


# ----------------------------------------------------------------------------- program


def _function_program(cm, model_doses: bool, capacity: int, outputs):
    """``impl(x, data) -> ({output: (T, ...)}, status, most steps in one segment)``, jitted
    once per model structure and these options (shared by every scenario of the same
    shape)."""
    key = ("jax_function", model_doses, capacity, tuple(outputs), jb.tier(cm))
    if key in cm._lazy:
        return cm._lazy[key]
    run_program = jb._program(
        cm, ledger=False, model_doses=model_doses, record=capacity, steer=True
    )
    replay_program = jax_replay._replay_program(cm, model_doses)
    outputs_of = _outputs_of(cm, outputs)

    def impl(x, data):
        args, dot = _inputs(x, data, model_doses)
        theta, b_time = args["theta"], args["b_time"]
        start, stop, rate = args["i_start"], args["i_stop"], args["i_rate"]
        # 1. the run at x, its steps chosen by the solver for the solution and for its
        # derivative along ``dot`` (no derivative through the choice)
        out = run_program(**jax.tree.map(jax.lax.stop_gradient, args), dot=dot)
        full = (out["n_steps"] > capacity) | (out["segments"] > capacity)
        status = jnp.where(out["status"] != OK, out["status"], jnp.where(full, RECORD_FULL, OK))
        # 2. its replay, whose arithmetic carries the derivatives
        ys, th_rows = replay_program(
            theta,
            out["steps"],
            out["segs"],
            out["out_step"],
            out["n_steps"],
            args["t0"],
            args["t1"],
            args["t_out"],
            b_time,
            args["b_index"],
            args["b_amount"],
            start,
            stop,
            args["i_index"],
            rate,
            args["sw_capacity"],
            args["y_start"],
            before=args["before"],
            **{key: args[key] for key in _SER if key in args},
            **{key: args[key] for key in _MODEL_RATES if key in args},
        )
        # NaN values and NaN derivatives (the second term: a run that failed before its
        # first step replays nothing, so its outputs would not depend on x at all)
        bad = jnp.where(status == OK, 0.0, jnp.nan)
        ys = ys * jnp.where(status == OK, 1.0, jnp.nan) + bad * jnp.sum(x)
        over = _with_series(args, data["t_out"])
        return outputs_of(theta, ys, data["t_out"], th_rows, over), status, out["most_steps"]

    jitted = jax.jit(impl)
    cm._lazy[key] = jitted
    return jitted


_FORWARD_SECOND = (
    "This function takes its derivatives forward (derivatives='forward', or 'auto' with few "
    "inputs): its gradient can be differentiated "
    "forward (jax.hessian, or jax.jacfwd(jax.grad(f))) but not in reverse "
    "(jax.jacrev(jax.grad(f))). Use one of those, or make it with derivatives='reverse'."
)
_SPARSE_SECOND = (
    "Second derivatives of a large model (solved with sparse linear algebra) need "
    "derivatives='reverse': in forward mode its sparse linear solves cannot be differentiated "
    "again. Make the function with sim.function(..., derivatives='reverse')."
)
_REGIMEN = ("theta", "b_time", "b_amount", "i_start", "i_stop", "i_rate")


def _sens_program(cm, model_doses: bool, outputs, p: int):
    """``impl(x, data) -> ({output: (T, ...)}, status, most steps in one segment)`` with
    forward sensitivities: one run
    carries the derivative of the solution along each entry of ``x`` (``jax_backend._program``,
    ``forward``), and ``jax.jvp``/``jax.grad`` read them (a linear map of the tangent, so
    reverse mode transposes it): no record and no replay. Jitted once per model structure,
    these options and the number of entries of ``x``."""
    key = ("jax_sens_function", model_doses, tuple(outputs), p, jb.tier(cm))
    if key in cm._lazy:
        return cm._lazy[key]
    run_program = jb._program(cm, ledger=False, model_doses=model_doses, forward=p)
    outputs_of = _outputs_of(cm, outputs)
    n = cm.n_states

    def solve(x, data):
        def moved(x):
            args, _ = _inputs(x, data, model_doses)
            return {k: args[k] for k in _REGIMEN if args[k] is not None}

        args, _ = _inputs(x, data, model_doses)
        # each direction is one entry of x moved in proportion to its value (so the
        # derivatives are on one scale), divided back out below
        size = jnp.where(x != 0, jnp.abs(x), 1.0)
        dot = jax.vmap(lambda e: jax.jvp(moved, (x,), (e,))[1])(jnp.diag(size))
        dot = {k: jnp.where(jnp.isfinite(d), d, 0.0) for k, d in dot.items()}  # padding: inf
        out = run_program(**args, dot=dot)
        ys = out["ys"]
        S = ys[:, n:].reshape(ys.shape[0], p, n) / size[None, :, None]
        # padded output times (+inf, never written: NaN) are cut off by the caller; their
        # zero cotangents would still meet the NaNs in reverse mode (0 x NaN)
        real = jnp.isfinite(data["t_out"])
        S = jnp.where(real[:, None, None], S, 0.0)
        y = jnp.where(real[:, None], ys[:, :n], ys[0, :n])  # (and the outputs read from them)
        if "ths" in out:  # parameters events set, at each output, with their derivatives
            th = jnp.where(real[:, None], out["ths"], out["ths"][0])
            THD = out["thds"] / size[None, :, None]
            THD = jnp.where(real[:, None, None] & jnp.isfinite(THD), THD, 0.0)
        else:
            th, THD = jnp.zeros((ys.shape[0], 0)), jnp.zeros((ys.shape[0], p, 0))
        return y, S, th, THD, out["status"], out["most_steps"]

    @jax.custom_jvp
    def states(x, data):
        ys, _, th, _, status, most = solve(x, data)
        return ys, th, status, most

    @states.defjvp
    def states_jvp(primals, tangents):
        x, data = primals
        # a second derivative differentiates the sensitivity run: forward only (a while
        # loop), and not at all through events or the sparse tier's linear solves
        if cm.extinction_groups or cm.switch_events or cm.events:
            x = jax_order.refuse(x, jax_order.THROUGH_EVENTS)
        elif jb.tier(cm) == "sparse":
            x = jax_order.refuse(x, _SPARSE_SECOND)
        ys, S, th, THD, status, most = solve(x, data)
        S = jax_order.forward_only(S, _FORWARD_SECOND)
        dys = jnp.einsum("tpn,p->tn", S, tangents[0])
        dth = jnp.einsum("tpk,p->tk", THD, tangents[0])
        none = lambda a: np.zeros(a.shape, dtype=jax.dtypes.float0)  # noqa: E731 - counts
        return (ys, th, status, most), (dys, dth, none(status), none(most))

    def impl(x, data):
        ys, th, status, most = states(x, data)
        args, _ = _inputs(x, data, model_doses)  # theta with x's derivatives, for outputs
        bad = jnp.where(status == OK, 0.0, jnp.nan)
        ys = ys * jnp.where(status == OK, 1.0, jnp.nan) + bad * jnp.sum(x)
        th_rows = th if cm.assigned_params else None
        over = _with_series(args, data["t_out"])
        return outputs_of(args["theta"], ys, data["t_out"], th_rows, over), status, most

    jitted = jax.jit(impl)
    cm._lazy[key] = jitted
    return jitted


def _outputs_of(cm, outputs):
    """``outputs_of(theta, ys, t_out) -> {output: (T, ...)}``: the named outputs of a run's
    states at the output times."""
    geom = cm.geom
    out_slots = [i for i in (cm.plan.switch_slot,) if i is not None] + list(cm.floor_slots)
    out_slots += [i for pair in getattr(cm.plan, "series_slots", {}).values() for i in pair]
    frame = cm.plan.frame
    states = set(cm.layout.names)
    # the theta entries events set (their values over time: ``th_rows``)
    assigned = np.array(
        sorted({a[2] for e in cm.events for a in e.assign if a[0] == "param"}), dtype=np.int64
    )

    def outputs_of(theta, ys, t_out, th_rows=None, over=None):
        th_out = theta.at[jnp.asarray(out_slots, dtype=jnp.int64)].set(jnp.nan)
        if th_rows is not None and assigned.size:  # one theta per output time
            th_out = jnp.broadcast_to(th_out, (ys.shape[0], th_out.shape[0]))
            th_out = th_out.at[:, assigned].set(th_rows[:, assigned])
        if over is not None:  # parameters given over time, at each output time
            th_out = jnp.broadcast_to(th_out, (ys.shape[0], th_out.shape[-1]))
            th_out = th_out.at[:, over[0]].set(over[1])
        result = {}
        unpacked = jax.vmap(cm.layout.unpack)(ys)
        obs = None
        for name in outputs:
            if name in states:
                result[name] = unpacked[name]
                continue
            if obs is None:  # padded times (+inf) as the first: 0 x NaN in reverse mode
                t_safe = jnp.where(jnp.isfinite(t_out), t_out, t_out[0])
                if th_out.ndim == 2:
                    obs = jax.vmap(lambda t, y, th: cm._obs_impl(t, y, th, geom))(
                        t_safe, ys, th_out
                    )
                else:
                    obs = jax.vmap(lambda t, y: cm._obs_impl(t, y, th_out, geom))(t_safe, ys)
            v = obs[name]
            keep = [a for a, k in zip(frame.axes, v.shape[1:], strict=True) if k > 1]
            result[name] = v.reshape((v.shape[0], *(frame.sizes[a] for a in keep)))
        return result

    return outputs_of


@jax.custom_jvp
def _no_derivatives(x):
    """``x``; differentiating through it raises (a function made with derivatives=False)."""
    return x


@_no_derivatives.defjvp
def _no_derivatives_jvp(primals, tangents):
    raise ValueError(
        "This function was made with derivatives=False (no record of its runs, so no "
        "derivatives): make it with sim.function(scenario, wrt=[...]) to differentiate it."
    )


def _forward_program(cm, model_doses: bool, outputs):
    """``impl(x, data) -> ({output: (T, ...)}, status, most steps)`` without derivatives: the
    solve alone (no steering, no record, no replay), jitted once per model structure and
    these options."""
    key = ("jax_forward_function", model_doses, tuple(outputs), jb.tier(cm))
    if key in cm._lazy:
        return cm._lazy[key]
    run_program = jb._program(cm, ledger=False, model_doses=model_doses)
    outputs_of = _outputs_of(cm, outputs)

    def impl(x, data):
        args, _ = _inputs(_no_derivatives(x), data, model_doses)
        out = run_program(**args)
        status = out["status"]
        ys = out["ys"] * jnp.where(status == OK, 1.0, jnp.nan)
        th_rows = out.get("ths")  # parameters events set, at each output time
        over = _with_series(args, data["t_out"])
        most = out["most_steps"]
        return outputs_of(args["theta"], ys, data["t_out"], th_rows, over), status, most

    jitted = jax.jit(impl)
    cm._lazy[key] = jitted
    return jitted


def _formula_program(cm, model_doses: bool, outputs, derivatives: bool):
    """``impl(x, data) -> ({output: (T, ...)}, status, 0)`` for a model with no states (its
    outputs are formulas of t): the formulas at the output times, no solver."""
    key = ("formula_function", model_doses, tuple(outputs), derivatives)
    if key in cm._lazy:
        return cm._lazy[key]
    outputs_of = _outputs_of(cm, outputs)

    def impl(x, data):
        args, _ = _inputs(x if derivatives else _no_derivatives(x), data, model_doses)
        t_out = data["t_out"]
        ys = jnp.zeros((t_out.shape[0], 0))
        over = _with_series(args, t_out)
        return outputs_of(args["theta"], ys, t_out, None, over), jnp.asarray(OK), jnp.asarray(0)

    jitted = jax.jit(impl)
    cm._lazy[key] = jitted
    return jitted


def function(
    sim,
    scenario=None,
    *,
    wrt,
    derivatives="auto",
    record_room=None,
    batch=None,
    check=True,
    backend="jax",
) -> Function | FunctionBatch:
    """See ``function``."""
    from tenqsp import steady_function as sf

    _refuse_series_wrt(scenario, wrt)
    if isinstance(scenario, list | tuple):
        scenario = _model_doses_as_regimens(sim, list(scenario), wrt)
    else:
        from tenqsp.simulate import Scenario

        one = scenario if scenario is not None else Scenario()
        if isinstance(one, Scenario):
            got = _model_doses_as_regimens(sim, [one], wrt)[0]
            scenario = scenario if got is one else got
    scenarios = list(scenario) if isinstance(scenario, list | tuple) else [scenario]
    if sf.has_cuts([s for s in scenarios if hasattr(s, "regimen")]):
        # resets or steady-state doses: the run in pieces
        if isinstance(scenario, list | tuple):
            return sf.PiecedFunctionBatch(
                sim, scenario, wrt=wrt, derivatives=derivatives, record_room=record_room,
                batch="vmap" if batch is None else batch, check=check, backend=backend,
            )  # fmt: skip
        if backend != "jax":
            raise ValueError("backend='native' is for a list of scenarios (sim.function([...])).")
        if batch is not None:
            raise ValueError("batch= is for a list of scenarios (sim.function([sc1, sc2, ...])).")
        return sf.PiecedFunction(sim, scenario, wrt=wrt, derivatives=derivatives,
                                 record_room=record_room)  # fmt: skip
    if isinstance(scenario, list | tuple):
        return FunctionBatch(
            sim, scenario, wrt=wrt, derivatives=derivatives, record_room=record_room,
            batch="vmap" if batch is None else batch, check=check, backend=backend,
        )  # fmt: skip
    if backend != "jax":
        raise ValueError("backend='native' is for a list of scenarios (sim.function([...])).")
    if batch is not None:
        raise ValueError("batch= is for a list of scenarios (sim.function([sc1, sc2, ...])).")
    if check is not True:
        raise ValueError("check= is for a list of scenarios (sim.function([sc1, sc2, ...])).")
    return Function(sim, scenario, wrt=wrt, derivatives=derivatives, record_room=record_room)


def _model_doses_as_regimens(sim, scenarios, wrt):
    """Scenarios that use the model's own doses, in a model whose doses include an infusion,
    a dose at steady state or a reset: those doses as a regimen at the scenario's values
    (``CompiledModel.model_regimen``). Their amounts are then numbers, so a parameter in
    ``wrt`` that a dose amount uses is refused (the amount would not follow it)."""
    from tenqsp.series import split as series_split
    from tenqsp.simulate import Scenario, _ModelDoses

    todo = [
        i for i, sc in enumerate(scenarios)
        if isinstance(sc, Scenario) and isinstance(sc.regimen, _ModelDoses)
    ]  # fmt: skip
    ir = sim.model.to_ir()
    rich = bool(ir.resets) or any(d.duration is not None or d.steady is not None for d in ir.doses)
    if not todo or not rich:
        return scenarios
    cm = _setup(sim, scenarios)
    if not cm.doses_as_regimen:  # pragma: no cover - the same test as above
        return scenarios
    names = [wrt] if isinstance(wrt, str) else list(wrt)
    base = {re.split(r"\s*\[", str(w).strip())[0] for w in names}
    for target, _, _, e, _, _ in cm.dose_parts:
        used = {x.name for x in cm._expand(e).free_symbols} & base
        if used:
            raise ValueError(
                f"wrt: '{sorted(used)[0]}' sets an amount of the model's doses into "
                f"'{target}'. In a model whose doses include an infusion, a dose at steady "
                "state or a reset, those doses are given as a regimen, amounts as numbers at "
                "the scenario's values, so the amount would not follow it. Give the doses as "
                "a regimen in the scenario and use 'dose 1 amount' (…) instead."
            )
    out = list(scenarios)
    for i in todo:
        sc = scenarios[i]
        t0 = 0.0 if sc.start is None else float(sc.start)
        plain, _ = series_split(cm, sc.params or None, t0)
        out[i] = sc.replace(regimen=cm.model_regimen(cm.theta(plain)))
    return out


def sensitivity(sim, scenario=None, *, wrt, relative: bool = False) -> Sensitivity:
    """See ``sensitivity``."""
    if not isinstance(relative, bool):
        raise TypeError("relative= is True or False.")
    return Sensitivity(function(sim, scenario, wrt=wrt), relative=relative)
