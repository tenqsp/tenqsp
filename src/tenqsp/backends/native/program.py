# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The native backend's program for ``sim.function`` (ADR 0011).

What stays in JAX: laying a scenario's inputs out from ``x`` (``gradients._inputs``), the
model's doses, lag and bioavailability, the initial state, and their derivatives along each
entry of ``x``, and the outputs read from the states (``gradients._outputs_of``): small
programs, quick to trace. What runs natively: the solve with its forward sensitivities
(``bdf_template``), reached by ``jax.pure_callback`` inside a ``jax.custom_jvp`` whose
tangent is the sensitivities times the tangent of ``x`` (a linear map, so reverse mode
transposes it). Under ``jax.vmap`` (a batch of scenarios) the callback gets the whole batch
(``vmap_method="broadcast_all"``) and solves it in slices, one native call per slice, on
as many threads as the process has cores.

Each model structure gets one module, written to the cache directory (``cache_dir``): its
kernels (``rhs``, ``jac``, ``sens``, translated from its JAX right-hand side) in front of the
solver's source, so that numba caches the compiled solver on disk; a second fit of the same
model loads it instead of compiling (the first compile takes seconds to tens of seconds).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tenqsp.backends.native.translate import NotTranslatable, source

__all__ = [
    "available",
    "cache_dir",
    "native_run",
    "native_sens_program",
    "native_steady",
    "unsupported",
]

_TEMPLATE = Path(__file__).with_name("bdf_template.py")
_LOCK = threading.Lock()
_MODULES: dict[str, object] = {}
VERSION = 2  # of the generated modules (2: numpy's error model, inf and NaN as in JAX)


def cache_dir() -> Path:
    """Where the generated modules (and numba's compiled code beside them) are kept:
    ``TENQSP_NATIVE_CACHE``, or ``~/.cache/tenqsp/native``; owner-only permissions (numba
    runs what it finds there)."""
    d = Path(os.environ.get("TENQSP_NATIVE_CACHE") or Path.home() / ".cache" / "tenqsp" / "native")
    d.mkdir(parents=True, exist_ok=True)
    try:
        d.chmod(0o700)
    except OSError:  # pragma: no cover - a directory the user set up otherwise
        pass
    return d


def available() -> bool:
    """Whether numba can be imported."""
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True


def unsupported(cm, derivatives) -> str | None:
    """Why the native backend cannot run this model (None: it can)."""
    from tenqsp.backends import jax_backend as jb

    if not available():
        return 'numba is not installed (pip install "tenqsp[native]")'
    if derivatives == "reverse":
        return "reverse derivatives (the native backend carries forward sensitivities)"
    if cm.events:
        return "the model has events (when …: blocks)"
    if cm.extinction_groups or cm.switch_events:
        return "the model has events (an extinction threshold or a condition on its state)"
    if cm.floor_slots:
        return "the model has noise floors"
    if jb.tier(cm) == "sparse":
        return f"the model has {cm.n_states} states (the native backend is dense)"
    if cm.n_states == 0:
        return "the model has no states"
    return None


def _key(cm, p: int) -> str:
    """The module's name: the model's structure (``ModelIR.structure_hash``: parameter
    values are inputs of the kernels, not part of them), the number of directions, and the
    sources of the solver and of the translator (a change of either is a new module)."""
    from tenqsp.backends.native import translate

    blob = hashlib.sha256()
    blob.update(f"tenqsp native {VERSION} {p} {cm.n_states} {cm.n_theta}\n".encode())
    blob.update(cm.ir.structure_hash().encode())
    blob.update(_TEMPLATE.read_bytes())
    blob.update(Path(translate.__file__).read_bytes())
    blob.update(Path(__file__).read_bytes())  # writes the module (its decorators)
    blob.update(jax.__version__.encode())
    return blob.hexdigest()[:24]


def _module(cm, p: int):
    """The compiled module of this model's kernels and the solver, for ``p`` directions:
    loaded from the cache directory when written before (no translation), else written."""
    key = _key(cm, p)
    with _LOCK:
        if key in _MODULES:
            return _MODULES[key]
        d = cache_dir()
        path = d / f"tq_{key}.py"
        data = d / f"tq_{key}.npz"
        if not (path.exists() and data.exists()):
            _write(cm, p, path, data)
        name = f"tenqsp_native_{key}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        # registered first: numba's disk cache imports a cached function's module by name
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MODULES[key] = mod
        return mod


def _write(cm, p: int, path: Path, data: Path) -> None:
    """Translate the model's kernels and write them with the solver to ``path`` (their
    constants to ``data``)."""
    n, nth = cm.n_states, cm.n_theta
    geom = cm.geom
    # example inputs: only their shapes matter (what depends on them is not folded)
    z = jnp.ones(n, dtype=jnp.float64)
    th = jnp.ones(nth, dtype=jnp.float64)
    S = jnp.zeros((p, n))
    TD = jnp.zeros((p, nth))

    def rhs(t, y, theta, g):
        return cm._rhs_impl(t, y, theta, g)

    def jac(t, y, theta, g):
        return jax.jacfwd(cm._rhs_impl, argnums=1)(t, y, theta, g)

    def sens(t, y, theta, Sd, Td, g):
        def along(s_, td_):
            return jax.jvp(lambda yy, tt: cm._rhs_impl(t, yy, tt, g), (y, theta), (s_, td_))[1]

        return jax.vmap(along)(Sd, Td)

    parts, consts = [], {}
    for name, fn, ex, static in (
        ("rhs", rhs, (0.0, z, th, geom), (3,)),
        ("jac", jac, (0.0, z, th, geom), (3,)),
        ("sens", sens, (0.0, z, th, S, TD, geom), (5,)),
    ):
        src, cs = source(fn, *ex, static=static, name=name, prefix=f"{name.upper()}_C")
        parts.append('@njit(cache=True, error_model="numpy")\n' + src)
        consts.update(cs)
    np.savez(data, **consts)
    head = (
        "# Generated by TenQSP's native backend (ADR 0011): a model's kernels and the\n"
        "# solver. Do not edit: the file name is a hash of the model's structure.\n"
        "import numpy as np\nfrom numba import njit\n"
        f"_DATA = np.load({str(data)!r})\n"
        + "".join(f"{k} = _DATA[{k!r}]\n" for k in sorted(consts))
    )
    tmp = path.with_suffix(".tmp")
    # UTF-8 as Python reads source: the cache path in the file may hold any character
    text = head + "\n\n" + "\n\n\n".join(parts) + "\n\n\n" + _TEMPLATE.read_text("utf-8")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def native_sens_program(cm, model_doses: bool, outputs, p: int):
    """``impl(x, data) -> ({output: (T, ...)}, status, most steps in one segment)`` for one
    scenario, as ``gradients._sens_program`` (or ``_forward_program`` with ``p = 0``), solved
    natively; ``jax.vmap`` of it runs a batch in one native call."""
    from tenqsp import gradients as gr
    from tenqsp.backends import jax_backend as jb

    key = ("native_sens_function", model_doses, tuple(outputs), p)
    if key in cm._lazy:
        return cm._lazy[key]
    try:
        mod = _module(cm, max(p, 1))
    except NotTranslatable as e:
        raise NotImplementedError(f"the native backend cannot translate this model: {e}") from e
    outputs_of = gr._outputs_of(cm, outputs)
    n = cm.n_states
    geom = cm.geom
    slot = cm.plan.switch_slot  # conditions on time: their switch times are boundaries
    P = p  # the directions the solve carries: none without derivatives (it skips them)

    def prepared(x, data):
        """The solver's inputs at ``x`` and their derivatives along each entry of ``x``
        (scaled by its size, as the JAX program; divided back out after the solve)."""
        args, _ = gr._inputs(x, data, model_doses)

        def moved(x_):
            a, _ = gr._inputs(x_, data, model_doses)
            return {k: a[k] for k in gr._REGIMEN if a[k] is not None}

        def inputs(theta, b_time, b_amount, i_start, i_stop, i_rate):
            if slot is None:
                sw, over = jnp.full((1,), jnp.inf), jnp.bool_(False)
            else:  # they move with theta
                cap = args["sw_capacity"].shape[0]
                sw, over = cm.switch_times_jax(theta, args["t0"], args["t1"], cap, overflow=True)
            measure = cm._measure_impl(theta, geom)
            if model_doses:
                k = b_time.shape[0]
                amounts = cm._dose_impl(theta, geom)
                b_amount = jnp.zeros(k).at[: amounts.shape[0]].set(amounts)
            b_time, i_start, i_stop, rise, i_rise, bad = jb.arrive(
                cm, theta, geom, measure, b_time, args["b_index"], b_amount, i_start, i_stop,
                args["i_index"], i_rate,
            )  # fmt: skip
            y0 = cm._y0_impl(theta, geom)
            if args.get("y_start") is not None:
                y0 = jnp.where(jnp.isnan(args["y_start"]), y0, args["y_start"])
            return (theta, b_time, i_start, i_stop, rise, i_rise, y0, sw), (bad, over)

        b_amount = args["b_amount"] if args["b_amount"] is not None else jnp.zeros_like(
            args["b_time"])  # fmt: skip
        primals = (args["theta"], args["b_time"], b_amount, args["i_start"], args["i_stop"],
                   args["i_rate"])  # fmt: skip
        size = jnp.where(x != 0, jnp.abs(x), 1.0)
        if p:
            dot = jax.vmap(lambda e: jax.jvp(moved, (x,), (e,))[1])(jnp.diag(size))
            dot = {k: jnp.where(jnp.isfinite(d), d, 0.0) for k, d in dot.items()}
            names_in = ("theta", "b_time", "b_amount", "i_start", "i_stop", "i_rate")
            tang = tuple(
                jnp.zeros((p,) + v.shape) if dot.get(k) is None else dot[k]
                for k, v in zip(names_in, primals, strict=True)
            )
            got, dgot, bad = jax.vmap(
                lambda tg: jax.jvp(inputs, primals, tg, has_aux=True), out_axes=(None, 0, None)
            )(tang)
            dgot = tuple(jnp.where(jnp.isfinite(d), d, 0.0) for d in dgot)
            if slot is not None:  # set per segment by the solver: not moved here
                dgot = (dgot[0].at[:, slot].set(0.0),) + dgot[1:]
        else:
            got, bad = inputs(*primals)
            dgot = tuple(jnp.zeros((0,) + v.shape) for v in got)
        return args, got, dgot, bad, size

    def solve(x, data):
        args, got, dgot, (bad, over), size = prepared(x, data)
        theta, b_time, i_start, i_stop, rise, i_rise, y0, sw = got
        dth, db, dis, dist, drise, dirise, dy0, dsw = dgot
        T = args["t_out"].shape[0]
        ins = (
            theta, dth, y0, dy0, b_time, db, args["b_index"], rise, drise, i_start, dis,
            i_stop, dist, args["i_index"], i_rise, dirise, args["t0"], args["t1"],
            args["t_out"], args["rtol"], args["atol"][:n], args["max_step"], args["max_steps"],
            sw, dsw, jnp.asarray(-1 if slot is None else slot), args["before"],
        )  # fmt: skip
        ins = tuple(jnp.asarray(a) for a in ins)
        layout = tuple(a.shape for a in ins)  # unpacked by _host
        packed = (  # two buffers, not 23 arrays: each array a callback takes costs ~30 us
            jnp.concatenate([a.astype(jnp.float64).ravel() for k, a in enumerate(ins)
                             if k not in _INTS]),
            jnp.concatenate([a.astype(jnp.int64).ravel() for k, a in enumerate(ins) if k in _INTS]),
        )  # fmt: skip
        shapes = (
            jax.ShapeDtypeStruct((T, n), jnp.float64),
            jax.ShapeDtypeStruct((T, P, n), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        )
        ys, S, status, most = jax.pure_callback(
            _host(mod, layout), shapes, *packed, vmap_method="broadcast_all"
        )
        status = jnp.where(bad, jb.BAD_ARRIVAL, jnp.where(over, jb.SWITCH_CAPACITY, status))
        real = jnp.isfinite(data["t_out"])
        S = S / size[None, :, None] if p else S
        S = jnp.where(real[:, None, None], S, 0.0)
        ys = jnp.where(real[:, None], ys, ys[0])
        return ys, S, status, most

    @jax.custom_jvp
    def states(x, data):
        ys, _, status, most = solve(x, data)
        return ys, status, most

    @states.defjvp
    def states_jvp(primals, tangents):
        x, data = primals
        ys, S, status, most = solve(x, data)
        dys = jnp.einsum("tpn,p->tn", S, tangents[0])
        none = lambda a: np.zeros(a.shape, dtype=jax.dtypes.float0)  # noqa: E731 - counts
        return (ys, status, most), (dys, none(status), none(most))

    def impl(x, data):
        ys, status, most = states(x, data)
        args, _ = gr._inputs(x, data, model_doses)  # theta with x's derivatives, for outputs
        ok = status == jb.OK
        ys = ys * jnp.where(ok, 1.0, jnp.nan) + jnp.where(ok, 0.0, jnp.nan) * jnp.sum(x)
        return outputs_of(args["theta"], ys, data["t_out"]), status, most

    cm._lazy[key] = impl
    return impl


_POOL = None
SLICES = 4  # slices of a batch per thread: the threads finish together


def _pool():
    """The threads that run a batch's slices (``run_many`` releases the GIL), one per core the
    process may use; a numba ``prange`` loop did the same but added seconds to every model's
    first compile."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=_workers(), thread_name_prefix="tenqsp-native")
    return _POOL


# the inputs of ``run_one`` (theta, its derivatives, y0, ..., max_steps) that are integers
_INTS = (6, 13, 22, 25, 26, 27, 28)  # b_index, i_index, max_steps, sw_slot, before; (steady:)
# enabled, max_cycles
_ENABLED = 27


def _unpack(layout, fbuf, ibuf):
    """The inputs of one batch, from the float and integer buffers (``layout``: each input's
    shape for one scenario, in ``run_one``'s order): (batch axes, scenarios U, the inputs
    with a leading axis of U)."""
    sizes = [int(np.prod(s)) for s in layout]
    fbuf, ibuf = np.asarray(fbuf), np.asarray(ibuf)
    batch = fbuf.shape[:-1]
    U = int(np.prod(batch)) if batch else 1
    bufs = {False: fbuf.reshape(U, -1), True: ibuf.reshape(U, -1)}
    at = {False: 0, True: 0}
    flat = []
    for k, (shape, size) in enumerate(zip(layout, sizes, strict=True)):
        kind = k in _INTS
        a = bufs[kind][:, at[kind] : at[kind] + size]
        at[kind] += size
        flat.append(np.ascontiguousarray(a).reshape((U,) + shape))
    return batch, U, flat


def _in_slices(U, part):
    """``part(lo, hi)`` over the batch cut into ``SLICES`` slices per thread."""
    k = min(U, SLICES * _workers())
    cuts = [U * i // k for i in range(k + 1)]
    if k > 1:
        list(_pool().map(lambda i: part(cuts[i], cuts[i + 1]), range(k)))
    else:
        part(0, U)


def _host(mod, layout):
    """The callback: the inputs packed in a float and an integer buffer (``layout``: each
    input's shape for one scenario, in ``run_one``'s order), under ``jax.vmap`` with the same
    leading batch axes on both; the batch cut into ``SLICES`` slices per thread, each slice
    solved by one native ``run_many`` call (not one Python call per scenario), numpy arrays
    out with those leading axes."""

    def call(fbuf, ibuf):
        batch, U, flat = _unpack(layout, fbuf, ibuf)
        T, n, P = flat[18].shape[1], flat[2].shape[1], flat[1].shape[1]
        YS = np.empty((U, T, n))
        SS = np.empty((U, T, P, n))
        st = np.empty(U, dtype=np.int64)
        mo = np.empty(U, dtype=np.int64)
        _in_slices(U, lambda lo, hi: mod.run_many(lo, hi, *flat, YS, SS, st, mo))
        return (YS.reshape(batch + YS.shape[1:]), SS.reshape(batch + SS.shape[1:]),
                st.reshape(batch), mo.reshape(batch))  # fmt: skip

    return call


def _host_steady(mod, layout):
    """The callback of ``native_steady``: as ``_host``, each slice by one ``steady_many``
    call; the last five inputs (enabled, the rule's constants) are scalars per scenario."""

    def call(fbuf, ibuf):
        batch, U, flat = _unpack(layout, fbuf, ibuf)
        n, P = flat[2].shape[1], flat[1].shape[1]
        flat[_ENABLED] = flat[_ENABLED].astype(np.bool_)
        Y = np.empty((U, n))
        PHI = np.empty((U, n))
        SS = np.empty((U, P, n))
        st = np.empty(U, dtype=np.int64)
        mo = np.empty(U, dtype=np.int64)
        kk = np.empty(U, dtype=np.int64)
        _in_slices(U, lambda lo, hi: mod.steady_many(lo, hi, *flat, Y, PHI, SS, st, mo, kk))
        return (Y.reshape(batch + (n,)), PHI.reshape(batch + (n,)),
                SS.reshape(batch + (P, n)), st.reshape(batch), mo.reshape(batch),
                kk.reshape(batch))  # fmt: skip

    return call


def _workers() -> int:
    """The cores this process may run on (its affinity, not the machine's count)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # not on Linux
        return max(1, os.cpu_count() or 1)


# ------------------------------------------------------------------ pieces (steady_function)


def _piece_inputs(cm, P, args, dot):
    """The native solver's inputs (``run_one``'s order) for one run of a piece: ``args`` as
    ``jax_backend._program`` takes them (``y_start`` among them; the model's doses are not
    used), ``dot`` their P directions (``y_start``'s too); and whether a dose arrives badly
    or the switch times overflow."""
    from tenqsp.backends import jax_backend as jb

    rest = [k for k in ("ser_t", "i_formula") if args.get(k) is not None]
    if rest:  # refused before a build (steady_function.refuse_options): not reached
        raise ValueError(f"the native backend does not run {rest}")
    n = cm.n_states
    geom = cm.geom
    slot = cm.plan.switch_slot
    t0, t1 = args["t0"], args["t1"]

    def inputs(theta, b_time, b_amount, i_start, i_stop, i_rate, y_st):
        if slot is None:
            sw, over = jnp.full((1,), jnp.inf), jnp.bool_(False)
        else:  # they move with theta
            cap = args["sw_capacity"].shape[0]
            sw, over = cm.switch_times_jax(theta, t0, t1, cap, overflow=True)
        measure = cm._measure_impl(theta, geom)
        b_time, i_start, i_stop, rise, i_rise, bad = jb.arrive(
            cm, theta, geom, measure, b_time, args["b_index"], b_amount, i_start, i_stop,
            args["i_index"], i_rate,
        )  # fmt: skip
        y0 = jnp.where(jnp.isnan(y_st), cm._y0_impl(theta, geom), y_st)
        return (theta, b_time, i_start, i_stop, rise, i_rise, y0, sw), (bad, over)

    b_amount = args["b_amount"] if args["b_amount"] is not None else jnp.zeros_like(
        args["b_time"])  # fmt: skip
    y_st = args["y_start"] if args.get("y_start") is not None else jnp.full(n, jnp.nan)
    primals = (args["theta"], args["b_time"], b_amount, args["i_start"], args["i_stop"],
               args["i_rate"], y_st)  # fmt: skip
    names = ("theta", "b_time", "b_amount", "i_start", "i_stop", "i_rate", "y_start")
    if P:
        tang = tuple(
            jnp.zeros((P,) + v.shape) if (dot is None or dot.get(k) is None) else dot[k]
            for k, v in zip(names, primals, strict=True)
        )
        got, dgot, (bad, over) = jax.vmap(
            lambda tg: jax.jvp(inputs, primals, tg, has_aux=True), out_axes=(None, 0, None)
        )(tang)
        dgot = tuple(jnp.where(jnp.isfinite(d), d, 0.0) for d in dgot)
        if slot is not None:  # set per segment by the solver: not moved here
            dgot = (dgot[0].at[:, slot].set(0.0),) + dgot[1:]
    else:
        got, (bad, over) = inputs(*primals)
        dgot = tuple(jnp.zeros((0,) + v.shape) for v in got)
    theta, b_time, i_start, i_stop, rise, i_rise, y0, sw = got
    dth, db, dis, dist, drise, dirise, dy0, dsw = dgot
    before = args.get("before")
    if before is None:
        before = jnp.zeros(args["t_out"].shape[0], dtype=bool)
    ins = (
        theta, dth, y0, dy0, b_time, db, args["b_index"], rise, drise, i_start, dis, i_stop,
        dist, args["i_index"], i_rise, dirise, t0, t1, args["t_out"], args["rtol"],
        args["atol"][:n], args["max_step"], args["max_steps"], sw, dsw,
        jnp.asarray(-1 if slot is None else slot), before,
    )  # fmt: skip
    return tuple(jnp.asarray(a) for a in ins), bad, over


def _packed(ins):
    """The inputs in two buffers, float and integer (each array a callback takes costs
    ~30 us), and their shapes."""
    layout = tuple(a.shape for a in ins)
    return (
        jnp.concatenate([a.astype(jnp.float64).ravel() for k, a in enumerate(ins)
                         if k not in _INTS]),
        jnp.concatenate([a.astype(jnp.int64).ravel() for k, a in enumerate(ins) if k in _INTS]),
    ), layout  # fmt: skip


def native_run(cm, P: int):
    """A piece's run, solved natively, with the calling form of ``jax_backend._program(cm,
    ledger=False, model_doses=False, forward=P)``: ``run(**args, dot=) -> {"ys": (T, n + P
    n), "status", "most_steps"}``, ``dot`` P directions of the inputs (``y_start``'s too).
    Not differentiable itself: ``steady_function`` gives the derivatives (``custom_jvp``)."""
    from tenqsp.backends import jax_backend as jb

    key = ("native piece run", P)
    if key in cm._lazy:
        return cm._lazy[key]
    mod = _module(cm, max(P, 1))
    n = cm.n_states

    def run(dot=None, **args):
        ins, bad, over = _piece_inputs(cm, P, args, dot)
        packed, layout = _packed(ins)
        T = args["t_out"].shape[0]
        shapes = (
            jax.ShapeDtypeStruct((T, n), jnp.float64),
            jax.ShapeDtypeStruct((T, P, n), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        )
        ys, S, status, most = jax.pure_callback(
            _host(mod, layout), shapes, *packed, vmap_method="broadcast_all"
        )
        status = jnp.where(bad, jb.BAD_ARRIVAL, jnp.where(over, jb.SWITCH_CAPACITY, status))
        return {"ys": jnp.concatenate([ys, S.reshape(T, P * n)], axis=1), "status": status,
                "most_steps": most}  # fmt: skip

    cm._lazy[key] = run
    return run


def native_steady(cm, P: int):
    """The steady state of a piece's interval, natively in one call: ``steady(args, dot,
    y_from, enabled) -> (y, Phi, S (P, n), status, most steps, cycles)``: the cycles from
    ``y_from`` (``args`` the interval's run, as ``native_run``), then with P directions
    (``dot``) one run from the steady state ``y``: ``Phi`` the state one interval after it,
    ``S`` its directions."""
    from tenqsp import steady as st
    from tenqsp.backends import jax_backend as jb

    key = ("native steady", P)
    if key in cm._lazy:
        return cm._lazy[key]
    mod = _module(cm, max(P, 1))
    n = cm.n_states

    def steady(args, dot, y_from, enabled):
        ins, bad, over = _piece_inputs(cm, P, {**args, "y_start": y_from}, dot)
        ins = ins + (
            jnp.asarray(enabled), jnp.asarray(st.MAX_CYCLES), jnp.asarray(st.NOISE, float),
            jnp.asarray(st.JUMP_AHEAD, float),
        )  # fmt: skip
        packed, layout = _packed(ins)
        shapes = (
            jax.ShapeDtypeStruct((n,), jnp.float64),
            jax.ShapeDtypeStruct((n,), jnp.float64),
            jax.ShapeDtypeStruct((P, n), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        )
        y, phi, S, status, most, cycles = jax.pure_callback(
            _host_steady(mod, layout), shapes, *packed, vmap_method="broadcast_all"
        )
        status = jnp.where(bad, jb.BAD_ARRIVAL, jnp.where(over, jb.SWITCH_CAPACITY, status))
        return y, phi, S, status, most, cycles

    cm._lazy[key] = steady
    return steady
