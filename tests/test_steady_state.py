# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Steady-state doses (SS=1 ``steady=True``, SS=2 ``steady="add"``) and resets (EVID 3/4),
against closed forms, on both backends and in simulator functions with forward derivatives."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenqsp as tq
from tenqsp.backends.scipy_backend import SolverError

jax.config.update("jax_enable_x64", True)

TOL = dict(rtol=1e-9, atol=1e-11)
BACKENDS = ("scipy", "jax")

ONE = """
model one
param CL=2, V=10
d_t(A) = -CL/V*A
observable conc = A/V
"""

ORAL = """
model oral
param ka=1.1, CL=2, V=10
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
"""

START = """
model start
param k=0.2, A0=5
d_t(A) = -k*A
A(0) = A0
"""


@pytest.fixture(scope="module")
def one():
    return tq.Model.from_text(ONE)


@pytest.fixture(scope="module")
def oral():
    return tq.Model.from_text(ORAL)


@pytest.fixture(scope="module")
def start():
    return tq.Model.from_text(START)


def trough(D, k, tau):
    return D * np.exp(-k * tau) / (1 - np.exp(-k * tau))


def balanced(sol):
    assert max(sol.ledger.check().values()) < 1e-9


# ------------------------------------------------------------------------- regimens


def test_regimen_flags_repr_and_json():
    r = (
        tq.bolus("A", 100, start=0, every=12, n=3, steady=True)
        + tq.reset(at=[40, 48])
        + tq.infusion("A", amount=10, duration=2, start=60, every=12, steady="add")
    )
    first = r.boluses[0]
    assert (first.steady, first.interval) == ("replace", 12.0)
    assert r.boluses[1].steady is None and r.boluses[1].interval is None
    assert [x.time for x in r.resets] == [40.0, 48.0]
    assert r.infusions[0].steady == "add" and len(r.infusions) == 1  # n left out: one
    text = repr(r)
    assert "at steady state (every 12)" in text and "reset at t = 48" in text
    assert "its steady state added (every 12)" in text
    back = tq.Regimen.from_list(json.loads(json.dumps(r.to_list())))
    assert back == r and r.cuts and not r.plain().cuts
    assert tq.Regimen() + r == r
    sc = tq.Scenario(regimen=r, times=[0, 1])
    assert tq.Scenario.from_dict(json.loads(json.dumps(sc.to_dict()))) == sc
    # a plain regimen's JSON has no steady keys
    assert "steady" not in tq.bolus("A", 1, times=[0]).to_list()[0]


def test_regimen_refusals():
    with pytest.raises(ValueError, match="needs the dosing interval"):
        tq.bolus("A", 100, times=[0, 12], steady=True)
    with pytest.raises(ValueError, match="needs the dosing interval"):
        tq.bolus("A", 100, start=0, steady=True)
    with pytest.raises(ValueError, match="steady= is True"):
        tq.bolus("A", 100, start=0, every=12, steady="yes")
    with pytest.raises(ValueError, match="lasts at most its interval"):
        tq.infusion("A", amount=10, duration=13, start=0, every=12, steady=True)
    with pytest.raises(ValueError, match="interval is given only"):
        tq.Bolus("A", 0.0, 1.0, interval=12.0)
    with pytest.raises(ValueError, match="needs its interval"):
        tq.Bolus("A", 0.0, 1.0, steady="replace")
    with pytest.raises(ValueError, match="'replace' or 'add'"):
        tq.Bolus("A", 0.0, 1.0, steady="both", interval=1.0)
    with pytest.raises(ValueError, match="at= is empty"):
        tq.reset(at=[])
    with pytest.raises(ValueError, match="kind 'bolus', 'infusion' or 'reset'"):
        tq.Regimen.from_list([{"kind": "pause", "time": 1}])


# --------------------------------------------------------------- one compartment, SS=1


@pytest.mark.parametrize("backend", BACKENDS)
def test_bolus_steady_trough_peak_and_later_dose(one, backend):
    k, D, tau = 0.2, 100.0, 12.0
    reg = tq.bolus("A", D, start=0, every=tau, n=3, steady=True)
    times = [tq.before(0), 0, 6, tq.before(12), 12, 24, 30, 36, 48]
    s = one.solve((0, 48), times=times, regimen=reg, backend=backend, **TOL)
    tr = trough(D, k, tau)
    pk = tr + D
    want = [tr, pk, pk * np.exp(-6 * k), tr, pk, pk, pk * np.exp(-6 * k),
            pk * np.exp(-12 * k), pk * np.exp(-24 * k)]  # fmt: skip
    np.testing.assert_allclose(s["A"], want, rtol=1e-7, atol=1e-9)
    assert s.stats["steady_cycles"] > 0
    assert len(s.doses) == 3
    balanced(s)
    assert s.ledger.moved["A"]["steady state"][-1] == pytest.approx(tr, rel=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_later_forgets_earlier_doses(one, backend):
    k, D, tau = 0.2, 100.0, 12.0
    reg = tq.bolus("A", 50, times=[0, 5]) + tq.bolus("A", D, start=24, every=tau, n=2,
                                                      steady=True)  # fmt: skip
    s = one.solve((0, 40), times=[0, 20, tq.before(24), 24, 30, 40], regimen=reg,
                  backend=backend, **TOL)  # fmt: skip
    before = 50 * np.exp(-24 * k) + 50 * np.exp(-19 * k)
    tr = trough(D, k, tau)
    want = [50, 50 * np.exp(-20 * k) + 50 * np.exp(-15 * k), tr, tr + D,
            (tr + D) * np.exp(-6 * k), (tr + D) * np.exp(-4 * k) * np.exp(-12 * k) + D *
            np.exp(-4 * k)]  # fmt: skip
    np.testing.assert_allclose(s["A"], want, rtol=1e-7)
    balanced(s)
    assert s.ledger.moved["A"]["steady state"][-1] == pytest.approx(tr - before, rel=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_add_superposes(one, backend):
    k, D, tau = 0.2, 100.0, 12.0
    reg = tq.bolus("A", 50, times=[0]) + tq.bolus("A", D, start=24, every=tau, steady="add")
    s = one.solve((0, 30), times=[tq.before(24), 24, 30], regimen=reg, backend=backend, **TOL)
    tr = trough(D, k, tau)
    old = 50 * np.exp(-24 * k)
    np.testing.assert_allclose(s["A"], [old + tr, old + tr + D, (old + tr + D) * np.exp(-6 * k)],
                               rtol=1e-7)  # fmt: skip
    balanced(s)


@pytest.mark.parametrize("backend", BACKENDS)
def test_infusion_steady(one, backend):
    k, amt, T, tau = 0.2, 100.0, 2.0, 12.0
    R = amt / T
    reg = tq.infusion("A", amount=amt, duration=T, start=0, every=tau, n=2, steady=True)
    s = one.solve((0, 24), times=[0, 2, 12, 24], regimen=reg, backend=backend, **TOL)
    a0 = R / k * (1 - np.exp(-k * T)) * np.exp(-k * (tau - T)) / (1 - np.exp(-k * tau))
    a_end = a0 * np.exp(-k * T) + R / k * (1 - np.exp(-k * T))
    np.testing.assert_allclose(s["A"], [a0, a_end, a0, a0], rtol=1e-7)  # 2nd infusion at 12
    balanced(s)


@pytest.mark.parametrize("backend", BACKENDS)
def test_oral_depot_steady(oral, backend):
    ka, k, D, tau = 1.1, 0.2, 100.0, 12.0
    reg = tq.bolus("depot", D, start=0, every=tau, steady=True)
    s = oral.solve((0, 12), times=[tq.before(12)], regimen=reg, backend=backend, **TOL)
    depot = D * np.exp(-ka * tau) / (1 - np.exp(-ka * tau))
    centr = D * ka / (ka - k) * (trough(1, k, tau) - trough(1, ka, tau))
    np.testing.assert_allclose([s["depot"][0], s["centr"][0]], [depot, centr], rtol=1e-6)
    balanced(s)


@pytest.mark.parametrize("backend", BACKENDS)
def test_slow_convergence_jumps_ahead(one, backend):
    # half-life about 69 intervals: plain cycles would need hundreds
    k, D, tau = 0.001, 100.0, 1.0
    reg = tq.bolus("A", D, start=0, every=tau, steady=True)
    s = one.solve((0, 1), times=[tq.before(1)], regimen=reg, backend=backend,
                  params={"CL": 0.01}, rtol=1e-8, atol=1e-8)  # fmt: skip
    assert s["A"][0] == pytest.approx(trough(D, k, tau), rel=1e-6)
    assert s.stats["steady_cycles"] < 100


# ------------------------------------------------------------------------------ resets


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_back_to_start(start, backend):
    k, A0 = 0.2, 5.0
    reg = tq.reset(at=10)
    s = start.solve((0, 20), times=[tq.before(10), 10, 20], regimen=reg, backend=backend, **TOL)
    np.testing.assert_allclose(s["A"], [A0 * np.exp(-10 * k), A0, A0 * np.exp(-10 * k)],
                               rtol=1e-7)  # fmt: skip
    balanced(s)
    assert s.ledger.moved["A"]["reset"][-1] == pytest.approx(A0 - A0 * np.exp(-10 * k), rel=1e-7)
    both = start.solve((0, 20), times=[10], regimen=reg, backend=backend, at_dose="both", **TOL)
    np.testing.assert_allclose(both["A"], [A0 * np.exp(-10 * k), A0], rtol=1e-7)
    bf = start.solve((0, 20), times=[10, 20], regimen=reg, backend=backend, at_dose="before",
                     **TOL)  # fmt: skip
    np.testing.assert_allclose(bf["A"], [A0 * np.exp(-10 * k), A0 * np.exp(-10 * k)], rtol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_with_dose_and_initial(start, backend):
    k = 0.2
    reg = tq.reset(at=10) + tq.bolus("A", 100, times=[10])
    sim = start.simulator(outputs=["A"], backend=backend, **TOL)
    r = sim(tq.Scenario(regimen=reg, times=[0, tq.before(10), 10, 15], initial={"A": 7}))
    np.testing.assert_allclose(r["A"], [7, 7 * np.exp(-10 * k), 107, 107 * np.exp(-5 * k)],
                               rtol=1e-7)  # fmt: skip
    balanced(r.solution)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_puts_event_parameters_back(backend):
    m = tq.Model.from_text("""
model ev
param k=0.1, k2=0.5, kk=0.1
d_t(A) = -kk*A
A(0) = 10
event faster once when A < 5:
    kk = k2
""")
    t5 = np.log(2) / 0.1
    s = m.solve((0, 30), times=[12, 20, 25], regimen=tq.reset(at=20), backend=backend, **TOL)
    # after the reset kk is 0.1 again and the once-event may fire again (at 20 + t5)
    np.testing.assert_allclose(
        s["A"], [5 * np.exp(-0.5 * (12 - t5)), 10, 10 * np.exp(-0.1 * 5)], rtol=1e-6
    )
    assert [round(t, 3) for t, _ in s.events] == [round(t5, 3), round(20 + t5, 3)]
    np.testing.assert_allclose(s["kk"], [0.5, 0.1, 0.1])
    balanced(s)


def test_reset_at_start_and_end(start):
    s = start.solve((0, 10), times=[tq.before(0), 0, 5, 10], regimen=tq.reset(at=[0, 10]), **TOL)
    np.testing.assert_allclose(s["A"], [5, 5, 5 * np.exp(-1), 5], rtol=1e-7)
    balanced(s)


# ---------------------------------------------------------------------------- tables


def test_table_steady_and_resets():
    df = {
        "TIME": [0, 0, 48, 60, 72, 72],
        "AMT": [100, 0, 0, 50, 0, 20],
        "CMT": ["A", "A", "A", "A", "A", "A"],
        "EVID": [1, 0, 3, 4, 2, 1],
        "SS": [1, 0, 0, 2, 0, 0],
        "II": [12, 0, 0, 12, 0, 0],
        "ADDL": [3, 0, 0, 0, 0, 0],
    }
    r = tq.regimen_from_table(df)
    want = (
        tq.bolus("A", 100, start=0, every=12, n=4, steady=True)
        + tq.reset(at=[48, 60])
        + tq.bolus("A", 50, start=60, every=12, steady="add")
        + tq.bolus("A", 20, times=[72])
    )
    assert r == want
    inf = tq.regimen_from_table({"TIME": [0], "AMT": [10], "CMT": ["A"], "RATE": [5],
                                 "SS": [1], "II": [24]})  # fmt: skip
    assert inf == tq.infusion("A", amount=10, rate=5, start=0, every=24, steady=True)
    many = tq.regimens_from_table({"ID": [1, 2], "TIME": [0, 0], "AMT": [0, 5],
                                   "CMT": ["A", "A"], "EVID": [3, 1]})  # fmt: skip
    assert many[1] == tq.reset(at=0) and many[2] == tq.bolus("A", 5, times=[0])


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"SS": 1, "II": 0}, "needs II > 0"),
        ({"SS": 1, "II": 12, "AMT": 0}, "not a dose"),
        ({"SS": 3, "II": 12}, "SS 3"),
        ({"EVID": 5}, "EVID 5"),
        ({"RATE": -3}, "RATE -3"),
        ({"SS": 1, "II": 12, "RATE": 10, "AMT": 200}, "lasts at most its interval"),
    ],
)
def test_table_refusals(row, match):
    base = {"TIME": 0, "AMT": 100, "CMT": "A"}
    base.update(row)
    with pytest.raises(ValueError, match=match):
        tq.regimen_from_table({k: [v] for k, v in base.items()})


# ----------------------------------------------------------------------- refusals


def test_solve_refusals(one):
    s12 = tq.bolus("A", 100, start=0, every=12, steady=True)
    with pytest.raises(ValueError, match="different intervals"):
        one.solve((0, 24), regimen=s12 + tq.bolus("A", 1, start=0, every=24, steady=True))
    with pytest.raises(ValueError, match="before the start"):
        one.solve((5, 24), regimen=tq.reset(at=1))
    ev = tq.Model.from_text(START + "\nevent e when A < 1:\n    A = A + 1\n")
    with pytest.raises(ValueError, match="the model has events"):
        ev.solve((0, 24), regimen=tq.Regimen([tq.Bolus("A", 0.0, 1.0, steady="replace",
                                                       interval=12.0)]))  # fmt: skip
    lagged = tq.Model.from_text(ONE + "param tlag=13\nlag A = tlag\n")
    with pytest.raises(ValueError, match="lag"):
        lagged.solve((0, 24), regimen=s12)
    with pytest.raises(ValueError, match="still arriving"):
        one.solve((0, 24), regimen=tq.infusion("A", rate=1, duration=10, start=5)
                  + tq.bolus("A", 100, start=12, every=12, steady="add"))  # fmt: skip
    # an infusion running into a reset is forgotten (not refused)
    s = one.solve((0, 24), times=[12, 24], regimen=tq.infusion("A", rate=1, duration=10, start=5)
                  + tq.reset(at=12))  # fmt: skip
    np.testing.assert_allclose(s["A"], [0, 0], atol=1e-12)
    balanced(s)
    sim = one.simulator(outputs=["A"])
    with pytest.raises(ValueError, match="until='steady'"):
        sim.pre_run(tq.Scenario(regimen=s12, times=[1]))


def test_no_steady_state():
    grow = tq.Model.from_text("model g\nparam r=0.1\nd_t(B) = r\n")  # gains every cycle
    reg = tq.bolus("B", 1, start=0, every=12, steady=True)
    with pytest.raises(SolverError, match="No steady state"):
        grow.solve((0, 12), regimen=reg)
    sim = grow.simulator(outputs=["B"])
    with pytest.raises(SolverError, match="no steady state"):
        sim.function(tq.Scenario(regimen=reg, times=[1, 12]), wrt=["r"])


def test_function_refusals(one):
    sim = one.simulator(outputs=["A"])
    sc = tq.Scenario(regimen=tq.bolus("A", 100, start=0, every=12, n=2, steady=True),
                     times=[1, 24])  # fmt: skip
    with pytest.raises(ValueError, match="derivatives='reverse' is not available"):
        sim.function(sc, wrt=["CL"], derivatives="reverse")
    with pytest.raises(ValueError, match="backend='native' is not possible here"):
        sim.function([sc, sc], wrt=["CL"], backend="native")
    with pytest.raises(ValueError, match="batch='stacked' is not possible here"):
        sim.function([sc, sc], wrt=["CL"], batch="stacked")
    with pytest.raises(ValueError, match="its time cannot move"):
        sim.function(sc, wrt=["dose 1 time"])
    f = sim.function(sc, wrt=["CL", "dose 2 time"])
    assert f.status(f.x0) == "ok"
    reset = tq.Scenario(regimen=tq.bolus("A", 100, times=[0, 5]) + tq.reset(at=10),
                        times=[1, 20])  # fmt: skip
    g = sim.function(reset, wrt=["CL", "dose 2 time"])
    assert g.status(g.x0) == "ok"
    assert "across a reset or steady-state" in g.status(np.array([2.0, 12.0]))
    assert np.all(np.isnan(np.asarray(g(np.array([2.0, 12.0]))["A"])))
    # within its piece the dose time moves, with its derivative
    np.testing.assert_allclose(np.asarray(g(g.x0)["A"]), sim(reset)["A"], rtol=1e-6)
    d = np.asarray(jax.jacfwd(lambda x: g(x)["A"])(g.x0))[:, 1]
    np.testing.assert_allclose(d, [0.0, 0.0], atol=1e-12)  # forgotten at the reset
    with pytest.raises(ValueError, match="not in reverse"):  # forward only, as elsewhere
        jax.jacrev(jax.grad(lambda x: f(x)["A"][-1]))(f.x0)


@pytest.mark.parametrize("steady", [True, "add"])
def test_second_derivatives_closed_form(one, steady):
    """jax.hessian through a steady state: the steady state's own derivative comes from the
    implicit function theorem, so the derivative of the first derivatives is exact (one
    compartment, the closed form; SS=2 from a start of 0 is the same)."""
    sim = one.simulator(outputs=["A"], rtol=1e-10, atol=1e-12)
    times = (1.0, 5.0, 12.0)
    sc = tq.Scenario(regimen=tq.bolus("A", 100, start=0, every=12, steady=steady), times=times)
    f = sim.function(sc, wrt=["CL", "V"])

    def closed(x):
        k = x[0] / x[1]
        ss = 100 * jnp.exp(-12 * k) / (1 - jnp.exp(-12 * k))  # the trough at steady state
        return (ss + 100) * jnp.exp(-k * jnp.array(times))

    H = jax.hessian(lambda x: jnp.sum(f(x)["A"] ** 2))(f.x0)
    Hc = jax.hessian(lambda x: jnp.sum(closed(x) ** 2))(f.x0)
    np.testing.assert_allclose(np.asarray(H), np.asarray(Hc), rtol=1e-7)


@pytest.mark.parametrize(
    "regimen",
    [
        tq.bolus("depot", 100, start=0, every=12, steady=True),
        tq.bolus("depot", 100, times=[0]) + tq.bolus("depot", 80, start=6, every=12, steady="add"),
        tq.bolus("depot", 100, times=[0]) + tq.reset(at=24) + tq.bolus("depot", 50, times=[24]),
        tq.infusion("centr", amount=100, duration=2, start=0, every=12, steady=True),
    ],
    ids=["steady", "add", "reset", "infusion"],
)
def test_second_derivatives_match_differences(oral, regimen):
    """Two compartments (Phi_y a full matrix): the Hessian against central differences of
    the forward Jacobian."""
    sim = oral.simulator(outputs=["centr"], rtol=1e-11, atol=1e-12)
    f = sim.function(tq.Scenario(regimen=regimen, times=(1, 7, 13, 30)), wrt=["ka", "CL", "V"])
    loss = lambda x: jnp.sum(f(x)["centr"] ** 2)  # noqa: E731
    H = np.asarray(jax.hessian(loss)(f.x0))
    g = jax.grad(loss)
    x0 = np.asarray(f.x0)
    fd = np.column_stack([
        (np.asarray(g(x0 + h * e)) - np.asarray(g(x0 - h * e))) / (2 * h)
        for e, h in zip(np.eye(3), 1e-5 * x0, strict=True)
    ])  # fmt: skip
    np.testing.assert_allclose(H, fd, rtol=1e-5, atol=1e-6 * np.abs(H).max())
    np.testing.assert_allclose(H, H.T, rtol=1e-8, atol=1e-10 * np.abs(H).max())


def test_second_derivatives_through_linearize(oral):
    """Forward over jax.linearize (as a fit builds each unit's quadratic predictions) gives
    the same second derivatives as jax.jacfwd twice, for a batch through a steady state."""
    import jax.numpy as jnp

    sim = oral.simulator(outputs=["centr"], rtol=1e-10, atol=1e-12)
    reg = tq.bolus("depot", 100, start=0, every=12, steady=True)
    scs = [tq.Scenario(name=str(i), regimen=reg, times=(0.5, 2, 8, 12)) for i in range(2)]
    f = sim.function(scs, wrt=["ka", "CL", "V"], check=False)
    P0 = jnp.array([[0.8, 1.5, 15.0], [1.1, 2.0, 10.0]])
    T = jnp.eye(3)[:, None, :] * jnp.ones((1, 2, 1))  # each unit's own parameter

    def sens(P):
        _, lin = jax.linearize(lambda Q: f(Q)["centr"], P)
        return jax.vmap(lin)(T)

    K = np.asarray(jax.vmap(lambda t: jax.jvp(sens, (P0,), (t,))[1])(T))  # (a, b, u, m)
    H = np.asarray(jax.jacfwd(jax.jacfwd(lambda Q: f(Q)["centr"]))(P0))
    ref = np.stack([H[u, :, u, :, u, :] for u in range(2)])  # (u, m, a, b)
    np.testing.assert_allclose(np.transpose(K, (2, 3, 0, 1)), ref, rtol=1e-6,
                               atol=1e-8 * np.abs(ref).max())  # fmt: skip


# ----------------------------------------------------------------- simulator functions


def _fd(fun, x, h=1e-6):
    x = np.asarray(x, dtype=np.float64)
    cols = []
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        cols.append((fun(x + e) - fun(x - e)) / (2 * e[i]))
    return np.stack(cols, axis=-1)


def test_function_steady_bolus_closed_form(one):
    D, tau = 100.0, 12.0
    times = (0, tq.before(12), 12, 30)
    sc = tq.Scenario(regimen=tq.bolus("A", D, start=0, every=tau, n=2, steady=True),
                     times=times)  # fmt: skip
    sim = one.simulator(outputs=["A", "conc"], **TOL)
    f = sim.function(sc, wrt=["CL", "V", "dose 1 amount"])

    def closed(x):
        CL, V, amt = x
        k = CL / V
        tr = trough(amt, k, tau)
        pk1 = tr + amt  # the steady dose at 0, then dose 2 (also D) at 12
        pk2 = pk1 * np.exp(-k * tau) + D
        return np.array([pk1, pk1 * np.exp(-k * tau), pk2, pk2 * np.exp(-k * 18)])

    x0 = f.x0
    np.testing.assert_allclose(np.asarray(f(x0)["A"]), closed(x0), rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(x0))
    np.testing.assert_allclose(J, _fd(closed, x0), rtol=1e-5, atol=1e-7)
    g = np.asarray(jax.grad(lambda x: f(x)["conc"][-1])(x0))  # reverse over the jvp rule
    Jc = _fd(lambda x: closed(x) / x[1], x0)[-1]
    np.testing.assert_allclose(g, Jc, rtol=1e-5)
    s = sim.sensitivity(sc, wrt=["CL"])
    np.testing.assert_allclose(s["A"]["CL"], J[:, 0], rtol=1e-7)


def test_function_steady_add_and_reset_chain(start):
    reg = (tq.reset(at=10) + tq.bolus("A", 100, times=[12])
           + tq.bolus("A", 30, start=20, every=8, steady="add"))  # fmt: skip
    times = (5, tq.before(10), 10, 15, 20, 25)
    sc = tq.Scenario(regimen=reg, times=times)
    sim = start.simulator(outputs=["A"], **TOL)
    f = sim.function(sc, wrt=["k", "A0", "dose 1 amount", "dose 2 amount"])

    def closed(x):
        k, A0, d1, d2 = x
        tr = trough(d2, k, 8.0)
        a20 = A0 * np.exp(-10 * k) + d1 * np.exp(-8 * k)
        # SS=2 adds y* - y_base (y_base = A0)
        a20 = a20 + (tr - A0) + d2
        return np.array(
            [
                A0 * np.exp(-5 * k),
                A0 * np.exp(-10 * k),
                A0,
                A0 * np.exp(-5 * k) + d1 * np.exp(-3 * k),
                a20,
                a20 * np.exp(-5 * k),
            ]
        )

    x0 = f.x0
    np.testing.assert_allclose(np.asarray(f(x0)["A"]), closed(x0), rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(x0))
    np.testing.assert_allclose(J, _fd(closed, x0), rtol=1e-5, atol=1e-7)
    host = start.solve((0, 25), times=list(times), regimen=reg, **TOL)
    np.testing.assert_allclose(np.asarray(f(x0)["A"]), host["A"], rtol=1e-7)


def test_function_infusion_and_oral(one, oral):
    sim = one.simulator(outputs=["A"], **TOL)
    reg = tq.infusion("A", amount=100, duration=2, start=0, every=12, steady=True)
    f = sim.function(tq.Scenario(regimen=reg, times=(1, 5)), wrt=["CL", "infusion 1 rate"])

    def inf(x, t):
        CL, R = x
        k, T, tau = CL / 10, 2.0, 12.0
        a0 = R / k * (1 - np.exp(-k * T)) * np.exp(-k * (tau - T)) / (1 - np.exp(-k * tau))
        if t <= T:
            return a0 * np.exp(-k * t) + R / k * (1 - np.exp(-k * t))
        return (a0 * np.exp(-k * T) + R / k * (1 - np.exp(-k * T))) * np.exp(-k * (t - T))

    def closed(x):
        return np.array([inf(x, 1.0), inf(x, 5.0)])

    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), closed(f.x0), rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(f.x0))
    np.testing.assert_allclose(J, _fd(closed, f.x0), rtol=1e-5)

    sim2 = oral.simulator(outputs=["centr"], **TOL)
    f2 = sim2.function(tq.Scenario(regimen=tq.bolus("depot", 100, start=0, every=12,
                                                    steady=True), times=(tq.before(12),)),
                       wrt=["ka", "CL"])  # fmt: skip

    def bateman(x):
        ka, CL = x
        k = CL / 10
        return np.array([100 * ka / (ka - k) * (trough(1, k, 12) - trough(1, ka, 12))])

    np.testing.assert_allclose(np.asarray(f2(f2.x0)["centr"]), bateman(f2.x0), rtol=1e-6)
    J2 = np.asarray(jax.jacfwd(lambda x: f2(x)["centr"])(f2.x0))
    np.testing.assert_allclose(J2, _fd(bateman, f2.x0), rtol=1e-5)


def test_function_without_derivatives(one):
    sim = one.simulator(outputs=["A"], **TOL)
    sc = tq.Scenario(regimen=tq.bolus("A", 100, start=0, every=12, steady=True), times=(1, 12))
    f = sim.function(sc, wrt=["CL"], derivatives=False)
    assert f.derivatives is False
    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]),
                               (trough(100, 0.2, 12) + 100) * np.exp(-0.2 * np.array([1, 12])),
                               rtol=1e-7)  # fmt: skip
    with pytest.raises(ValueError, match="derivatives=False"):
        jax.grad(lambda x: f(x)["A"][0])(f.x0)


@pytest.mark.parametrize(
    "regimen",
    [
        tq.bolus("depot", 100, start=0, every=12, steady=True),
        tq.bolus("depot", 100, times=[0]) + tq.reset(at=24) + tq.bolus("depot", 50, times=[24]),
    ],
    ids=["steady", "reset"],
)
def test_function_without_derivatives_several_parameters(oral, regimen):
    """derivatives=False with more than one parameter in wrt gives the values it gives with
    derivatives, to the tolerance (the steps differ: with derivatives, they are controlled
    too)."""
    sim = oral.simulator(outputs=["centr"], **TOL)
    sc = tq.Scenario(regimen=regimen, times=(1, 12, 30))
    plain = sim.function(sc, wrt=["ka", "CL", "V"], derivatives=False)
    full = sim.function(sc, wrt=["ka", "CL", "V"])
    np.testing.assert_allclose(np.asarray(plain(plain.x0)["centr"]),
                               np.asarray(full(full.x0)["centr"]), rtol=1e-6)  # fmt: skip
    batch = sim.function([sc, sc], wrt=["ka", "CL", "V"], derivatives=False)
    np.testing.assert_allclose(np.asarray(batch(batch.x0)["centr"])[1],
                               np.asarray(full(full.x0)["centr"]), rtol=1e-6)  # fmt: skip


# --------------------------------------------------------------------------- batches


def _mixed():
    times = (0, tq.before(12), 12, 20)
    return [
        tq.Scenario(name="plain", regimen=tq.bolus("A", 100, times=[0, 12]), times=times),
        tq.Scenario(
            name="steady",
            regimen=tq.bolus("A", 100, start=0, every=12, n=2, steady=True),
            times=times,
        ),  # fmt: skip
        tq.Scenario(
            name="reset",
            params={"CL": 3},
            regimen=tq.bolus("A", 100, times=[0]) + tq.reset(at=12),
            times=times,
        ),
        tq.Scenario(
            name="add",
            regimen=tq.bolus("A", 50, times=[0])
            + tq.bolus("A", 100, start=12, every=6, steady="add"),
            times=times,
        ),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_mixing_steady_reset_plain(one, backend):
    sim = one.simulator(outputs=["A"], backend=backend, **TOL)
    scs = _mixed()
    b = sim.batch(scs)
    assert not b.failed
    for i, sc in enumerate(scs):
        np.testing.assert_allclose(b["A"][i], sim(sc)["A"], rtol=1e-7)


def test_function_batch_mixing(one):
    sim = one.simulator(outputs=["A"], **TOL)
    scs = _mixed()
    fs = sim.function(scs, wrt=["CL", "V"])
    assert fs.status(fs.x0) == ("ok",) * 4
    out = np.asarray(fs(fs.x0)["A"])
    for i, sc in enumerate(scs):
        f = sim.function(sc, wrt=["CL", "V"])
        np.testing.assert_allclose(out[i], np.asarray(f(f.x0)["A"]), rtol=1e-8)
        np.testing.assert_allclose(out[i], sim(sc)["A"], rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda X: fs(X)["A"])(fs.x0))  # (scenarios, T, scenarios, p)
    f1 = sim.function(scs[1], wrt=["CL", "V"])
    np.testing.assert_allclose(J[1, :, 1, :], np.asarray(jax.jacfwd(lambda x: f1(x)["A"])(
        f1.x0)), rtol=1e-8)  # fmt: skip


@pytest.mark.parametrize("backend", BACKENDS)
def test_replace_and_add_at_one_time(oral, backend):
    ka, k, tau = 1.1, 0.2, 12.0
    reg = tq.bolus("depot", 100, start=0, every=tau, steady=True) + tq.bolus(
        "centr", 30, start=0, every=tau, steady="add"
    )
    s = oral.solve((0, 12), times=[tq.before(12)], regimen=reg, backend=backend, **TOL)
    centr = 100 * ka / (ka - k) * (trough(1, k, tau) - trough(1, ka, tau)) + trough(30, k, tau)
    np.testing.assert_allclose(s["centr"][0], centr, rtol=1e-6)
    balanced(s)
    if backend == "jax":
        sim = oral.simulator(outputs=["centr"], **TOL)
        f = sim.function(tq.Scenario(regimen=reg, times=(tq.before(12),)), wrt=["CL"])

        def closed(x):
            kk = x[0] / 10
            return np.array(
                [100 * ka / (ka - kk) * (trough(1, kk, tau) - trough(1, ka, tau))
                 + trough(30, kk, tau)]
            )  # fmt: skip

        np.testing.assert_allclose(np.asarray(f(f.x0)["centr"]), closed(f.x0), rtol=1e-6)
        J = np.asarray(jax.jacfwd(lambda x: f(x)["centr"])(f.x0))
        np.testing.assert_allclose(J, _fd(closed, f.x0), rtol=1e-5)


def test_function_with_series_events_and_before_rows(start):
    times = (5, 10, 15, 25)
    reg = tq.reset(at=10) + tq.bolus("A", 100, times=[12])
    sim = start.simulator(outputs=["A"], at_dose="before", **TOL)
    k_t = tq.series([0, 20], [0.2, 0.4], interpolate="previous")
    sc = tq.Scenario(regimen=reg, times=times, params={"k": k_t})
    f = sim.function(sc, wrt=["A0"])
    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), sim(sc)["A"], rtol=1e-7)
    assert f(f.x0)["A"][1] == pytest.approx(5 * np.exp(-0.2 * 10), rel=1e-7)  # before the reset
    d = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(f.x0))[:, 0]
    np.testing.assert_allclose(d, [np.exp(-1), np.exp(-2), np.exp(-1), np.exp(-2.0 - 0.4 * 5)],
                               rtol=1e-6)  # fmt: skip
    ev = tq.Model.from_text("""
model ev
param k2=0.5, kk=0.1
d_t(A) = -kk*A
A(0) = 10
event faster once when A < 5:
    kk = k2
observable rate = kk*A
""")
    sim2 = ev.simulator(outputs=["A", "rate"], **TOL)
    sc2 = tq.Scenario(regimen=tq.reset(at=20), times=(12, 20, 25, 30))
    f2 = sim2.function(sc2, wrt=["k2"])
    r = sim2(sc2)
    for o in ("A", "rate"):
        np.testing.assert_allclose(np.asarray(f2(f2.x0)[o]), r[o], rtol=1e-6)


# the row before the doses at a steady-state time reads the steady state (it stands for the
# dosing history); at a reset alone, the state before the reset
_D, _TAU = 100.0, 12.0
_BEFORE_ROWS = {
    "SS1 at t0": (
        tq.bolus("A", _D, start=0, every=_TAU, n=2, steady=True),
        (tq.before(0), 0, tq.before(12)),
        lambda k: [trough(_D, k, _TAU), trough(_D, k, _TAU) + _D, trough(_D, k, _TAU)],
    ),
    "SS1 later": (
        tq.bolus("A", 50, times=[0, 5]) + tq.bolus("A", _D, start=24, every=_TAU, steady=True),
        (20, tq.before(24), 24),
        lambda k: [50 * np.exp(-20 * k) + 50 * np.exp(-15 * k), trough(_D, k, _TAU),
                   trough(_D, k, _TAU) + _D],
    ),
    "SS2 later": (
        tq.bolus("A", 50, times=[0]) + tq.bolus("A", _D, start=24, every=_TAU, steady="add"),
        (tq.before(24), 24),
        lambda k: [50 * np.exp(-24 * k) + trough(_D, k, _TAU),
                   50 * np.exp(-24 * k) + trough(_D, k, _TAU) + _D],
    ),
    "reset and SS1": (
        tq.bolus("A", 50, times=[0]) + tq.reset(at=24)
        + tq.bolus("A", _D, start=24, every=_TAU, steady=True),
        (tq.before(24), 24),
        lambda k: [trough(_D, k, _TAU), trough(_D, k, _TAU) + _D],
    ),
    "reset alone": (
        tq.bolus("A", 50, times=[0]) + tq.reset(at=24) + tq.bolus("A", _D, times=[24]),
        (tq.before(24), 24),
        lambda k: [50 * np.exp(-24 * k), _D],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_BEFORE_ROWS))
def test_row_before_the_dose_at_a_steady_state(one, case):
    reg, times, closed_k = _BEFORE_ROWS[case]
    want = closed_k(0.2)
    for backend in BACKENDS:
        s = one.solve((0, 30), times=list(times), regimen=reg, backend=backend, **TOL)
        np.testing.assert_allclose(s["A"], want, rtol=1e-7, err_msg=backend)
        balanced(s)
        i = next(j for j, t in enumerate(times) if type(t) not in (int, float))
        t_cut = float(times[i])  # the first row read before the doses: both rows there
        both = one.solve((0, 30), times=[t_cut], regimen=reg, at_dose="both", backend=backend,
                         **TOL)  # fmt: skip
        np.testing.assert_allclose(both["A"], want[i : i + 2], rtol=1e-7, err_msg=backend)
        balanced(both)
    sim = one.simulator(outputs=["A"], **TOL)
    f = sim.function(tq.Scenario(regimen=reg, times=times), wrt=["CL", "V"])

    def closed(x):
        return np.array(closed_k(x[0] / x[1]))

    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), closed(f.x0), rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(f.x0))
    np.testing.assert_allclose(J, _fd(closed, f.x0), rtol=1e-5, atol=1e-7)


# ------------------------------------------------- parameters given over time (tq.series)

VANCO = """
model vanco
param a=0.06, CLcr=100, V=50.4
CL = a*(0.689*CLcr+3.66)
d_t(A) = -CL/V*A
"""
_CLCR = ([0, 24, 48, 72, 96], [100, 85, 65, 50, 45])


@pytest.fixture(scope="module")
def vanco():
    return tq.Model.from_text(VANCO)


def _k_vanco(clcr, a=0.06, V=50.4):
    return a * (0.689 * clcr + 3.66) / V


def _from_steady(model, reg, params, y_star, t1, times, backend):
    """The same run without the steady flag, started from ``y_star`` given explicitly."""
    plain = tq.Regimen(
        type(e)(**{**{f: getattr(e, f) for f in e.__dataclass_fields__}, "steady": None,
                   "interval": None})
        for e in reg.events
    )  # fmt: skip
    return model.solve((0, t1), times=times, regimen=plain, params=params, initial=y_star,
                       backend=backend, **TOL)  # fmt: skip


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["next", "previous", "linear"])
def test_steady_state_with_a_series_uses_its_value_at_t(vanco, backend, kind):
    """The cycles hold a parameter given over time at its value at the steady dose's time
    (here 100: the point's own value for every convention); the run after goes on with the
    series."""
    ser = tq.series(*_CLCR, interpolate=kind)
    reg = tq.bolus("A", 1000, start=0, every=12, n=10, steady=True)
    times = [tq.before(0), 6, tq.before(12), tq.before(24), 30, tq.before(36), tq.before(60)]
    s = vanco.solve((0, 120), times=times, regimen=reg, params={"CLcr": ser}, backend=backend,
                    **TOL)  # fmt: skip
    y_star = trough(1000, _k_vanco(100), 12)
    assert s["A"][0] / 50.4 == pytest.approx(10.904591956642507, rel=1e-7)
    assert s["A"][0] == pytest.approx(y_star, rel=1e-7)
    ref = _from_steady(vanco, reg, {"CLcr": ser}, [y_star], 120, times[1:], backend)
    np.testing.assert_allclose(s["A"][1:], ref["A"], rtol=1e-7)
    if kind == "next":  # (0, 24] at 85: the first trough after
        k85 = _k_vanco(85)
        assert s["A"][2] == pytest.approx((y_star + 1000) * np.exp(-12 * k85), rel=1e-7)
    balanced(s)
    if backend == "jax":
        sim = vanco.simulator(outputs=["A"], **TOL)
        f = sim.function(tq.Scenario(regimen=reg, times=times, params={"CLcr": ser}),
                         wrt=["a"])  # fmt: skip
        np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), s["A"], rtol=1e-7)


def test_steady_state_with_a_series_derivative(vanco):
    """A derivative with respect to an ordinary parameter of the steady trough when another
    parameter is given over time: against the closed form at the series' value at t."""
    ser = tq.series(*_CLCR)
    reg = tq.bolus("A", 1000, start=0, every=12, n=10, steady=True)
    sim = vanco.simulator(outputs=["A"], **TOL)
    f = sim.function(tq.Scenario(regimen=reg, times=(tq.before(0),), params={"CLcr": ser}),
                     wrt=["a", "V"])  # fmt: skip

    def closed(x):
        return np.array([trough(1000, _k_vanco(100, x[0], x[1]), 12)])

    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), closed(f.x0), rtol=1e-7)
    J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(f.x0))
    np.testing.assert_allclose(J, _fd(closed, f.x0), rtol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_state_added_with_a_series(vanco, backend):
    """SS=2 at t = 24 with a series: the added steady state at the value at 24 (85; the
    interval after it is at 65), on top of an earlier dose decayed under the series."""
    ser = tq.series(*_CLCR)
    reg = tq.bolus("A", 500, times=[0]) + tq.bolus("A", 1000, start=24, every=12, n=4,
                                                   steady="add")  # fmt: skip
    times = [tq.before(24), 24, tq.before(36), tq.before(60)]
    s = vanco.solve((0, 72), times=times, regimen=reg, params={"CLcr": ser}, backend=backend,
                    **TOL)  # fmt: skip
    k85 = _k_vanco(85)
    want = 500 * np.exp(-24 * k85) + trough(1000, k85, 12)
    assert s["A"][0] == pytest.approx(want, rel=1e-7)
    later = tq.bolus("A", 1000, start=24, every=12, n=4)
    ref = vanco.solve((24, 72), times=[24, tq.before(36), tq.before(60)], regimen=later,
                      params={"CLcr": ser}, initial=[want], backend=backend, **TOL)  # fmt: skip
    np.testing.assert_allclose(s["A"][1:], ref["A"], rtol=1e-7)
    balanced(s)
    if backend == "jax":
        sim = vanco.simulator(outputs=["A"], **TOL)
        f = sim.function(tq.Scenario(regimen=reg, times=times, params={"CLcr": ser}),
                         wrt=["a"])  # fmt: skip
        np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), s["A"], rtol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_state_with_a_series_changing_inside_the_cycle(one, backend):
    """A series that changes inside the first interval (at t = 6, every 12) is accepted: the
    steady state is the one at the value at t; the run then follows the series."""
    ser = tq.series([0, 6, 30], [2, 3, 3])  # CL: 2 at t = 0, 3 on (0, 6]
    reg = tq.bolus("A", 100, start=0, every=12, n=3, steady=True)
    times = [tq.before(0), 3, 6, tq.before(12), 20]
    s = one.solve((0, 30), times=times, regimen=reg, params={"CL": ser}, backend=backend,
                  **TOL)  # fmt: skip
    y_star = trough(100, 0.2, 12)
    assert s["A"][0] == pytest.approx(y_star, rel=1e-7)
    assert s["A"][1] == pytest.approx((y_star + 100) * np.exp(-0.3 * 3), rel=1e-7)
    ref = _from_steady(one, reg, {"CL": ser}, [y_star], 30, times[1:], backend)
    np.testing.assert_allclose(s["A"][1:], ref["A"], rtol=1e-7)
    if backend == "jax":
        sim = one.simulator(outputs=["A"], **TOL)
        f = sim.function(tq.Scenario(regimen=reg, times=times, params={"CL": ser}), wrt=["V"])

        def closed(x):
            return np.array([trough(100, 2 / x[0], 12)])

        out = np.asarray(f(f.x0)["A"])
        np.testing.assert_allclose(out, s["A"], rtol=1e-7)
        J = np.asarray(jax.jacfwd(lambda x: f(x)["A"])(f.x0))[:1]
        np.testing.assert_allclose(J, _fd(closed, f.x0), rtol=1e-5)
