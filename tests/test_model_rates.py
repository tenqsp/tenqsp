# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Infusions whose duration or rate the model sets (NONMEM's RATE -2 and -1), and infusions,
steady-state doses and resets written in model files: against closed forms, on both backends,
in simulator functions with derivatives, through ``m.to_text()`` and dose tables."""

from __future__ import annotations

import json

import jax
import numpy as np
import pytest

import tenqsp as tq

jax.config.update("jax_enable_x64", True)

TOL = dict(rtol=1e-10, atol=1e-12)
BACKENDS = ("scipy", "jax")
K = 0.2  # CL / V

ONE = """
model one
param CL = 2
param V = 10
param D1 = 3
param R1 = 25
param tlag = 0.5
param F = 0.8
compartment centr
d_t(centr) = -CL/V*centr
duration centr = D1
rate centr = R1
observable C = centr/V
"""

LAGGED = """
model lagged
param CL = 2
param V = 10
param D1 = 3
param tlag = 0.5
param F = 0.8
compartment centr
d_t(centr) = -CL/V*centr
duration centr = D1
lag centr = tlag
bioavailability centr = F
observable C = centr/V
"""

ORAL = """
model oral
param CL = 2
param V = 10
param ka = 1
param D1 = 3
compartment depot
compartment centr
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
dose depot at t=0 to 144 every 12: 100 steady
dose centr at t=0 to 72 every 12: 50 over 2
dose centr at t=150: 100 over D1
reset at t=180
dose depot at t=200 to 224 every 12: 100 steady add
observable C = centr/V
"""


@pytest.fixture(scope="module")
def one():
    return tq.Model.from_text(ONE)


@pytest.fixture(scope="module")
def lagged():
    return tq.Model.from_text(LAGGED)


@pytest.fixture(scope="module")
def oral():
    return tq.Model.from_text(ORAL)


def infused(t, amount, duration, start=0.0, k=K):
    """Amount in a one-compartment model after an infusion of ``amount`` over ``duration``
    from ``start`` (zero before)."""
    t = np.asarray(t, dtype=float) - start
    rate = amount / duration
    during = rate / k * (1 - np.exp(-k * np.clip(t, 0, None)))
    after = rate / k * (1 - np.exp(-k * duration)) * np.exp(-k * (t - duration))
    return np.where(t <= 0, 0.0, np.where(t <= duration, during, after))


def steady_trough(amount, duration, tau, k=K):
    """The amount just before a dose, an infusion of ``amount`` over ``duration`` given every
    ``tau`` forever."""
    rate = amount / duration
    end = rate / k * (1 - np.exp(-k * duration)) / (1 - np.exp(-k * tau))
    return end * np.exp(-k * (tau - duration))


T = [1.0, 2.0, 2.5, 5.0, 10.0]  # (no output at an infusion's end: the derivative has a kink)


# ------------------------------------------------------------------------ the regimen


def test_infusion_with_model_duration_or_rate():
    r = tq.infusion("centr", amount=100, duration="model", start=2)
    (f,) = r.infusions
    assert (f.model, f.total, f.amount, f.duration, f.rate) == ("duration", 100, 100, None, None)
    assert "duration set by the model" in repr(r)
    r = tq.infusion("centr", amount=100, rate="model", start=0, every=12, n=3, steady=True)
    assert [f.model for f in r.infusions] == ["rate"] * 3 and r.infusions[0].steady == "replace"
    assert tq.Regimen.from_list(json.loads(json.dumps(r.to_list()))) == r
    with pytest.raises(ValueError, match="known only when the model is run"):
        _ = r.infusions[0].stop


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(amount=100, duration="model", rate=5), "takes amount= and nothing else"),
        (dict(duration="model", rate="model", amount=1), "takes amount= and nothing else"),
        (dict(duration="model"), "takes amount="),
        (dict(rate="model", amount=0), "amount > 0"),
        (dict(amount=100, duration="modle"), "'model'"),
    ],
)
def test_infusion_model_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        tq.infusion("centr", **kw)


def test_dose_table_reads_rate_minus_one_and_minus_two():
    table = {
        "TIME": [0, 0, 24],
        "AMT": [100, 100, 50],
        "CMT": ["centr"] * 3,
        "RATE": [-2, -1, -2],
        "II": [0, 0, 12],
        "ADDL": [0, 0, 2],
        "SS": [0, 0, 1],
    }
    expected = (
        tq.infusion("centr", amount=100, duration="model")
        + tq.infusion("centr", amount=100, rate="model")
        + tq.infusion("centr", amount=50, duration="model", start=24, every=12, n=3, steady=True)
    )
    assert tq.regimen_from_table(table) == expected


@pytest.mark.parametrize(
    ("row", "match"),
    [({"RATE": -3}, "RATE -3"), ({"RATE": -1, "DUR": 2}, "leave DUR out")],
)
def test_dose_table_refusals(row, match):
    base = {"TIME": 0, "AMT": 100, "CMT": "centr", **row}
    with pytest.raises(ValueError, match=match):
        tq.regimen_from_table({k: [v] for k, v in base.items()})


# ------------------------------------------------------------------------ solves


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_duration_and_rate_closed_form(one, backend):
    sol = one.solve((0, 12), times=T, backend=backend, **TOL,
                    regimen=tq.infusion("centr", amount=100, duration="model"))  # fmt: skip
    assert np.allclose(sol.states["centr"].ravel(), infused(T, 100, 3), rtol=1e-7)
    sol = one.solve((0, 12), times=T, backend=backend, params={"D1": 4.5}, **TOL,
                    regimen=tq.infusion("centr", amount=100, duration="model"))  # fmt: skip
    assert np.allclose(sol.states["centr"].ravel(), infused(T, 100, 4.5), rtol=1e-7)
    sol = one.solve((0, 12), times=T, backend=backend, **TOL,
                    regimen=tq.infusion("centr", amount=100, rate="model", start=1))  # fmt: skip
    assert np.allclose(sol.states["centr"].ravel(), infused(T, 100, 4, start=1), rtol=1e-7)
    assert sol.infusions == [(1.0, 5.0, "centr", 25.0)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_duration_with_lag_and_bioavailability(lagged, backend):
    reg = tq.infusion("centr", amount=100, duration="model", start=1)
    sol = lagged.solve((0, 12), times=T, backend=backend, regimen=reg, **TOL)
    expected = infused(T, 0.8 * 100, 3, start=1.5)
    assert np.allclose(sol.states["centr"].ravel(), expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_duration_errors(one, backend):
    with pytest.raises(ValueError, match="must be > 0"):
        one.solve((0, 12), backend=backend, params={"D1": 0},
                  regimen=tq.infusion("centr", amount=100, duration="model"))  # fmt: skip
    m = tq.Model.from_text(LAGGED)
    with pytest.raises(ValueError, match="sets no rate there"):
        m.solve((0, 12), backend=backend, regimen=tq.infusion("centr", amount=1, rate="model"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_state_with_model_duration(one, backend):
    reg = tq.infusion("centr", amount=100, duration="model", start=0, every=12, n=3, steady=True)
    sol = one.solve((0, 36), times=[tq.before(0), tq.before(12), tq.before(24)], regimen=reg,
                    backend=backend, **TOL)  # fmt: skip
    assert np.allclose(sol.states["centr"].ravel(), steady_trough(100, 3, 12), rtol=1e-7)
    with pytest.raises(ValueError, match="duration set by the model"):
        one.solve((0, 36), regimen=reg, params={"D1": 13}, backend=backend)
    reg = tq.infusion("centr", amount=100, rate="model", start=0, every=12, n=2, steady=True)
    sol = one.solve((0, 24), times=[tq.before(12)], regimen=reg, backend=backend, **TOL)
    assert np.allclose(sol.states["centr"].ravel(), steady_trough(100, 4, 12), rtol=1e-7)


def test_pre_run_with_model_duration(one):
    sim = one.simulator(outputs=["C"], **TOL)
    reg = tq.infusion("centr", amount=100, duration="model", start=0, every=12, n=2)
    pre = sim.pre_run(tq.Scenario(regimen=reg), until="steady")
    assert np.isclose(pre.y[0], steady_trough(100, 3, 12), rtol=1e-5)


# ------------------------------------------------------------------------ derivatives


@pytest.mark.parametrize("derivatives", ["forward", "reverse"])
def test_derivative_of_model_duration(one, derivatives):
    sim = one.simulator(outputs=["C"], **TOL)
    sc = tq.Scenario(regimen=tq.infusion("centr", amount=100, duration="model"), times=T)
    f = sim.function(sc, wrt=["D1", "CL"], derivatives=derivatives)
    assert np.allclose(np.asarray(f(f.x0)["C"]), infused(T, 100, 3) / 10, rtol=1e-7)
    J = np.asarray(jax.jacobian(lambda x: f(x)["C"])(f.x0))
    h = 1e-6
    fd = (infused(T, 100, 3 + h) - infused(T, 100, 3 - h)) / (2 * h) / 10
    assert np.allclose(J[:, 0], fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("derivatives", ["forward", "reverse"])
def test_derivative_of_model_rate_and_amount(one, derivatives):
    sim = one.simulator(outputs=["C"], **TOL)
    sc = tq.Scenario(regimen=tq.infusion("centr", amount=100, rate="model", start=0.7), times=T)
    f = sim.function(sc, wrt=["R1", "infusion 1 amount", "infusion 1 start"],
                     derivatives=derivatives)  # fmt: skip
    J = np.asarray(jax.jacobian(lambda x: f(x)["C"])(f.x0))

    def c(rate=25.0, amount=100.0, start=0.7):
        return infused(T, amount, amount / rate, start=start) / 10

    h = 1e-5
    for j, kw in enumerate(("rate", "amount", "start")):
        v = {"rate": 25.0, "amount": 100.0, "start": 0.7}[kw]
        fd = (c(**{kw: v + h}) - c(**{kw: v - h})) / (2 * h)
        assert np.allclose(J[:, j], fd, rtol=1e-5, atol=1e-8), kw


def test_model_rates_wrt_refusals(one):
    sim = one.simulator(outputs=["C"])
    sc = tq.Scenario(regimen=tq.infusion("centr", amount=100, duration="model"), times=T)
    for w in ("infusion 1 duration", "infusion 1 rate"):
        with pytest.raises(ValueError, match="set by the model"):
            sim.function(sc, wrt=[w])


def test_steady_state_derivative_with_model_duration(one):
    sim = one.simulator(outputs=["C"], **TOL)
    reg = tq.infusion("centr", amount=100, duration="model", start=0, every=12, n=2, steady=True)
    f = sim.function(tq.Scenario(regimen=reg, times=[tq.before(0), 5.0]), wrt=["D1"])
    J = np.asarray(jax.jacobian(lambda x: f(x)["C"])(f.x0))
    h = 1e-5
    fd = (steady_trough(100, 3 + h, 12) - steady_trough(100, 3 - h, 12)) / (2 * h) / 10
    assert np.isclose(J[0, 0], fd, rtol=1e-5)


def test_native_and_stacked_refused(one):
    sim = one.simulator(outputs=["C"])
    scs = [
        tq.Scenario(regimen=tq.infusion("centr", amount=a, duration="model"), times=T)
        for a in (100, 200)
    ]
    with pytest.raises(ValueError, match="duration or rate the model sets"):
        sim.function(scs, wrt=["CL"], batch="stacked")
    with pytest.raises(ValueError, match="duration or rate the model sets"):
        sim.function(scs, wrt=["CL"], backend="native")
    fs = sim.function(scs, wrt=["CL"])  # vmap
    out = np.asarray(fs(fs.x0)["C"])
    assert np.allclose(out[1], 2 * out[0], rtol=1e-6)


# ------------------------------------------------------------------------ model files


def test_text_round_trip(oral):
    text = oral.to_text()
    for line in (
        "dose depot at t=0 to 144 every 12: 100 steady",
        "dose centr at t=0, 12, 24, 36, 48, 60, 72: 50 over 2",
        "dose centr at t=150: 100 over D1",
        "reset at t=180",
        "dose depot at t=200 to 224 every 12: 100 steady add",
    ):
        assert line in text
    again = tq.Model.from_text(text)
    assert again.to_ir() == oral.to_ir() and again.to_text() == text
    assert tq.ModelIR.from_json(oral.to_ir().to_json()) == oral.to_ir()
    one = tq.Model.from_text(ONE)
    assert "duration centr = D1" in one.to_text() and "rate centr = R1" in one.to_text()
    assert tq.Model.from_text(one.to_text()).to_ir() == one.to_ir()
    single = tq.Model.from_text(ONE + "dose centr at t=0 to 0 every 24: 10 over D1 steady\n")
    assert "at t=0 to 0 every 24: 10 over D1 steady" in single.to_text()
    assert tq.Model.from_text(single.to_text()).to_ir() == single.to_ir()


def test_model_doses_as_regimen(oral):
    reg = (
        tq.bolus("depot", 100, start=0, every=12, n=13, steady=True)
        + tq.infusion("centr", amount=50, duration=2, times=[0, 12, 24, 36, 48, 60, 72])
        + tq.reset(at=180)
        + tq.bolus("depot", 100, start=200, every=12, n=3, steady="add")
    )
    times = [tq.before(0), 10.0, 151.0, 179.0, 181.0, 230.0]
    for backend in BACKENDS:
        mine = oral.solve((0, 240), times=times, backend=backend, **TOL)
        # the infusion over D1 as a regimen: its duration from the model's D1
        D1 = tq.Model.from_text(ORAL.replace("dose centr at t=150: 100 over D1", "")
                                + "duration centr = D1\n")  # fmt: skip
        theirs = D1.solve((0, 240), times=times, backend=backend, **TOL,
                          regimen=reg + tq.infusion("centr", amount=100, duration="model",
                                                    start=150))  # fmt: skip
        assert np.allclose(mine.y, theirs.y, rtol=1e-8, atol=1e-10)
    assert mine.states["centr"].ravel()[4] == 0  # just after the reset at 180


def test_model_file_infusion_closed_form():
    m = tq.Model.from_text(ONE + "dose centr at t=1: 100 over 4\n")
    for backend in BACKENDS:
        sol = m.solve((0, 12), times=T, backend=backend, **TOL)
        assert np.allclose(sol.states["centr"].ravel(), infused(T, 100, 4, start=1), rtol=1e-7)


@pytest.mark.parametrize("derivatives", ["forward", "reverse"])
def test_model_file_over_formula_derivative(derivatives):
    m = tq.Model.from_text(ONE + "dose centr at t=0: 100 over D1\n")
    sim = m.simulator(outputs=["C"], **TOL)
    f = sim.function(tq.Scenario(times=T), wrt=["D1"], derivatives=derivatives)
    J = np.asarray(jax.jacobian(lambda x: f(x)["C"])(f.x0))
    h = 1e-6
    fd = (infused(T, 100, 3 + h) - infused(T, 100, 3 - h)) / (2 * h) / 10
    assert np.allclose(J[:, 0], fd, rtol=1e-5, atol=1e-8)


def test_a_regimen_replaces_the_model_files_doses_and_resets(oral):
    sol = oral.solve((0, 240), times=[181.0], regimen=tq.bolus("centr", 1e20, times=[0]))
    assert sol.states["centr"].ravel()[0] > 1e2  # no reset at 180


def test_dose_amount_parameter_refused_in_function():
    m = tq.Model.from_text(ONE + "param D = 100\ndose centr at t=0: D over 2\n")
    sim = m.simulator(outputs=["C"])
    with pytest.raises(ValueError, match="sets an amount of the model's doses"):
        sim.function(tq.Scenario(times=T), wrt=["D"])
    sol = m.solve((0, 12), times=T, params={"D": 50}, **TOL)
    assert np.allclose(sol.states["centr"].ravel(), infused(T, 50, 2), rtol=1e-7)


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("dose centr at t=0: 100 steady", "repeats every dosing interval"),
        ("duration centr = -1", "must be > 0"),
        ("dose centr at t=0: 100 over centr", "centr"),
        ("reset at 48", "reset at t=48"),
    ],
)
def test_model_file_refusals(line, match):
    with pytest.raises(ValueError, match=match):
        tq.Model.from_text(ONE.replace("duration centr = D1\n", "") + line + "\n")


def test_explain_mentions_them(oral):
    text = tq.Model.from_text(ONE + "dose centr at t=0: 100 over D1\n").explain()
    assert "infused over D1" in text and "each lasts D1" in text and "each runs at R1" in text
    assert "Resets: at t = 180" in oral.explain()


@pytest.mark.parametrize("steady", [None, True], ids=["plain", "steady"])
@pytest.mark.parametrize("set_by", ["duration", "rate"])
def test_second_derivatives(one, set_by, steady):
    """jax.hessian through an infusion whose duration (rate) the model sets, alone and at
    steady state: against central differences of the gradient (outputs away from the
    infusion's end, where the outputs have a kink)."""
    import jax.numpy as jnp

    rep = {"start": 0, "every": 12, "steady": True} if steady else {"times": [0]}
    reg = tq.infusion("centr", amount=100, **{set_by: "model"}, **rep)
    sim = one.simulator(outputs=["C"], **TOL)
    names = ["CL", "V", "D1" if set_by == "duration" else "R1"]
    f = sim.function(tq.Scenario(regimen=reg, times=(1, 5, 9)), wrt=names)
    loss = lambda x: jnp.sum(f(x)["C"] ** 2)  # noqa: E731
    H = np.asarray(jax.hessian(loss)(f.x0))
    g, x0 = jax.grad(loss), np.asarray(f.x0)
    fd = np.column_stack([
        (np.asarray(g(x0 + h * e)) - np.asarray(g(x0 - h * e))) / (2 * h)
        for e, h in zip(np.eye(3), 1e-5 * x0, strict=True)
    ])  # fmt: skip
    np.testing.assert_allclose(H, fd, rtol=1e-5, atol=1e-6 * np.abs(H).max())
