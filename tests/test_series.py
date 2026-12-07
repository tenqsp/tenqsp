# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Parameters given over time (``tq.series``): the three conventions (NONMEM ``"next"``,
Monolix ``"previous"``, ``"linear"``) against closed forms, on both backends and through
simulator functions with derivatives, batches, scenario JSON and the refusals."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

import tenqsp as tq

jax.config.update("jax_enable_x64", True)

MODEL = """
model pk
param V=10, CL=1
d_t(A) = -CL/V*A
A(0) = 100
observable cl = CL
"""
TIGHT = {"rtol": 1e-11, "atol": 1e-12}
T = np.array([2.0, 5, 10, 15, 20, 30])
SERIES = {
    "next": tq.series([10, 20], [1, 3]),
    "previous": tq.series([10, 20], [1, 3], "previous"),
    "linear": tq.series([5, 15, 25], [1, 3, 2], "linear"),
}


def amount(s, V=10.0, times=T):
    """A(t) = 100 exp(-integral of CL / V): the integral by quadrature over the pieces."""
    knots = list(s.times)
    cleared = [quad(lambda u: float(s.at(u)), 0, t, points=knots, limit=200)[0] for t in times]
    return 100 * np.exp(-np.asarray(cleared) / V)


def test_values_at_times():
    """A value at a given time is that point's own value for every convention; between
    points 'next' takes the coming one, 'previous' the last one, 'linear' the line."""
    t = [0, 10, 15, 20, 40]
    np.testing.assert_array_equal(SERIES["next"].at(t), [1, 1, 3, 3, 3])
    np.testing.assert_array_equal(SERIES["previous"].at(t), [1, 1, 1, 3, 3])
    np.testing.assert_allclose(tq.series([0, 10], [0, 5], "linear").at([-1, 4, 12]), [0, 2, 5])


@pytest.mark.parametrize("backend", ["scipy", "jax"])
@pytest.mark.parametrize("kind", ["next", "previous", "linear"])
def test_solve(backend, kind):
    m = tq.Model.from_text(MODEL)
    s = m.solve((0, 30), times=T, params={"CL": SERIES[kind]}, backend=backend, **TIGHT)
    np.testing.assert_allclose(s["A"], amount(SERIES[kind]), rtol=1e-8)
    np.testing.assert_allclose(s["CL"], SERIES[kind].at(T), rtol=1e-12)  # over time
    np.testing.assert_allclose(s["cl"], SERIES[kind].at(T), rtol=1e-12)  # read by a formula
    assert max(s.ledger.check().values()) < 1e-9


@pytest.mark.parametrize("kind", ["next", "linear"])
@pytest.mark.parametrize("derivatives", [False, "forward", "reverse"])
def test_function_values_and_derivatives(kind, derivatives):
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["A", "cl"], **TIGHT)
    f = sim.function(tq.Scenario(times=T, params={"CL": SERIES[kind]}), wrt=["V"],
                     derivatives=derivatives)  # fmt: skip
    x = jnp.asarray(f.x0)
    out = f(x)
    np.testing.assert_allclose(out["A"], amount(SERIES[kind]), rtol=1e-8)
    np.testing.assert_allclose(out["cl"], SERIES[kind].at(T), rtol=1e-12)
    if derivatives:
        jac = jax.jacfwd if derivatives == "forward" else jax.jacrev
        got = np.asarray(jac(lambda v: f(v)["A"])(x))[:, 0]
        h = 1e-5
        want = (amount(SERIES[kind], 10 + h) - amount(SERIES[kind], 10 - h)) / (2 * h)
        np.testing.assert_allclose(got, want, rtol=1e-5)


def test_batches_mix_series_and_numbers():
    """Scenarios with series of different lengths and kinds, and one with a number, share
    one build; each gets its own result."""
    m = tq.Model.from_text(MODEL)
    scs = [
        tq.Scenario(times=T, params={"CL": SERIES["next"]}),
        tq.Scenario(times=T, params={"CL": 2.0}),
        tq.Scenario(
            times=T, params={"CL": tq.series([1, 4, 9, 16, 25], [1, 2, 1, 2, 1], "previous")}
        ),  # fmt: skip
        tq.Scenario(times=T, params={"CL": SERIES["linear"]}),
    ]
    want = [m.solve((0, 30), times=T, params=sc.params, **TIGHT)["A"] for sc in scs]
    sim = m.simulator(outputs=["A"], **TIGHT)
    f = sim.function(scs, wrt=["V"], derivatives="forward")
    np.testing.assert_allclose(f(jnp.asarray(f.x0))["A"], np.array(want), rtol=1e-8)
    np.testing.assert_allclose(sim.batch(scs)["A"], np.array(want), rtol=1e-6)


def test_scenario_json():
    sc = tq.Scenario(times=[1, 2], params={"CL": SERIES["linear"], "V": 3})
    again = tq.Scenario.from_dict(json.loads(json.dumps(sc.to_dict())))
    assert again == sc and isinstance(again.params["CL"], tq.series)


def test_refusals():
    with pytest.raises(ValueError, match="strictly increasing"):
        tq.series([0, 0], [1, 2])
    with pytest.raises(ValueError, match="one value per time"):
        tq.series([0, 1], [1])
    with pytest.raises(ValueError, match="interpolate must be"):
        tq.series([0], [1], "spline")
    m = tq.Model.from_text(
        "model m\nparam V=10, CL=1, D=100, tl=0.5\ncompartment plasma volume=V\n"
        "d_t(plasma) = -CL/V*plasma\ndose plasma at t=0: D\nlag plasma = tl\n"
    )
    for name, what in (("V", "volume"), ("D", "dose"), ("tl", "lag")):
        with pytest.raises(ValueError, match=f"read once per run, by .*{what}"):
            m.solve((0, 10), params={name: tq.series([1, 2], [1, 2])})
    ev = tq.Model.from_text(
        "model e\nparam k=1\nd_t(x) = -k*x\nx(0) = 1\nevent low when x < 0.5:\n    k = 0\n"
    )
    with pytest.raises(ValueError, match="set by an event"):
        ev.solve((0, 10), params={"k": tq.series([1, 2], [1, 2])})
    sc = tq.Scenario(times=T, params={"CL": SERIES["next"]})
    sim = tq.Model.from_text(MODEL).simulator(outputs=["A"])
    with pytest.raises(ValueError, match="given over time"):
        sim.function([sc, sc], wrt=["V"], batch="stacked", derivatives="forward")
    pytest.importorskip("numba")
    with pytest.raises(ValueError, match="given over time"):
        sim.function([sc], wrt=["V"], backend="native", derivatives="forward")


DOSED = """
model pk
param k=0.1, D=100
d_t(A) = -k*A
observable kk = k
dose A at t=0: D
dose A at t=12: D
"""


@pytest.mark.parametrize("backend", ["scipy", "jax"])
@pytest.mark.parametrize("kind", ["next", "previous"])
def test_with_rows_before_a_dose(backend, kind):
    """A series changing at a dose time, read before and after the dose there: the state
    differs by the dose, the parameter shows that point's own value on both rows (a dose
    does not change it)."""
    k = tq.series([12, 18], [0.1, 0.3], kind)
    times = [0, 0, 6, 12, 12, 15, 18, 24]
    bef = [True, False, False, True, False, False, False, False]

    def want(t, before):
        doses = [td for td in (0.0, 12.0) if td < t or (td == t and not before)]
        return sum(100 * np.exp(-quad(lambda u: float(k.at(u)), td, t, points=[12, 18])[0])
                   for td in doses)  # fmt: skip

    m = tq.Model.from_text(DOSED)
    s = m.solve((0, 24), times=[0, 6, 12, 15, 18, 24], at_dose="both", params={"k": k},
                backend=backend, **TIGHT)  # fmt: skip
    np.testing.assert_array_equal(s.t, times)
    np.testing.assert_allclose(s["A"], [want(t, b) for t, b in zip(times, bef, strict=True)],
                               rtol=1e-8)  # fmt: skip
    np.testing.assert_allclose(s["kk"], k.at(times), rtol=1e-12)
    assert max(s.ledger.check().values()) < 1e-9
    sim = m.simulator(outputs=["A", "kk"], at_dose="both", **TIGHT)
    f = sim.function(tq.Scenario(times=[0, 6, 12, 15, 18, 24], params={"k": k}), wrt=["D"],
                     derivatives="forward")  # fmt: skip
    out = f(jnp.asarray(f.x0))
    np.testing.assert_allclose(out["A"], s["A"], rtol=1e-8)
    np.testing.assert_allclose(out["kk"], k.at(times), rtol=1e-12)


@pytest.mark.parametrize("steady", [False, True])
def test_wrt_a_parameter_given_over_time_is_refused(steady):
    """A derivative with respect to a parameter that the scenario gives over time is not
    defined (the series sets it at every time): refused when the function is built, for one
    scenario, a list of them (also stacked or native) and sensitivities; the other
    parameters are still fine."""
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["A"], **TIGHT)
    reg = tq.bolus("A", 100, start=0, every=12, n=2, steady=True) if steady else tq.Regimen()
    ser = tq.Scenario(times=T, params={"CL": SERIES["next"]}, regimen=reg)
    flat = tq.Scenario(times=T, params={"CL": 1.5}, regimen=reg, name="flat")
    with pytest.raises(ValueError, match=r"'CL' is given over time \(tq.series\) in this scenario"):
        sim.function(ser, wrt=["V", "CL"])
    with pytest.raises(ValueError, match="not supported yet"):
        sim.function(ser, wrt="CL", derivatives=False)
    with pytest.raises(ValueError, match="given over time"):
        sim.sensitivity(ser, wrt=["CL"])
    named = ser.replace(name="falling")
    for kw in ({}, {"batch": "stacked"}, {"backend": "native"}):
        with pytest.raises(
            ValueError, match=r"'CL' is given over time .* scenario 2 \('falling'\)"
        ):
            sim.function([flat, named], wrt=["CL"], **kw)
    # a list where no scenario gives it over time, and the other parameters, still work
    sim.function([flat, flat], wrt=["CL"], check=False)
    f = sim.function(ser, wrt=["V"])
    np.testing.assert_allclose(np.asarray(f(f.x0)["A"]), sim(ser)["A"], rtol=1e-7)
