# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Outputs read just before the doses at their time: ``at_dose="before"`` / ``"both"`` and
``tq.before(t)`` in times (a trough at a dose time, as a NONMEM sample row before its dose
row). Exact: the state at the dose junction before the dose, not a time shift."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenqsp as tq

jax.config.update("jax_enable_x64", True)

MODEL = """
model pk
param k=0.1, D=100
d_t(A) = -k*A
dose A at t=0: D
dose A at t=12: D
dose A at t=24: D
"""
K, D = 0.1, 100.0
TIGHT = {"rtol": 1e-11, "atol": 1e-12}


def closed(t, before):
    """A(t) with doses at 0, 12, 24: those up to t (strictly before t for a before row)."""
    doses = [td for td in (0.0, 12.0, 24.0) if td < t or (td == t and not before)]
    return sum(D * np.exp(-K * (t - td)) for td in doses)


def d_closed(t, before):
    doses = [td for td in (0.0, 12.0, 24.0) if td < t or (td == t and not before)]
    return sum(-(t - td) * D * np.exp(-K * (t - td)) for td in doses)


ROWS = {
    "after": ([0, 6, 12, 24], [False] * 4),
    "before": ([0, 6, 12, 24], [True] * 4),
    "both": ([0, 0, 6, 12, 12, 24, 24], [True, False, False, True, False, True, False]),
}


@pytest.mark.parametrize("backend", ["scipy", "jax"])
@pytest.mark.parametrize("mode", ["after", "before", "both"])
def test_solve_at_dose(backend, mode):
    m = tq.Model.from_text(MODEL)
    s = m.solve((0, 24), times=[0, 6, 12, 24], at_dose=mode, backend=backend, **TIGHT)
    t, bef = ROWS[mode]
    np.testing.assert_array_equal(s.t, t)
    want = [closed(ti, b) for ti, b in zip(t, bef, strict=True)]
    np.testing.assert_allclose(s["A"], want, rtol=1e-9)
    assert max(s.ledger.check().values()) < 1e-9
    doses = s.ledger.moved["A"]["doses"]
    np.testing.assert_array_equal(doses, [D * sum(td < ti or (td == ti and not b)
                                              for td in (0, 12, 24))
                                          for ti, b in zip(t, bef, strict=True)])  # fmt: skip


@pytest.mark.parametrize("backend", ["scipy", "jax"])
def test_marked_times_and_round_off(backend):
    """tq.before(12) before 12 gives the trough then the peak; a marked time within round-off
    of a dose time is the dose time (an arange grid does not miss the dose)."""
    m = tq.Model.from_text(MODEL)
    s = m.solve(
        (0, 24), times=[0, tq.before(12 - 1e-12), 12, tq.before(24)], backend=backend, **TIGHT
    )
    np.testing.assert_array_equal(s.t, [0, 12, 12, 24])
    np.testing.assert_allclose(
        s["A"], [closed(0, False), closed(12, True), closed(12, False), closed(24, True)],
        rtol=1e-9,
    )  # fmt: skip
    grid = np.arange(0, 12.0 + 1e-9, 0.1)  # 12 is 11.999999999999998 or so on the grid
    s = m.solve((0, 12), times=grid, at_dose="both", backend=backend, **TIGHT)
    assert s.t.size == grid.size + 2  # at 0 and at 12: before and after
    np.testing.assert_allclose(s["A"][-2:], [closed(12, True), closed(12, False)], rtol=1e-9)


def test_a_before_mark_after_its_plain_time_is_refused():
    m = tq.Model.from_text(MODEL)
    with pytest.raises(ValueError, match="trough, then the peak"):
        m.solve((0, 24), times=[0, 12, tq.before(12)])


def test_no_dose_there_is_the_plain_value_and_infusions_are_continuous():
    m = tq.Model.from_text("model inf\nparam k=0.1\nd_t(A) = -k*A\n")
    reg = tq.infusion("A", rate=10, start=2, duration=4)
    a = m.solve((0, 10), times=[2, 5, 6], regimen=reg, **TIGHT)
    b = m.solve((0, 10), times=[2, 5, 6], regimen=reg, at_dose="before", **TIGHT)
    np.testing.assert_allclose(a["A"], b["A"], rtol=1e-12, atol=1e-14)


def test_a_lag_moves_the_dose_and_the_rows_follow_its_arrival():
    m = tq.Model.from_text("model lagged\nparam k=0.1, tlag=0.5\nd_t(A) = -k*A\nlag A = tlag\n")
    reg = tq.bolus("A", 100, times=[0, 12])
    s = m.solve((0, 24), times=[12, 12.5], regimen=reg, at_dose="both", **TIGHT)
    np.testing.assert_array_equal(s.t, [12, 12.5, 12.5])  # 12: no dose arrives there
    np.testing.assert_allclose(s["A"][1], 100 * np.exp(-0.1 * 12), rtol=1e-9)
    np.testing.assert_allclose(s["A"][2], 100 * np.exp(-0.1 * 12) + 100, rtol=1e-9)


@pytest.mark.parametrize("mode", ["before", "both"])
@pytest.mark.parametrize("derivatives", [False, "forward", "reverse"])
def test_function_values_and_derivatives(mode, derivatives):
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["A"], at_dose=mode, **TIGHT)
    f = sim.function(tq.Scenario(times=[0, 6, 12, 24]), wrt=["k"], derivatives=derivatives)
    x = jnp.asarray(f.x0)
    t, bef = ROWS[mode]
    np.testing.assert_allclose(
        f(x)["A"], [closed(ti, b) for ti, b in zip(t, bef, strict=True)], rtol=1e-9
    )
    if derivatives:
        jac = jax.jacfwd if derivatives == "forward" else jax.jacrev
        got = np.asarray(jac(lambda v: f(v)["A"])(x))[:, 0]
        want = [d_closed(ti, b) for ti, b in zip(t, bef, strict=True)]
        np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-9)


def test_native_backend():
    pytest.importorskip("numba")
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["A"], at_dose="both", **TIGHT)
    fb = sim.function([tq.Scenario(times=[0, 6, 12, 24])], wrt=["k"], backend="native",
                      derivatives="forward")  # fmt: skip
    x = jnp.asarray(fb.x0)
    t, bef = ROWS["both"]
    np.testing.assert_allclose(
        fb(x)["A"][0], [closed(ti, b) for ti, b in zip(t, bef, strict=True)], rtol=1e-9
    )
    got = np.asarray(jax.jacfwd(lambda v: fb(v)["A"])(x)).ravel()
    np.testing.assert_allclose(
        got, [d_closed(ti, b) for ti, b in zip(t, bef, strict=True)], rtol=1e-7, atol=1e-9
    )


def test_batches_marks_and_scenario_json():
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["A"], **TIGHT)
    marked = tq.Scenario(times=[0, tq.before(12), 12, 24])
    plain = tq.Scenario(times=[0, 6, 12, 24])
    fb = sim.function([marked, plain], wrt=["k"])
    out = np.asarray(fb(jnp.asarray(fb.x0))["A"])
    np.testing.assert_allclose(out[0, 1], closed(12, True), rtol=1e-9)
    np.testing.assert_allclose(out[1, 1], closed(6, False), rtol=1e-9)
    b = sim.batch([marked, plain])
    np.testing.assert_allclose(b["A"][0, 1], closed(12, True), rtol=1e-9)
    again = tq.Scenario.from_dict(marked.to_dict())
    assert isinstance(again.times[1], tq.before) and again == marked
    with pytest.raises(ValueError, match="two at each dose"):
        m.simulator(outputs=["A"], at_dose="both").batch([plain])


EVENTS = """
model ev
param k=0.1, D=100, hits=0
d_t(A) = -k*A
dose A at t=0: D
dose A at t=12: D
event high when A > 120:
    hits = hits + 1
observable nh = hits
"""


@pytest.mark.parametrize("backend", ["scipy", "jax"])
def test_a_parameter_set_by_an_event_a_dose_starts(backend):
    """The 12 h dose takes A past 120 and fires the event: the row before the dose reads
    the parameter before the event, as it reads the state before the dose."""
    m = tq.Model.from_text(EVENTS)
    s = m.solve((0, 24), times=[0, 12, 24], at_dose="both", backend=backend, **TIGHT)
    assert s.events == [(pytest.approx(12.0), "high")]
    np.testing.assert_array_equal(s["hits"], [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(s["nh"], [0, 0, 0, 1, 1])
    assert max(s.ledger.check().values()) < 1e-9
    sim = m.simulator(outputs=["nh"], at_dose="both", **TIGHT)
    f = sim.function(tq.Scenario(times=[0, 12, 24]), wrt=["k"])
    np.testing.assert_array_equal(f(jnp.asarray(f.x0))["nh"], [0, 0, 0, 1, 1])
