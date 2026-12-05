# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""State-triggered events (docs/design/state_events.md): notation, model description,
validation and reports (step E1)."""

import numpy as np
import pytest

import tenqsp as tq
from tenqsp.canonical import differences
from tenqsp.ir import IR_VERSION, ModelIR
from tenqsp.validate import ModelError

ON_DEMAND = """
model on_demand
param mu=0.8, K=1e10, kmax=3, EC50=1, ke=0.25
param Bimm=1e7, Btreat=1e8, dose=5
param kimm=0, doses=0, tdiag=0

d_t(B) = mu*B*(1 - B/K) - kmax*C/(EC50 + C)*B - kimm*B
d_t(C) = -ke*C
B(0) = 1e5

event immune when B > Bimm:      # switches on and stays on
    kimm = 0.4

event treat when B > Btreat:
    C = C + dose
    doses = doses + 1

event diagnosis once when B > Btreat:
    tdiag = t

when B < 10 and C > 0.1:
    C = 0
"""


def on_demand_python():
    m = tq.Model("on_demand")
    mu, K, kmax, EC50, ke = (
        m.param(n, v) for n, v in [("mu", 0.8), ("K", 1e10), ("kmax", 3), ("EC50", 1), ("ke", 0.25)]
    )
    Bimm, Btreat, dose = m.param("Bimm", 1e7), m.param("Btreat", 1e8), m.param("dose", 5)
    kimm, doses, tdiag = m.param("kimm", 0), m.param("doses", 0), m.param("tdiag", 0)
    B, C = m.compartment("B"), m.compartment("C")
    m.ode(B, mu * B * (1 - B / K) - kmax * C / (EC50 + C) * B - kimm * B)
    m.ode(C, -ke * C)
    m.init(B, 1e5)
    m.when(B > Bimm, {kimm: 0.4}, name="immune")
    m.when(B > Btreat, {C: C + dose, doses: doses + 1}, name="treat")
    m.when(B > Btreat, {tdiag: "t"}, name="diagnosis", once=True)
    m.when((B < 10) & (C > 0.1), {C: 0})
    return m


def test_the_notation_and_the_python_api_give_the_same_events():
    a = tq.Model.from_text(ON_DEMAND).to_ir()
    b = on_demand_python().to_ir()
    assert differences(a, b) == []
    assert [e.name for e in a.events] == ["immune", "treat", "diagnosis", "event4"]
    treat = a.events[1]
    assert treat.condition == "B > Btreat" and treat.once is False
    assert treat.assign == (("C", "C + dose"), ("doses", "doses + 1"))
    assert a.events[2].once is True and a.events[2].assign == (("tdiag", "t"),)


def test_text_and_ir_round_trips():
    m = tq.Model.from_text(ON_DEMAND)
    ir = m.to_ir()
    assert ir.ir_version == IR_VERSION
    again = ModelIR.from_json(ir.to_json())
    assert again == ir and again.content_hash() == ir.content_hash()
    text = m.to_text()
    assert "event treat when B > Btreat:\n    C = C + dose\n    doses = doses + 1" in text
    assert "event diagnosis once when B > Btreat:" in text
    assert "\nwhen B < 10 and C > 0.1:\n    C = 0" in text  # named by its position: no name
    assert tq.Model.from_text(text).to_ir() == ir
    assert tq.Model.from_ir(ir).to_ir() == ir


def test_files_of_version_0_12_load_without_events():
    d = tq.Model.from_text(ON_DEMAND.split("event immune")[0]).to_ir().to_dict()
    d["ir_version"] = "0.12"
    d.pop("events")
    assert ModelIR.from_dict(d).events == ()


def test_slices_and_fields_as_targets():
    text = """
model strains
axis s categorical [S, R]
axis a in [0, 1] n=4
field B(s)
field I(a)
param k[s] = {S: 1, R: 0.5}
d_t(B) = k[s]*B
d_t(I) = -I
B(0) = 1
I(0) = 1
total = sum_s(B)
when total > 100:
    B[s=S] = 0
    I = I/2
"""
    m = tq.Model.from_text(text)
    e = m.to_ir().events[0]
    assert e.assign == (("B", "0"), ("I", "I/2")) and e.where == ((("s", "S"),), ())
    assert tq.Model.from_text(m.to_text()).to_ir() == m.to_ir()
    py = tq.Model.from_text(text.split("when")[0])
    py.when(py["total"] > 100, {py["B"].at(s="S"): 0, py["I"]: py["I"] / 2})
    assert py.to_ir().events == m.to_ir().events


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ("when B == 0:\n    C = 0", "uses ==: a solver never lands exactly on a value"),
        ("when B != 0:\n    C = 0", "uses !="),
        ("when 1 > 0:\n    C = 0", "never changes"),
        ("when B > 1:\n    E = 0", "'E' is not declared"),
        ("when B > 1:\n    d_t(C) = 0", "equations d_t(X) = … are never inside one"),
        ("when B > 1:", "an event needs at least one assignment"),
        ("when B > 1:\n    C = 0\n    C = 1", "'C' is set twice in one event"),
        ("when B > 1:\n    mu = 0\nC(0) = mu", "'mu' is assigned in this event and also used in"),
        ("when B > 1: C = 0", "put each assignment of an event on its own indented line"),
        ("when B > 1:\n    when C > 1:\n        C = 0", "cannot hold another event"),
        ("event treat when B > 1:\n    C = 0", "already used"),
    ],
)
def test_events_are_checked(event, message):
    with pytest.raises((tq.NotationError, ModelError)) as e:
        tq.Model.from_text(ON_DEMAND + event)
    assert message in str(e.value)


def test_a_condition_that_differs_cell_by_cell_is_refused():
    m = tq.Model("cells")
    s = m.axis("s", labels=["S", "R"])
    B = m.field("B", axes=[s])
    m.reaction(B, B)
    m.init(B, 1.0)
    m.when(B > 10, {B: 0})
    with pytest.raises(ModelError, match="needs one true/false value for the whole model"):
        m.validate()


def test_the_python_api_refuses_what_it_cannot_store():
    m = on_demand_python()
    B, C = m["B"], m["C"]
    with pytest.raises(TypeError, match="the condition must be one comparison"):
        m.when(B + 1, {C: 0})
    with pytest.raises(TypeError, match="give the assignments as a mapping"):
        m.when(B > 1, [(C, 0)])
    with pytest.raises(ValueError, match="already used"):
        m.when(B > 1, {C: 0}, name="treat")
    with pytest.raises(TypeError, match="expected True or False"):
        m.when(B > 1, {C: 0}, once="yes")


def test_reports_list_the_events():
    m = tq.Model.from_text(ON_DEMAND)
    latex = m.to_latex()
    assert r"\text{when } B > \mathrm{Btreat}\text{ (once)} &: \mathrm{tdiag} \leftarrow t" in latex
    text = str(m.explain())
    assert "treat: when B > Btreat, set C = C + dose; doses = doses + 1" in text
    assert "diagnosis: when B > Btreat, once only, set tdiag = t" in text


def test_a_group_an_event_sets_counts_as_fed():
    from tenqsp.validate import fed_from_outside

    m = tq.Model("g")
    B = m.compartment("B", init=100.0)
    m.ode(B, -B)
    m.extinction(B, threshold=1.0, name="g")
    assert fed_from_outside(m.to_ir()) == {"g": False}
    m.when(m["B"] < 50, {B: B + 10})
    assert fed_from_outside(m.to_ir()) == {"g": True}


# --------------------------------------------------------------------------- solving (scipy)
DIVISION = """
model div
param r=0.5, n=0
d_t(B) = r*B
B(0) = 1
event divide when B > 2:
    B = B/2
    n = n + 1
"""

TIMER = """
model timer
param PTH=0
d_t(X) = 1
X(0) = 0
when X > 2.5:
    PTH = PTH + 170
    X = 0
"""

ORDER = """
model a
param x=0, y=0, z=0
d_t(A) = 1
A(0) = 0
event first when A > 3:
    x = x + 1
event second when A > 3:
    y = x
event late when x > 0.5:
    z = 7
event never when A > -1:
    z = 100
event reset once when A > 5:
    A = 0
"""

DOSE_TRIGGER = """
model d
param fired=0
d_t(C) = -0.1*C
dose C at t=4: 10
when C > 5:
    fired = fired + 1
"""

FIELD_SLICE = """
model f
axis s categorical [S, R]
param g[s] = {S: 1, R: 0.5}
field B(s)
d_t(B) = g[s]*B
B(0) = 1
tot = sum_s(B)
when tot > 10:
    B[s=S] = B[s=S]/2
"""

TIME_SWITCH = """
model ts
param tsw=100
d_t(A) = (1 if t > tsw else 0)
A(0) = 0
once when t > 2:
    tsw = 5
"""

WITH_EXTINCTION = """
model x
d_t(B) = 0.1*B
B(0) = 5
extinction B below 1
when t > 3:
    B = B/100
"""

ENDLESS = """
model e
param p=0
d_t(A) = 1
A(0) = 0
event up when A > 1:
    p = 1
    A = 0
event down when A < 0.5:
    A = 2
"""

TIGHT = {"rtol": 1e-10, "atol": 1e-12}


def solve(text, span=(0, 10), **kw):
    return tq.Model.from_text(text).solve(span, times=np.linspace(*span, 11), **TIGHT, **kw)


def test_a_jump_at_the_exact_crossing_repeats_and_counts():
    """Cell division (BIOMD 196 shape): B grows at rate r and halves at 2, so it fires every
    ln 2 / r; a parameter counts the divisions; the ledger books each halving."""
    s = solve(DIVISION)
    times = np.array([t for t, _ in s.events])
    np.testing.assert_allclose(times, 2 * np.log(2) * np.arange(1, 8), rtol=1e-8)
    assert {nm for _, nm in s.events} == {"divide"} and s.stats["events"] == 7
    np.testing.assert_allclose(s["B"], np.exp(0.5 * s.t) / 2 ** s["n"], rtol=1e-8)
    assert list(s["n"]) == [0, 0, 1, 2, 2, 3, 4, 5, 5, 6, 7]
    assert s.ledger.kinds["B"]["event divide"] == "event"
    assert max(s.ledger.check().values()) < 1e-12


def test_a_timer_that_resets_itself():
    """BIOMD 612 shape: X counts time; at 2.5 a parameter steps up and X goes back to 0."""
    s = solve(TIMER)
    np.testing.assert_allclose([t for t, _ in s.events], [2.5, 5.0, 7.5], rtol=1e-9)
    assert list(s["PTH"]) == [0, 0, 0, 170, 170, 340, 340, 340, 510, 510, 510]


def test_order_cascades_once_and_not_at_the_start():
    s = solve(ORDER)
    names = [(round(t, 9), nm) for t, nm in s.events]
    assert names == [
        (3.0, "first"), (3.0, "second"), (3.0, "late"),  # second sees first; late cascades
        (5.0, "reset"),
        (8.0, "first"), (8.0, "second"),  # reset is once: no second reset at A = 5
    ]  # fmt: skip
    assert s["x"][-1] == 2 and s["y"][-1] == 2 and s["z"][-1] == 7  # never: true at t0


def test_a_dose_can_make_a_condition_true():
    m = tq.Model.from_text(DOSE_TRIGGER)
    s = m.solve((0, 10), times=np.arange(11.0), **TIGHT)
    assert s.events == [(4.0, "event1")] and list(s["fired"]) == [0] * 4 + [1] * 7


def test_a_slice_of_a_field_and_a_total():
    s = solve(FIELD_SLICE, (0, 3))
    t1 = s.events[0][0]
    assert np.exp(t1) + np.exp(0.5 * t1) == pytest.approx(10, rel=1e-7)  # to the solve
    np.testing.assert_allclose(s["B"][:, 1], np.exp(0.5 * s.t), rtol=1e-8)  # R untouched


def test_a_parameter_set_by_an_event_moves_a_condition_on_time():
    s = solve(TIME_SWITCH)
    np.testing.assert_allclose(s["A"], np.maximum(s.t - 5, 0), atol=1e-8)
    assert list(s["tsw"]) == [100, 100] + [5] * 9


def test_an_event_can_push_a_group_below_its_threshold():
    s = solve(WITH_EXTINCTION)
    assert [nm for _, nm in s.events] == ["event1"] and s.events[0][0] == pytest.approx(3.0)
    assert [(pytest.approx(3.0), "extinct_B")] == s.extinctions
    assert s["B"][3] == 0.0


def test_events_triggering_each_other_endlessly_are_an_error():
    with pytest.raises(tq.SolverError, match="Events trigger each other endlessly at t = 1"):
        solve(ENDLESS)


def test_outputs_and_the_on_demand_example():
    s = tq.Model.from_text(ON_DEMAND).solve((0, 72), times=np.linspace(0, 72, 73))
    names = [nm for _, nm in s.events]
    assert names[:3] == ["immune", "treat", "diagnosis"]
    assert s["doses"][-1] == names.count("treat") and s["tdiag"][-1] == s.events[1][0]
    params = [p.name for p in tq.Model.from_text(ON_DEMAND).to_ir().params]
    assert s.theta[params.index("doses")] == 0  # sol.theta: the run's own values
    assert max(s.ledger.check().values()) < 1e-9
    assert "doses" in s.to_xarray()


REDOSE = """
model redose
param CL=2, V=20, D=100, Cmin=1, n=0, tfirst=0
d_t(A) = -CL/V*A
A(0) = 100
event redose when A/V < Cmin:
    A = A + D
    n = n + 1
event trough once when A/V < Cmin:
    tfirst = t
"""


def test_events_due_at_one_moment_all_fire():
    """redose lifts A/V above Cmin at once; trough, due at the same moment, still fires (as
    SBML's persistent triggers). Redosing at the trough: every ln((Cmin + D/V)/Cmin)/k."""
    s = solve(REDOSE, (0, 100))
    k = 0.1
    first = np.log(5) / k
    times = [t for t, nm in s.events if nm == "redose"]
    np.testing.assert_allclose(times[0], first, rtol=1e-8)
    np.testing.assert_allclose(np.diff(times), np.log(6) / k, rtol=1e-8)
    assert s.events[1] == (times[0], "trough") and s["tfirst"][-1] == times[0]
    assert s["n"][-1] == len(times)


# --------------------------------------------------------------------------- JAX (step E3)
BOUNCE = """
model bounce
param r=1, n=0
d_t(x) = r
x(0) = 0.5
event up when x > 1:
    r = -1
    n = n + 1
event down when x < 0:
    r = 1
"""


@pytest.mark.parametrize("backend", ["scipy", "jax"])
def test_a_condition_that_touches_and_turns_back_fires_again(backend):
    """Each event turns x straight back from the level it crossed, so x bounces between 0
    and 1: from 0.5, up at t = 0.5, 2.5, 4.5, ..., down at 1.5, 3.5, ... A side held after a
    crossing must be released when the value goes back past the level, or the next crossing
    is missed."""
    m = tq.Model.from_text(BOUNCE)
    s = m.solve((0, 10), times=[10], backend=backend, **TIGHT)
    assert [nm for _, nm in s.events] == ["up", "down"] * 5
    np.testing.assert_allclose([t for t, _ in s.events], np.arange(0.5, 10, 1.0), rtol=1e-9)
    assert s["n"][-1] == 5


@pytest.mark.parametrize("backend", ["scipy", "jax"])
def test_a_run_that_starts_on_a_boundary(backend):
    """x(0) = 0 on the boundary of 'x < 0': x moves up away from it, so 'down' waits for x
    to come back (t = 2) and 'up' fires at t = 1 and 3."""
    m = tq.Model.from_text(BOUNCE.replace("x(0) = 0.5\n", ""))
    s = m.solve((0, 4), times=[4], backend=backend, **TIGHT)
    assert s.events == [(pytest.approx(1.0), "up"), (pytest.approx(2.0), "down"),
                        (pytest.approx(3.0), "up")]  # fmt: skip


SAME_ON_BOTH = [
    (DIVISION, (0, 10)), (TIMER, (0, 10)), (ORDER, (0, 10)), (DOSE_TRIGGER, (0, 10)),
    (FIELD_SLICE, (0, 3)), (TIME_SWITCH, (0, 10)), (WITH_EXTINCTION, (0, 10)),
    (ON_DEMAND, (0, 72)), (REDOSE, (0, 100)), (BOUNCE, (0, 10)),
]  # fmt: skip


@pytest.mark.parametrize("text, span", SAME_ON_BOTH, ids=[t.split()[1] for t, _ in SAME_ON_BOTH])
def test_the_jax_backend_fires_the_same_events_as_scipy(text, span):
    m = tq.Model.from_text(text)
    kw = {"times": np.linspace(*span, 11), **TIGHT}
    a, b = m.solve(span, **kw), m.solve(span, backend="jax", **kw)
    assert [nm for _, nm in a.events] == [nm for _, nm in b.events]
    np.testing.assert_allclose([t for t, _ in b.events], [t for t, _ in a.events], rtol=1e-8)
    for k in a.states:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-6, atol=1e-9)
    for k in a.parameters:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-9)
    assert [g for _, g in b.extinctions] == [g for _, g in a.extinctions]
    assert max(b.ledger.check().values()) < 1e-9


def test_events_triggering_each_other_endlessly_are_an_error_on_jax_too():
    with pytest.raises(tq.SolverError, match="Events trigger each other endlessly at t = 1"):
        tq.Model.from_text(ENDLESS).solve((0, 10), backend="jax")


TD_OF_T = """
model td
param mu=0.5, Bt=10, td=0, dose=2
d_t(B) = mu*B
d_t(X) = td - X
B(0) = 1
event mark once when B > Bt:
    td = t
    X = X + dose
"""


def derivatives_vs_differences(text, out, wrt, times, span, tol=TIGHT, mode="forward"):
    """d out / d wrt: derivatives through the events (JAX, ``mode``) against central
    differences of scipy solves at a tighter tolerance."""
    import jax
    import jax.numpy as jnp

    m = tq.Model.from_text(text)
    f = m.simulator(outputs=[out], **tol).function(
        tq.Scenario(times=times), wrt=wrt, derivatives=mode
    )
    x = jnp.asarray(f.x0)
    jac = jax.jacfwd if mode == "forward" else jax.jacrev
    got = np.asarray(jac(lambda v: f(v)[out])(x))
    base = dict(zip(wrt, np.asarray(f.x0), strict=True))
    want = []
    for name in wrt:
        h = 1e-6 * max(1.0, abs(base[name]))
        ends = [
            m.solve(span, times=times, params={**base, name: base[name] + e}, rtol=1e-12,
                    atol=1e-14)[out]
            for e in (h, -h)
        ]  # fmt: skip
        want.append((ends[0] - ends[1]) / (2 * h))
    return got, np.stack(want, axis=-1)


@pytest.mark.parametrize(
    "text, out, wrt, times, span",
    [
        (DIVISION.replace("n=0", "n=0, cap=2").replace("B > 2", "B > cap"), "B", ["r", "cap"],
         [0.5, 1.5, 3.0, 5.0, 9.0], (0, 10)),
        (TD_OF_T, "X", ["mu", "Bt", "dose"], [1.0, 5.0, 8.0], (0, 10)),
        (TIME_SWITCH.replace("tsw=100", "tsw=100, ton=2").replace("t > 2", "t > ton")
         .replace("tsw = 5", "tsw = ton + 3"), "A", ["ton"], [1.0, 4.0, 6.0, 9.0], (0, 10)),
    ],
    ids=["division", "time-of-event", "event-moves-a-switch"],
)  # fmt: skip
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivatives_through_events(text, out, wrt, times, span, mode):
    """The event time moves with the parameters (dt* = -dg / (dg/dt)); the jump is
    differentiated through (C = C + dose, td = t, a parameter that moves a switch). Reverse:
    the replay applies the recorded events at each segment's end (step E4)."""
    got, want = derivatives_vs_differences(text, out, wrt, times, span, mode=mode)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7 * np.max(np.abs(want)))


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivatives_of_the_on_demand_example(mode):
    """Up to 60 h (the treatment at 65 h is a near touch of Btreat: whether it fires
    depends on the tolerance)."""
    got, want = derivatives_vs_differences(
        ON_DEMAND,
        "C",
        ["mu", "Btreat", "dose", "ke"],
        [5.0, 12.0, 30.0, 60.0],
        (0, 72),
        tol={"rtol": 1e-9, "atol": 1e-6},
        mode=mode,
    )
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6 * np.max(np.abs(want)))


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_second_derivatives_through_events_are_refused(mode):
    import jax
    import jax.numpy as jnp

    sim = tq.Model.from_text(DIVISION).simulator(outputs=["B"], **TIGHT)
    f = sim.function(tq.Scenario(times=[1.0, 5.0]), wrt=["r"], derivatives=mode)

    def loss(v):
        return jnp.sum(f(v)["B"] ** 2)

    with pytest.raises(ValueError, match="events \\(when …: blocks\\)"):
        jax.hessian(loss)(jnp.asarray(f.x0))


def test_the_replay_gives_the_run_s_outputs():
    from tenqsp.backends import jax_replay

    cm = tq.Model.from_text(ON_DEMAND).compile()
    t = np.linspace(0, 72, 25)
    rec = jax_replay.record(cm, (0, 72), times=t, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jax_replay.replay(cm, rec)), rec.ys[:, : cm.n_states],
                               rtol=1e-12, atol=1e-12)  # fmt: skip


def test_the_native_backend_refuses_events():
    from tenqsp.backends.native.program import unsupported

    assert "events" in unsupported(tq.Model.from_text(ON_DEMAND).compile(), "forward")


@pytest.mark.parametrize("mode", [False, "forward", "reverse"])
def test_simulator_outputs_follow_the_parameters_events_set(mode):
    """Observables of a counter and of the time of the first trough, through sim.function:
    the values over time, and (closed form) t1 = V/CL ln(A0/(V Cmin)), so
    d t1/d CL = -t1/CL and d t1/d V = (ln(A0/(V Cmin)) - 1)/CL."""
    import jax
    import jax.numpy as jnp

    text = REDOSE + "observable doses = n\nobservable first = tfirst\nobservable C = A/V\n"
    m = tq.Model.from_text(text)
    times = [10.0, 40.0, 90.0]
    ref = m.solve((0, 100), times=times, **TIGHT)
    sim = m.simulator(outputs=["doses", "first", "C"], **TIGHT)
    f = sim.function(tq.Scenario(times=times), wrt=["CL", "V"], derivatives=mode)
    x = jnp.asarray(f.x0)
    out = f(x)
    np.testing.assert_array_equal(out["doses"], ref["n"])
    np.testing.assert_allclose(out["first"], ref["tfirst"], rtol=1e-9)
    if mode:
        jac = jax.jacfwd if mode == "forward" else jax.jacrev
        d = np.asarray(jac(lambda v: f(v)["first"])(x))[-1]
        t1 = 20 / 2 * np.log(5)
        np.testing.assert_allclose(d, [-t1 / 2, (np.log(5) - 1) / 2], rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(jac(lambda v: f(v)["doses"])(x)), 0.0)
