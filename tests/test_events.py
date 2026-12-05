# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""State-triggered events (docs/design/state_events.md): notation, model description,
validation and reports (step E1)."""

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


def test_solving_is_refused_until_the_backends_have_events():
    m = tq.Model.from_text(ON_DEMAND)
    with pytest.raises(NotImplementedError, match="does not solve them yet"):
        m.solve((0, 10))
