# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""A value held at the start of a one_way axis crossed at a speed other than 1.

``at a=0: I = k*B`` holds the density at age 0, so what enters per unit time is the speed
times k*B, while B loses k*B: material is made or lost at the boundary by the factor of the
speed. The flux form ``at a=0: I/tau = k*B`` is what a renewal means. The checker warns on
the first, at compile time too (it changes the results and nothing else shows it).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tenqsp as tq


def renewal(bc: str, speed: str = "1/tau", kind: str = "one_way") -> tq.Model:
    return tq.Model.from_text(f"""
model renew
axis a in [0, 1] n=40 kind={kind}
param k = 0.5, tau = 2
field I(a)
d_t(B) = -k*B
d_t(I) = -d_a(({speed})*I)
    at a=0: {bc}
    at a=1: outflow
B(0) = 1
""")


def renewal_warnings(m: tq.Model) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.simulate(times=np.linspace(0, 1, 3))
    return [str(w.message) for w in caught if "renewal of" in str(w.message)]


def test_a_density_at_the_start_of_a_one_way_axis_not_at_speed_1_is_warned():
    found = renewal_warnings(renewal("I = k*B"))
    assert len(found) == 1
    text = found[0]
    assert "holds the density of I" in text and "speed 1/tau" in text
    assert "'at a=0: I/tau = k*B'" in text  # the flux form, ready to paste
    assert "'at a=0: I/tau = (1/tau)*(k*B)'" in text  # a density meant: say it as a flux


@pytest.mark.parametrize(
    "bc, speed",
    [
        ("I/tau = k*B", "1/tau"),  # the flux: a renewal
        ("I/tau = (1/tau)*(k*B)", "1/tau"),  # a density meant, written as its flux
        ("I = k*B", "1"),  # at speed 1 the two coincide
    ],
)
def test_no_warning_for_a_flux_or_at_speed_1(bc, speed):
    assert renewal_warnings(renewal(bc, speed)) == []


def test_the_warning_is_in_the_report():
    report = tq.validate(renewal("I = k*B").to_ir(), raise_on_error=False)
    assert [i.level for i in report.issues if i.where.startswith("renewal of")] == ["warning"]


def test_what_leaves_the_compartment_arrives_only_with_the_flux_form():
    """The oracle: B's loss equals what is in I plus what left at a=1, with the flux form;
    with the density form it is off by the factor of the speed (1/tau = 0.5)."""
    times = np.linspace(0, 0.6, 4)  # long before anything reaches a=1 (tau = 2)

    def books(bc):
        m = renewal(bc)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = m.simulate(times=times, rtol=1e-10, atol=1e-13)
        lost = 1.0 - np.asarray(r["B"])
        held = np.asarray(r["I"]).sum(axis=-1) / 40  # cell averages times the width 1/40
        return lost[1:], held[1:]

    lost, held = books("I/tau = k*B")
    np.testing.assert_allclose(held, lost, rtol=1e-6)
    lost, held = books("I = k*B")
    np.testing.assert_allclose(held, 0.5 * lost, rtol=1e-6)
