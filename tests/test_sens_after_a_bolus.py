# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Derivatives just after a bolus, where the derivative carried starts from exactly 0.

A drug dosed into an empty compartment (C = 0 before) acting on a large population: d B /
d EC50 is 0 until the dose and then grows as h. Its error scale grows as h too, so a
mismatch between the step taken (t_new - t, rounded) and the step the derivative's
difference array was scaled for failed every step size (0.9.4: "required step size is less
than spacing between numbers", forward and steered runs alike, at atol <= 1e-9)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenqsp as tq

jax.config.update("jax_enable_x64", True)

MODEL = """
model bolus_into_empty
param mu=0.8, K=1e10, kmax=3, EC50=1, ke=0.25, amt=5
d_t(B) = mu*B*(1 - B/K) - kmax*C/(EC50 + C)*B
d_t(C) = -ke*C
B(0) = 1e5
dose C at t=8.6: amt
"""
TIMES = [9.0, 11.0, 13.0]
WRT = ["EC50", "amt", "mu"]


def differences(m, x):
    out = []
    for i, name in enumerate(WRT):
        h = 1e-6 * abs(x[i])
        ends = []
        for e in (h, -h):
            p = dict(zip(WRT, x, strict=True))
            p[name] = x[i] + e
            ends.append(m.solve((0, 13), times=TIMES, params=p, rtol=1e-12, atol=1e-14)["B"])
        out.append((ends[0] - ends[1]) / (2 * h))
    return np.stack(out, axis=-1)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize("atol", [1e-12, 1e-8])
def test_derivatives_just_after_a_bolus_into_an_empty_compartment(mode, atol):
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["B"], rtol=1e-10, atol=atol)
    f = sim.function(tq.Scenario(times=TIMES), wrt=WRT, derivatives=mode)
    x = jnp.asarray(f.x0)
    assert f.status(x) == "ok"
    jac = jax.jacfwd if mode == "forward" else jax.jacrev
    got = np.asarray(jac(lambda v: f(v)["B"])(x))
    want = differences(m, np.asarray(f.x0))
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_the_native_backend_too():
    pytest.importorskip("numba")
    m = tq.Model.from_text(MODEL)
    sim = m.simulator(outputs=["B"], rtol=1e-10, atol=1e-12)
    fb = sim.function([tq.Scenario(times=TIMES)], wrt=WRT, derivatives="forward", backend="native")
    x = jnp.asarray(fb.x0)
    got = np.asarray(jax.jacfwd(lambda v: fb(v)["B"])(x)).reshape(len(TIMES), len(WRT))
    np.testing.assert_allclose(got, differences(m, np.asarray(x)[0]), rtol=1e-5)
