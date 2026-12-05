# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
# %% [markdown]
# # Tutorial 13: events, when something happens at a level
#
# Some things in a model happen *when* a level is reached, not at a time fixed in advance:
# a dose is given when the concentration falls to a trough, the immune system switches on
# when the bacterial load passes a threshold, a cell divides when it has doubled its mass.
# What happens then *stays*: the dose is in the body, the immune response stays on, the
# daughter cell has half the mass. A conditional (`k if C > MIC else 0`) cannot say this: it
# holds only while its condition does. An **event** can:
#
# ```text
# event redose when A/V < Cmin:
#     A = A + D
#     n = n + 1
# ```
#
# What you will see:
#
# 1. dosing at a trough: the dosing interval in closed form, a dose counter, the doses in
#    the ledger;
# 2. a conditional and an event side by side: a response that holds only while its
#    condition does, and one that stays;
# 3. cell division: mass and a protein halved at each division, against the periodic
#    solution worked out by hand;
# 4. derivatives through events, forward and reverse, against the closed form.
#
# **Values** are illustrative.

# %%
import jax
import matplotlib.pyplot as plt
import numpy as np

import tenqsp as tq

# %% [markdown]
# ## 1. Dosing at a trough
#
# A one-compartment drug (amount `A`, volume `V`, clearance `CL`) starts at 100 mg in 20 L,
# 5 mg/L. Whenever the concentration falls to `Cmin` = 1 mg/L, another 100 mg is given. A
# counter `n` counts the doses, and a second event, with `once`, records when the first
# trough was reached. A parameter that an event sets is declared like any other, with its
# starting value.

# %%
redose = tq.Model.from_text("""
model redose
param CL=2, V=20, D=100, Cmin=1, n=0, tfirst=0
d_t(A) = -CL/V*A
A(0) = 100
observable C = A/V
observable first = tfirst

event redose when A/V < Cmin:
    A = A + D
    n = n + 1

event trough once when A/V < Cmin:
    tfirst = t
""")
t = np.linspace(0, 120, 1201)
sol = redose.solve((0, 120), times=t, rtol=1e-10, atol=1e-12)
print([(round(te, 3), name) for te, name in sol.events[:4]])

# %% [markdown]
# Both events are due at the first trough; `redose` acts first and lifts the concentration
# above `Cmin` at once, but `trough` still fires: every event whose condition became true at
# a moment fires, in the order written.
#
# The concentration falls as exp(-k t), k = CL/V, so the first trough comes at
# t1 = ln(5)/k, and each later one ln((Cmin + D/V)/Cmin)/k after the previous: from 1 to
# 6 mg/L and back to 1.

# %%
k = 2 / 20
times = np.array([te for te, name in sol.events if name == "redose"])
print(f"first trough {times[0]:.6f} h (closed form {np.log(5) / k:.6f})")
print(f"interval {np.diff(times).mean():.6f} h (closed form {np.log(6) / k:.6f})")
print(f"doses given by 120 h: {sol['n'][-1]:.0f}")
print(f"first trough recorded at {sol['tfirst'][-1]:.3f} h")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(t, sol["C"])
ax[0].axhline(1, ls=":", c="grey")
ax[0].set(xlabel="time (h)", ylabel="concentration (mg/L)", title="dosed at each trough")
ax[1].step(t, sol["n"], where="post")
ax[1].set(xlabel="time (h)", ylabel="doses given", title="a counter set by the event")
fig.tight_layout()

assert abs(times[0] - np.log(5) / k) < 1e-8 * times[0]
assert np.max(np.abs(np.diff(times) - np.log(6) / k)) < 1e-8 * np.log(6) / k
assert sol["n"][-1] == len(times) and sol["tfirst"][-1] == times[0]

# %% [markdown]
# The ledger books what each event adds, under the event's name, so the balance still
# closes: everything in `A` came from the start, the events' doses, or left by clearance.

# %%
book = sol.ledger
print(book.kinds["A"])
print(f"added by the events: {book.moved['A']['event redose'][-1]:.1f} mg")
assert abs(book.moved["A"]["event redose"][-1] - 100 * len(times)) < 1e-9
assert max(book.check().values()) < 1e-9

# %% [markdown]
# ## 2. A conditional and an event
#
# An oral drug (absorption ka, elimination ke) induces a gene: its product G is made at rate
# kg while the drug is "on", and decays at rate kd. Written as a conditional, the gene is on
# only while C > Cind; written as an event, the first time C passes Cind commits the cell,
# and the gene stays on.

# %%
common = """
param ka=1, ke=0.2, Cind=2, kg=1, kd=0.1
d_t(gut) = -ka*gut
d_t(C) = ka*gut - ke*C
d_t(G) = kg*on - kd*G
gut(0) = 5
"""
as_conditional = tq.Model.from_text("model conditional\n" + common + "on = 1 if C > Cind else 0\n")
as_event = tq.Model.from_text(
    "model event\nparam on=0\n" + common + "event commit once when C > Cind:\n    on = 1\n"
)
t2 = np.linspace(0, 40, 401)
c = as_conditional.solve((0, 40), times=t2, rtol=1e-10, atol=1e-12)
e = as_event.solve((0, 40), times=t2, rtol=1e-10, atol=1e-12)
print("event fired at", [(round(te, 4), name) for te, name in e.events])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(t2, c["C"])
ax[0].axhline(2, ls=":", c="grey")
ax[0].set(xlabel="time (h)", ylabel="C (mg/L)", title="the drug")
ax[1].plot(t2, c["G"], label="conditional: on while C > Cind")
ax[1].plot(t2, e["G"], label="event: switched on, stays on")
ax[1].set(xlabel="time (h)", ylabel="G", title="the gene product")
ax[1].legend()
fig.tight_layout()

# %% [markdown]
# By hand: C(t) = 5 ka/(ka - ke) (exp(-ke t) - exp(-ka t)) crosses Cind going up at t_up
# and going down at t_down. With the event, G = kg/kd (1 - exp(-kd (t - t_up))) from t_up on.
# With the conditional, G follows the same curve until t_down and then decays as
# exp(-kd (t - t_down)).

# %%
from scipy.optimize import brentq  # noqa: E402


def conc(tt):
    return 5 * 1 / (1 - 0.2) * (np.exp(-0.2 * tt) - np.exp(-tt))


t_peak = np.log(1 / 0.2) / (1 - 0.2)
t_up = brentq(lambda tt: conc(tt) - 2, 0, t_peak)
t_down = brentq(lambda tt: conc(tt) - 2, t_peak, 40)
rise = np.where(t2 > t_up, 10 * (1 - np.exp(-0.1 * (t2 - t_up))), 0.0)
g_down = 10 * (1 - np.exp(-0.1 * (t_down - t_up)))
by_hand_c = np.where(t2 > t_down, g_down * np.exp(-0.1 * (t2 - t_down)), rise)
print(f"t_up {t_up:.6f} (the event: {e.events[0][0]:.6f}), t_down {t_down:.4f}")
assert abs(e.events[0][0] - t_up) < 1e-8
assert np.max(np.abs(e["G"] - rise)) < 1e-7
assert np.max(np.abs(c["G"] - by_hand_c)) < 1e-7

# %% [markdown]
# ## 3. Cell division
#
# A cell's mass M grows at rate r; it divides when M reaches 2, halving its mass and its
# content of a protein X made at a rate proportional to the mass (X' = kx M). After a few
# divisions the cycle repeats exactly. By hand: a cycle lasts T = ln2/r; over it, M goes
# from 1 to 2 and X gains kx ∫M dt = kx/r; since division halves X, the periodic value just
# after a division is X* = kx/r, and through the cycle X = (kx/r) M: the protein's
# concentration X/M settles at kx/r.

# %%
cell = tq.Model.from_text("""
model cell
param r=0.03, kx=0.5
d_t(M) = r*M
d_t(X) = kx*M
M(0) = 1
X(0) = 0
event divide when M > 2:
    M = M/2
    X = X/2
""")
t3 = np.linspace(0, 600, 6001)
s3 = cell.solve((0, 600), times=t3, rtol=1e-10, atol=1e-12)
divisions = np.array([te for te, _ in s3.events])
late = t3 > 500
print(f"cycle {np.diff(divisions).mean():.6f} (ln2/r = {np.log(2) / 0.03:.6f})")
print(
    f"X/M after 500 min: {np.ptp(s3['X'][late] / s3['M'][late]):.1e} spread around "
    f"{np.mean(s3['X'][late] / s3['M'][late]):.6f} (kx/r = {0.5 / 0.03:.6f})"
)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(t3, s3["M"], label="mass M")
ax.plot(t3, s3["X"] / (0.5 / 0.03), label="protein X / (kx/r)", ls="--")
ax.set(xlabel="time (min)")
ax.legend()
fig.tight_layout()

assert np.max(np.abs(np.diff(divisions) - np.log(2) / 0.03)) < 1e-7 * np.log(2) / 0.03
# the start (X = 0) is forgotten geometrically: X - (kx/r) M is halved at each division and
# constant in between, so after 21 cycles it is 2^-21 of where it began
assert np.max(np.abs(s3["X"][late] / s3["M"][late] / (0.5 / 0.03) - 1)) < 1e-5

# %% [markdown]
# ## 4. Derivatives through events
#
# Derivatives move the event times with the parameters and differentiate what the event
# does. Back to section 1: between the first and second trough, the amount is
# A(t) = (V Cmin + D) exp(-k (t - t1)) with t1 = ln(5)/k, that is
# A(t) = 5 (V Cmin + D) exp(-k t), so dA/dCL = -t A / V, the first trough moving with CL
# included.

# %%
sim = redose.simulator(outputs=["A"], rtol=1e-10, atol=1e-12)
obs = tq.Scenario(times=[20.0, 25.0, 30.0])  # between the first and second trough
closed = -np.array([20.0, 25.0, 30.0]) * 5 * (20 + 100) * np.exp(-0.1 * np.array([20, 25, 30])) / 20
for mode in ("forward", "reverse"):
    f = sim.function(obs, wrt=["CL"], derivatives=mode)
    x = f.x0
    jac = jax.jacfwd if mode == "forward" else jax.jacrev
    d = np.asarray(jac(lambda v, f=f: f(v)["A"])(x))[:, 0]
    print(f"{mode:8s} dA/dCL {np.round(d, 6)}  closed form {np.round(closed, 6)}")
    assert np.max(np.abs(d - closed)) < 1e-6 * np.max(np.abs(closed))

# %% [markdown]
# Outputs that read a parameter set by an event follow it over time, with derivatives. The
# first trough comes at t1 = ln(5) V/CL, so d t1 / d CL = -t1/CL:

# %%
f = redose.simulator(outputs=["first"], rtol=1e-10, atol=1e-12).function(
    tq.Scenario(times=[30.0]), wrt=["CL"]
)
d_first = float(jax.grad(lambda v: f(v)["first"][0])(f.x0)[0])
t1 = np.log(5) * 20 / 2
print(f"d t1/d CL = {d_first:.6f} (closed form {-t1 / 2:.6f})")
assert abs(d_first + t1 / 2) < 1e-6 * t1

# %% [markdown]
# ## What this buys you
#
# - A dose, a switch or a jump that happens **at a level** is one block of the model, with
#   the exact time found by the solver, instead of a dosing table guessed in advance or a
#   conditional that undoes itself.
# - Counters, switches and the time something happened are parameters set by events, and
#   come back over time (`sol["n"]`, `sol["tfirst"]`); the ledger books every jump.
# - Derivatives are exact to first order, forward and reverse, so models with events can be
#   fitted.
#
# **Limits.** An event cannot be delayed (no "60 minutes after the trough"); a condition
# cannot use `==`; the native backend refuses models with events (the JAX backend runs
# them). See the [Events](../guide/events.md) guide page.
