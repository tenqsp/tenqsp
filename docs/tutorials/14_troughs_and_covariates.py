# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
# %% [markdown]
# # Tutorial 14: a patient over several days, troughs and a changing covariate
#
# Clinical data come as a dosing record, samples and covariates measured along the way. Two
# details matter when a model is compared with them:
#
# - a **trough** is drawn just *before* a dose, at the dose time: the model's output there
#   must be the value before the dose, not after;
# - a **covariate measured during the stay**, such as a creatinine clearance that falls
#   from day to day, changes the patient's parameters while the drug is being given.
#
# This tutorial follows one patient on vancomycin, 1 g every 12 h for five days, whose kidney
# function declines. Vancomycin is cleared by the kidney, and its clearance follows the
# creatinine clearance (Matzke et al. 1984):
#
# ```text
# CL (mL/min) = 0.689 * CLcr + 3.66        V (L) = 0.72 * weight (kg)
# ```
#
# What you will see:
#
# 1. troughs and peaks at the dose times (`at_dose="both"`), against the closed form;
# 2. a creatinine clearance given over time (`tq.series`), and what the three conventions
#    for the values between measurements, `"next"` (NONMEM), `"previous"` (Monolix) and
#    `"linear"`, do to the troughs;
# 3. the troughs' derivatives with respect to the clearance model, the quantities a fit uses;
# 4. a patient already on the drug when the record starts: the first dose at steady state
#    (NONMEM's `SS=1`), then a dose change.
#
# The doses are given as boluses (a 1 h infusion changes little here and keeps the closed
# forms short). The patient is made up; the clearance model is the published one.

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import tenqsp as tq

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## 1. Troughs and peaks at the dose times
#
# A one-compartment model in amounts: `A` in mg, the concentration `C = A/V` in mg/L. The
# clearance is converted from mL/min to L/h (× 0.06). The creatinine clearance `CLcr` is an
# ordinary parameter; for now it is constant, 100 mL/min.

# %%
vanco = tq.Model.from_text("""
model vancomycin
param WT=70, CLcr=100, a=0.689, b=3.66
V  = 0.72*WT
CL = 0.06*(a*CLcr + b)
d_t(A) = -CL/V*A
observable C = A/V
observable CLvan = CL
""")
regimen = tq.bolus("A", 1000, start=0, every=12, n=10)
TIGHT = {"rtol": 1e-10, "atol": 1e-10}

# %% [markdown]
# Samples at each dose time: `at_dose="both"` gives two rows there, the trough (before the
# dose) and then the peak (after). Between doses the concentration falls as exp(-k t),
# k = CL/V, so with constant clearance the trough before dose n is a geometric sum.

# %%
dose_times = 12.0 * np.arange(10)
s = vanco.solve((0, 108), times=dose_times, regimen=regimen, at_dose="both", **TIGHT)
trough, peak = s["C"][0::2], s["C"][1::2]
print("t      ", s.t[0::2])
print("trough ", trough.round(2))
print("peak   ", peak.round(2))

V0, k0 = 0.72 * 70, 0.06 * (0.689 * 100 + 3.66) / (0.72 * 70)
n = np.arange(10)
closed = 1000 / V0 * np.exp(-12 * k0) * (1 - np.exp(-12 * k0 * n)) / (1 - np.exp(-12 * k0))
assert np.max(np.abs(trough - closed)) < 1e-8 * closed.max()
assert np.max(np.abs(peak - trough - 1000 / V0)) < 1e-8 * 1000 / V0
print(f"steady-state trough {closed[-1]:.2f} mg/L, closed form "
      f"{1000 / V0 * np.exp(-12 * k0) / (1 - np.exp(-12 * k0)):.2f}")  # fmt: skip

# %% [markdown]
# The rows come in pairs, trough then peak, and the peak is the trough plus one dose over
# the volume (≈ 19.8 mg/L). Asking for one time before the dose and not the others is also
# possible: `times=[tq.before(48), 50, 60]`.
#
# ## 2. A creatinine clearance that falls
#
# The patient's creatinine clearance is measured each morning: 100, 85, 65, 50 and
# 45 mL/min on days 1 to 5 (an acute kidney injury). In the model nothing changes: `CLcr`
# stays a parameter. The run is given its values over time:

# %%
measured = [0, 24, 48, 72, 96], [100, 85, 65, 50, 45]
crcl = {kind: tq.series(*measured, interpolate=kind) for kind in ("next", "previous", "linear")}
grid = np.linspace(0, 120, 1201)
runs = {kind: vanco.solve((0, 120), times=grid, regimen=regimen, params={"CLcr": c}, **TIGHT)
        for kind, c in crcl.items()}  # fmt: skip
for kind, r in runs.items():  # the creatinine clearance at 12, 36, 60 and 84 h
    print(f"{kind:9s}", r["CLcr"][[120, 360, 600, 840]])

# %% [markdown]
# The three conventions read the same five measurements differently between them:
#
# - `"next"` (the default, as NONMEM): a value holds over the interval that *ends* at its
#   time, as a NONMEM record's covariates apply to the time up to that record. During day 1
#   (0 to 24 h) the clearance is already the value measured at 24 h, 85.
# - `"previous"` (as Monolix): the last value is carried forward; during day 1 it is 100.
# - `"linear"`: straight lines between the measurements.
#
# At a measurement time all three give that measurement (`crcl["next"].at(24)` is 85).

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for kind, r in runs.items():
    ax[0].plot(grid, r["CLcr"], label=kind)
    ax[1].plot(grid, r["C"], label=kind, lw=1)
ax[0].plot(*measured, "ko", label="measured")
ax[0].set(xlabel="time (h)", ylabel="CLcr (mL/min)")
ax[1].set(xlabel="time (h)", ylabel="vancomycin (mg/L)")
ax[0].legend()
ax[1].legend()
fig.tight_layout()

# %% [markdown]
# The troughs, read before each dose, against the closed form: between doses
# `C(t) = Σ_doses D/V · exp(-∫ k(u) du)`, with `k(u)` the clearance over time divided by V,
# integrated here by quadrature.


# %%
def troughs_by_hand(c):
    k = lambda u: 0.06 * (0.689 * float(c.at(u)) + 3.66) / V0  # noqa: E731
    out = []
    for t in dose_times[1:]:
        out.append(sum(1000 / V0 * np.exp(-quad(k, td, t, points=measured[0], limit=200)[0])
                       for td in dose_times if td < t))  # fmt: skip
    return np.array(out)


table = {}
for kind, c in crcl.items():
    r = vanco.solve((0, 108), times=[tq.before(t) for t in dose_times[1:]], regimen=regimen,
                    params={"CLcr": c}, **TIGHT)  # fmt: skip
    assert np.max(np.abs(r["C"] - troughs_by_hand(c))) < 1e-7 * r["C"].max()
    table[kind] = r["C"]
print("trough at   ", dose_times[1:])
for kind, v in table.items():
    print(f"{kind:9s}   ", v.round(1))

# %% [markdown]
# By day 5 the trough is close to three times the 10.9 mg/L of unchanged kidney function.
# The conventions differ by up to 6 mg/L in the middle of the stay, because `"next"` uses
# each lower clearance a day before `"previous"` does: the same data, read as NONMEM or as
# Monolix would, cross 15 mg/L (the lower end of a usual target range, 15–20 mg/L) at 36 h
# or at 60 h, two doses apart. When a model is moved between the two programs, or a
# dataset is prepared for one and fitted in the other, the convention has to move with it.
#
# The solver stops at each change of a step convention, so the steps are exact, not
# smoothed. The clearance is returned over time (`r["CLcr"]`, and the formula `CLvan`
# follows it), and the ledger balances:

# %%
book = runs["next"].ledger
print({k: f"{v:.1e}" for k, v in book.check().items()})
assert max(book.check().values()) < 1e-8
r = runs["previous"]
assert np.allclose(r["CLvan"], 0.06 * (0.689 * crcl["previous"].at(grid) + 3.66))

# %% [markdown]
# ## 3. Derivatives of the troughs
#
# A fit adjusts the clearance model (`a`, `b`) and the volume until the predicted troughs
# match the measured ones; it needs their derivatives. A simulator function takes the
# scenario, with its series, and gives exact derivatives with respect to the other
# parameters, here forward (`jax.jacfwd`); `derivatives="reverse"` works the same way.

# %%
sim = vanco.simulator(outputs=["C"], **TIGHT)
scenario = tq.Scenario(times=[tq.before(t) for t in dose_times[1:]], regimen=regimen,
                       params={"CLcr": crcl["next"]})  # fmt: skip
f = sim.function(scenario, wrt=["a", "WT"], derivatives="forward")
x = jnp.asarray(f.x0)
jac = np.asarray(jax.jacfwd(lambda v: f(v)["C"])(x))
print("dC/da  ", jac[:, 0].round(1))
print("dC/dWT ", jac[:, 1].round(3))

# %% [markdown]
# Checked against central differences of the troughs by hand:

# %%
h = 1e-6


def troughs(a, WT):
    k = lambda u: 0.06 * (a * float(crcl["next"].at(u)) + 3.66) / (0.72 * WT)  # noqa: E731
    return np.array([sum(1000 / (0.72 * WT) * np.exp(-quad(k, td, t, points=measured[0])[0])
                         for td in dose_times if td < t) for t in dose_times[1:]])  # fmt: skip


fd_a = (troughs(0.689 + h, 70) - troughs(0.689 - h, 70)) / (2 * h)
fd_w = (troughs(0.689, 70 + h) - troughs(0.689, 70 - h)) / (2 * h)
assert np.max(np.abs(jac[:, 0] - fd_a)) < 1e-5 * np.max(np.abs(fd_a))
assert np.max(np.abs(jac[:, 1] - fd_w)) < 1e-5 * np.max(np.abs(fd_w))
print("agree with central differences")

# %% [markdown]
# A larger `a` (more clearance per mL/min of creatinine clearance) lowers every trough, and
# more so as they accumulate. A heavier patient has a larger volume: lower peaks but slower
# elimination, so the troughs move little.

# %% [markdown]
# ## 4. Already on the drug: a dose at steady state
#
# Often the record starts with a patient who has been on the same regimen for days: the
# first sample is a trough, and the doses before it are not in the data. Starting the model
# empty would miss the accumulated drug. Instead the first dose is marked as given at
# **steady state** (`steady=True`, NONMEM's `SS=1`): at that time the state is replaced by
# the one the regimen reaches when given forever, just before a dose, and the regimen goes
# on from there. Here the patient (kidney function unchanged, 100 mL/min) has been on 1 g
# every 12 h, and the dose is lowered to 750 mg from 48 h:

# %%
stable = (tq.bolus("A", 1000, start=0, every=12, n=4, steady=True)
          + tq.bolus("A", 750, start=48, every=12, n=6))  # fmt: skip
print(stable)
r = vanco.solve((0, 108), times=[tq.before(t) for t in dose_times], regimen=stable, **TIGHT)
print("trough ", r["C"].round(2))

# %% [markdown]
# The trough before the first dose is already the steady-state trough of section 1,
# `D/V · e^(-kτ) / (1 - e^(-kτ))` with τ = 12 h. After the change the troughs fall towards
# three quarters of it, the gap shrinking by e^(-kτ) per dose:

# %%
T_ss = 1000 / V0 * np.exp(-12 * k0) / (1 - np.exp(-12 * k0))
m = np.arange(10)
closed = np.where(m <= 4, T_ss, 0.75 * T_ss + 0.25 * T_ss * np.exp(-12 * k0 * (m - 4)))
assert np.max(np.abs(r["C"] - closed)) < 1e-7 * T_ss
print(f"steady-state trough {T_ss:.2f} mg/L, after the change {0.75 * T_ss:.2f} mg/L")

# %% [markdown]
# In a model file the same first dose is written with `steady` after the amount:

# %%
on_drug = tq.Model.from_text(vanco.to_text() + "dose A at t=0 to 108 every 12: 1000 steady\n")
r_file = on_drug.solve((0, 108), times=[tq.before(t) for t in dose_times], **TIGHT)
assert np.allclose(r_file["C"], T_ss, rtol=1e-7)
print([line for line in on_drug.to_text().splitlines() if line.startswith("dose")])

# %% [markdown]
# `steady="add"` (`steady add` in a file, NONMEM's `SS=2`) adds the steady state to what is
# already there instead of replacing it, and `tq.reset(at=t)` (`reset at t=...`, `EVID 3`)
# empties the model, as for a new course after a washout. The steady state is found by
# repeating cycles until they repeat, so it works for any model, and its derivatives are
# exact. Here the steady-state trough's derivative with respect to `a`, against the closed
# form's:

# %%
f_ss = sim.function(tq.Scenario(times=[tq.before(0.0)], regimen=stable), wrt=["a"])
d_ss = float(jax.jacfwd(lambda v: f_ss(v)["C"])(jnp.asarray(f_ss.x0))[0, 0])


def trough_ss(a):
    k = 0.06 * (a * 100 + 3.66) / V0
    return 1000 / V0 * np.exp(-12 * k) / (1 - np.exp(-12 * k))


fd_ss = (trough_ss(0.689 + h) - trough_ss(0.689 - h)) / (2 * h)
assert abs(d_ss - fd_ss) < 1e-6 * abs(fd_ss)
print(f"dC_ss/da = {d_ss:.3f} (central differences {fd_ss:.3f})")

# %% [markdown]
# ## Summary
#
# - `at_dose="both"` gives the trough and the peak at each dose time; `tq.before(t)` marks
#   single times. The value before is exact, the state where the solver arrives at the dose.
# - A covariate measured during a run is an ordinary parameter given as
#   `tq.series(times, values, interpolate=)`: `"next"` as NONMEM, `"previous"` as Monolix,
#   or `"linear"`. Every formula that reads it follows it.
# - A patient already on the drug starts at steady state: `steady=True` on the first dose
#   (`steady` in a model file), `steady="add"` to add it, `tq.reset(at=t)` to empty the model.
# - Simulator functions take all of these, with exact derivatives for fitting.
#
# Reference: Matzke GR, McGory RW, Halstenson CE, Keane WF. Pharmacokinetics of vancomycin in
# patients with various degrees of renal function. *Antimicrob Agents Chemother*
# 1984;25:433–437.
