# Doses and regimens

A dose is something added to the model at a given time: a tablet into the gut, a bolus into
plasma, an inoculum of bacteria, a batch of new cells at age 0. TenQSP has two ways to give
doses. **Doses written in the model** belong to the model, like its parameters' default
values: the model runs with them when nothing else is said. A **regimen given at
simulation** is a separate value (`tq.bolus`, `tq.infusion`, or a NONMEM-style dose table)
that you pass to a run; it replaces the model's doses for that run. Use the first for a
model that always comes with the same dosing, the second for comparing regimens.

Lag times and bioavailability (NONMEM's ALAG and F) belong to the model and act on both.

## Doses written in the model

A `dose` line names the place, the times and the amount. A regular schedule is written as a
range, like NONMEM's ADDL and II:

=== "Notation"

    ```tq
    model oral_pk
    param ka=1.2, CL=4, V=30
    d_t(depot) = -ka*depot
    d_t(centr) = ka*depot - CL/V*centr
    dose depot at t=0 to 72 every 12: 100       # seven doses, 0, 12, ..., 72
    observable conc = centr/V
    ```

=== "Python"

    ```python
    import numpy as np
    import tenqsp as tq

    m = tq.Model("oral_pk")
    ka, CL, V = m.params(ka=1.2, CL=4, V=30)
    depot = m.compartment("depot")
    centr = m.compartment("centr")
    m.ode(depot, -ka * depot)
    m.ode(centr, ka * depot - CL / V * centr)
    m.dose(depot, times=[0, 12, 24, 36, 48, 60, 72], amounts=100)
    m.observable("conc", centr / V)
    ```

```python
oral = m
sol = oral.solve((0, 96), times=np.linspace(0, 96, 193))
print(sol["conc"].max())
```

In `t=0 to 72 every 12` the last dose falls on the end time; `0 to 70 every 12` is refused
with a message, so a range never silently drops or adds a dose. In Python the times are
written out. Several `dose` lines into the same place add up.

### The forms of a dose line

| Notation | Python | Meaning |
|---|---|---|
| `dose P at t=0, 24: 1e8` | `m.dose(P, times=[0, 24], amounts=1e8)` | the same amount at each time |
| `dose P at t=0, 24: 1e8, 5e7` | `amounts=[1e8, 5e7]` | one amount per time |
| `dose P at t=0 to 144 every 24: 1e8` | the seven times written out | a regular schedule |
| `dose C[organ=gut] at t=0: 100` | `m.dose(C.at(organ="gut"), ...)` | one element of a field over categories |
| `dose G at t=0: 100*point(z, at=0)` | `amounts=100, shape=tq.point(z, at=0)` | into a field over continuous axes: an amount and where it goes |
| `dose B at t=0: density(1e6*exp(-z))` | `density=1e6*tq.exp(-z)` | a density added to the field |
| `dose centr at t=0 to 72 every 12: 100 over 2` | `amounts=100, duration=2` | infusions: each amount over 2 time units |
| `dose centr at t=0: 100 over D1` | `duration="D1"` | an infusion whose duration is a formula of parameters |
| `dose depot at t=0 to 144 every 12: 100 steady` | `steady=True` | the first dose at steady state (NONMEM's SS=1); `steady add` for SS=2 |
| `reset at t=48` | `m.reset(times=[48])` | the state back to its starting values (EVID 3) |

The last three are explained under [infusions](#infusions-in-the-model-file) and
[steady-state doses and resets](#steady-state-doses-and-resets).

### Into one element of a field

A field over categories (organs, susceptibility classes) is dosed one element at a time:
fix every categorical axis in brackets. Here a gut-and-liver model gets two different doses
into the gut, and a regular dose into plasma:

=== "Notation"

    ```tq
    model two_organs
    axis organ categorical [gut, liver]
    param V[organ] = {gut: 2, liver: 1.5}
    param k=0.3, ke=0.2
    field C(organ) weights=V[organ]             # concentrations; amount = C x V
    compartment plasma volume=5
    d_t(C) = -k*C
    d_t(plasma) = -ke*plasma
    dose C[organ=gut] at t=0, 24: 100, 50       # one amount per time
    dose plasma at t=0 to 48 every 24: 10
    ```

=== "Python"

    ```python
    m = tq.Model("two_organs")
    organ = m.axis("organ", labels=["gut", "liver"])
    Vo = m.param("V", {"gut": 2, "liver": 1.5}, over=organ)
    k, ke = m.params(k=0.3, ke=0.2)
    C = m.field("C", axes=[organ], weights=Vo)
    plasma = m.compartment("plasma", volume=5)
    m.reaction(C, -k * C)
    m.ode(plasma, -ke * plasma)
    m.dose(C.at(organ="gut"), times=[0, 24], amounts=[100, 50])
    m.dose(plasma, times=[0, 24, 48], amounts=10)
    ```

**Amounts are amounts.** Into a place with a volume, or a field with weights, the value
rises by amount / volume: 100 into a gut of volume 2 raises its concentration by 50, and 10
into a plasma of volume 5 raises it by 2.

```python
sol = m.solve((0, 30), times=[0, 1, 24, 30])
print(sol["C"][0], sol["plasma"][0])      # [50. 0.] 2.0: just after the doses at t = 0
```

At a dose time the solution reports the state just *after* the dose.

### Into a field over continuous axes

A field over a continuous axis (cells by age, drug by progress through the gut, bacteria by
depth in a biofilm) needs to know **where along the axis** a dose goes. It is written as a
starting value is (see [Starting values](initial.md)):

- an **amount times a shape**: `1e6*normal(a, mean=1, sd=0.5)` spreads 1e6 like a normal
  curve, cut to the grid and scaled so the cells receive exactly 1e6;
  `100*point(z, at=0)` puts all 100 in the cell that contains `z = 0`;
- a **density**: `density(1e5*exp(-a))` adds 1e5·e^-a per unit of `a` at every `a`
  (here about 1e5 in total on [0, 10]).

A cohort model of maturing cells, given new cohorts by age:

=== "Notation"

    ```tq
    model maturation
    axis a in [0, 10] n=20 units=d kind=one_way      # cell age, days
    param kdeath=0.1
    field N(a)
    d_t(N) = -d_a(N) - kdeath*N
        at a=10: outflow
    dose N at t=0, 5: 1e6*normal(a, mean=1, sd=0.5)  # an amount and its shape
    dose N at t=2: density(1e5*exp(-a))              # a density added
    observable total = int_a(N)
    ```

=== "Python"

    ```python
    m = tq.Model("maturation")
    a = m.axis("a", 0, 10, 20, units="d", kind="one_way")
    kdeath = m.param("kdeath", 0.1)
    N = m.field("N", axes=[a])
    m.advect(N, axis=a, velocity=1)
    m.reaction(N, -kdeath * N)
    m.at(N, a=10, outflow=True)
    m.dose(N, times=[0, 5], amounts=1e6, shape=tq.normal(a, mean=1, sd=0.5))
    m.dose(N, times=[2], density=1e5 * tq.exp(-a))
    m.observable("total", m.integral(N, over=a))
    ```

```python
maturation = m
sol = maturation.solve((0, 6), times=[0, 2, 5, 6])
print(sol["total"][0])                    # 1e6: exactly the amount
```

A bare number into such a field (`dose N at t=0: 1e6`) is refused, with a message
suggesting `1e6*point(a, at=0)` or `density(1e6)`: TenQSP never guesses where a dose goes.

### Infusions in the model file

`over` makes each dose of a line an infusion of its amount over that duration, from its
time. The duration is a number, or a formula of parameters read once per run; with a
formula the infusion's end moves when the parameter changes, and derivatives follow it
([Gradients and sensitivities](gradients.md)). With a one-compartment model the amount
during an infusion of A over D is (A/D)/k·(1 - e^{-kt}):

```python
inf_model = tq.Model.from_text("""
model inf
param CL=2, V=10, D1=4
d_t(centr) = -CL/V*centr
dose centr at t=0: 100 over D1
observable conc = centr/V
""")
s_inf = inf_model.solve((0, 12), times=[2, 4, 8])
k = 0.2
assert np.isclose(s_inf["centr"][0], 100 / 4 / k * (1 - np.exp(-2 * k)), rtol=1e-5)
print(s_inf.infusions)                    # [(0.0, 4.0, 'centr', 25.0)]
print(inf_model.to_text().splitlines()[-2])   # dose centr at t=0: 100 over D1
```

`steady` and `steady add` after the amount give the first dose of a repeated line at steady
state, and `reset at t=…` resets the state, as the regimen forms do
([below](#steady-state-doses-and-resets)). A model whose doses include an infusion, a dose
at steady state or a reset runs its doses as a regimen built when it is run: the amounts
are read at the run's parameter values. So in `sim.function` a parameter that sets one of
those amounts cannot be in `wrt` (give the doses as a regimen and differentiate
`"dose 1 amount"` instead), and a dose into a field over continuous axes must then be an
amount with a shape, not a density. `m.to_text()` writes all of them back.

## Regimens given at simulation

To compare dosing schemes without editing the model, build a **regimen** and pass it to a
run. A regimen is a list of boluses and infusions:

```python
reg = (tq.bolus("depot", 200, start=0, every=24, n=4)              # 0, 24, 48, 72
       + tq.infusion("centr", rate=50, duration=2, start=48))      # a loading infusion
print(reg)
```

- `tq.bolus(target, amount, times=[...])`, or `start=`, `every=` and `n=` (`n` is the
  number of doses). `amount` is one number for all times or one per time.
- `tq.infusion(target, ...)` is a constant rate between its start and stop: give **two** of
  `rate`, `amount` and `duration`, as NONMEM's RATE and AMT. It repeats with `times=` (the
  starts) or `start=`, `every=`, `n=`.
- `+` combines regimens; the events are kept in time order.
- `tq.Regimen()` is a regimen with no doses at all.

Give it to `m.solve(..., regimen=reg)`, to a simulator call, or to a scenario
([Simulation and exploration](simulation.md)):

```python
t = np.linspace(0, 96, 193)
r = oral.simulate(regimen=reg, times=t)
print(len(r.solution.doses))              # 4: the model's own 100 q12h are gone
none = oral.simulate(regimen=tq.Regimen(), times=t)
print(none["conc"].max())                 # 0.0: no doses at all
```

!!! warning "A regimen replaces the model's doses; it never adds to them"
    With no regimen, the `dose` lines of the model are used. A regimen you give replaces
    **all** of them for that run. To keep a model dose and add another, write both in the
    regimen.

### Targets

The target is a name as text, a model handle, or one element of a field:

| Target | Means |
|---|---|
| `"depot"` or `depot` | a compartment |
| `"C[organ=gut]"` or `C.at(organ="gut")` | one element of a field over categories (every categorical axis fixed) |
| `"C[organ=gut, sub=vascular]"` | the same, with two axes (a PBPK organ's vascular space) |
| `"N"` with `shape=tq.point("a", at=0)` | a field over continuous axes: `shape=` says where the amount goes |

```python
r = maturation.simulate(regimen=tq.bolus("N", 1e6, times=[0], shape=tq.point("a", at=0)),
                        times=[0, 1])
print(r["total"])                         # [1e6, 1e6*exp(-0.1)]
```

A shape is any of the named shapes (`tq.point`, `tq.normal`, ...); the cells receive exactly
the amount. An infusion takes `shape=` the same way and spreads its rate.

### From a NONMEM dose table

`tq.regimen_from_table` reads dose records in NONMEM's columns, from a pandas DataFrame or
a dictionary of columns:

```python
import pandas as pd

df = pd.DataFrame({
    "ID":   [1,   1,   1],
    "TIME": [0,   0,   48],
    "AMT":  [100, 0,   500],
    "CMT":  [1,   2,   2],
    "RATE": [0,   ".", 250],
    "ADDL": [3,   0,   0],
    "II":   [12,  0,   0],
    "EVID": [1,   0,   1],
    "DV":   [".", 0.5, "."],
})
reg_nm = tq.regimen_from_table(df, targets={1: "depot", 2: "centr"})
print(reg_nm)
```

This gives four boluses of 100 into `depot` (0, 12, 24, 36: one dose plus ADDL = 3 more,
every II = 12) and an infusion of 500 into `centr` at 250 per hour from t = 48, so for 2
hours. The observation row (EVID 0) is skipped.

| Column | Read as |
|---|---|
| `TIME`, `AMT` | when, and how much; rows with AMT missing or 0 are not doses |
| `CMT` | a place name, or a number mapped by `targets={1: "depot", ...}` |
| `RATE` | 0 or missing: a bolus; above 0: an infusion of AMT at that rate; -1: its rate set by the model, -2: its duration ([below](#infusions-whose-duration-or-rate-the-model-sets)) |
| `DUR` | an infusion of AMT over DUR (give RATE or DUR, not both) |
| `ADDL`, `II` | ADDL more doses, every II |
| `SS` | 1: the dose at steady state, the state replaced; 2: its steady state added; both need II ([below](#steady-state-doses-and-resets)) |
| `EVID` | 1 is a dose; 0 and 2 are skipped; 3 is a reset; 4 a reset, then the dose |

Column names are case-insensitive, and `.` or an empty cell counts as missing. Other columns
(`DV`, covariates) are not read. Some records are refused with a message rather than read
differently from NONMEM: a RATE below 0 other than -1 and -2, RATE -1 or -2 with a DUR, SS
with II = 0 (a constant infusion at steady state), SS on a row that is not a dose, and a table with several
subjects (read it with `tq.regimens_from_table`, below).

A table with several subjects gives one regimen per subject with `tq.regimens_from_table`,
a dictionary from ID to regimen, in the order the subjects first appear. Each subject's rows
are read by the same rules; a subject with only observation rows gets an empty regimen.

```python
df2 = pd.DataFrame({
    "ID":   [1,   1,   2,   2,   3],
    "TIME": [0,   12,  0,   24,  0],
    "AMT":  [100, 100, 200, 0,   0],
    "CMT":  [1,   1,   1,   2,   2],
    "EVID": [1,   1,   1,   0,   0],
})
regimens = tq.regimens_from_table(df2, targets={1: "depot", 2: "centr"})
print(list(regimens))        # [1, 2, 3]
print(regimens[2])           # one bolus of 200 into depot at 0; subject 3 has none
```

## Lag time and bioavailability

```tq
lag depot = tlag                 # every dose into depot arrives tlag later (NONMEM's ALAG)
bioavailability depot = F        # only the fraction F of it arrives (NONMEM's F)
```

In Python, `m.lag(depot, "tlag")` and `m.bioavailability(depot, "F")`. Both belong to the
model, not to the regimen, and act on **every** dose into the place: the model's own and a
regimen's, boluses and infusions.

=== "Notation"

    ```tq
    model oral_lag
    param ka=1.2, CL=4, V=30, tlag=0.5, F=0.8
    d_t(depot) = -ka*depot
    d_t(centr) = ka*depot - CL/V*centr
    lag depot = tlag
    bioavailability depot = F
    dose depot at t=0: 100
    observable conc = centr/V
    ```

=== "Python"

    ```python
    m = tq.Model("oral_lag")
    ka, CL, V, tlag, F = m.params(ka=1.2, CL=4, V=30, tlag=0.5, F=0.8)
    depot = m.compartment("depot")
    centr = m.compartment("centr")
    m.ode(depot, -ka * depot)
    m.ode(centr, ka * depot - CL / V * centr)
    m.lag(depot, "tlag")
    m.bioavailability(depot, "F")
    m.dose(depot, times=[0], amounts=100)
    m.observable("conc", centr / V)
    ```

A bolus of 100 at t = 0 arrives as F × 100 = 80 at t = 0.5. After that the depot empties
at rate ka, so depot(t) = 80 e^{-1.2 (t - 0.5)}:

```python
sol = m.solve((0, 2), times=[0, 0.25, 0.5, 0.75, 1, 2])
print(sol["depot"][:3])                    # [0, 0, 80]: nothing before t = 0.5
print(sol.doses)                           # [(0.5, 'depot', 80.0, 80.0)]
assert np.isclose(sol["depot"][3], 80 * np.exp(-1.2 * 0.25), rtol=1e-5)
print(sol.ledger.table("depot"))           # doses +100, not absorbed -20
```

An **infusion** is shifted whole (start and stop move by the lag) and its **rate** is
scaled by F, so its duration stays. An infusion of 50 per hour for 2 hours from t = 1 runs
at 40 per hour from 1.5 to 3.5:

```python
r = m.simulate(regimen=tq.infusion("depot", rate=50, duration=2, start=1),
               times=np.linspace(0, 10, 11))
print(r.solution.infusions)                # [(1.5, 3.5, 'depot', 40.0)]
```

!!! note "One difference from NONMEM"
    NONMEM does the same for an infusion given by its duration (DUR). For one given by its
    rate (RATE) it keeps the rate and shortens the infusion to F·AMT/RATE. The amount that
    arrives is the same; the time course differs. `regimen_from_table` follows TenQSP's rule
    for both.

More about lags and F:

- A dose whose arrival falls after the end of the run is not given.
- The ledger books each dose as given, under `doses` or `infusions`, and the part that did
  not arrive as `not absorbed`, so the books still close against the regimen.
- `tlag` and `F` are ordinary parameters: they can be formulas of parameters, changing
  them never rebuilds the model, and both can be differentiated
  ([Gradients and sensitivities](gradients.md)).
- A lag or F below 0 is an error when the model is run. F above 1 is allowed.
- One lag and one bioavailability per place.
- Into a field over a categorical axis, the bioavailability may differ by level: one value
  per level of the axis, written with the axis name. Two phages dosed into their own slices
  of a plasma field, each with its own F:

    ```tq
    axis phage categorical [a, b]
    param F[phage] = {a: 2, b: 0.5}
    field C(phage)
    bioavailability C = F[phage]
    ```

    ```python
    reg = tq.bolus("C[phage=a]", 10, times=[2]) + tq.bolus("C[phage=b]", 10, times=[2])
    ```

    arrives as 20 into `C[phage=a]` and 5 into `C[phage=b]`. A lag is one number per place.

## Infusions whose duration or rate the model sets

In NONMEM a dose record with RATE = -2 takes its duration from the model (`D1`), and one
with RATE = -1 its rate (`R1`). In TenQSP the model says it with a line per place, and the
regimen asks for it with `"model"`:

```tq
duration centr = D1              # an infusion with duration="model" lasts D1 (RATE -2)
rate centr = R1                  # one with rate="model" runs at R1 (RATE -1)
```

```python
pk_rates = tq.Model.from_text("""
model pk_rates
param CL=2, V=10, D1=4, R1=20
d_t(centr) = -CL/V*centr
duration centr = D1
rate centr = R1
observable conc = centr/V
""")
by_duration = tq.infusion("centr", amount=100, duration="model")   # 100 over D1: 25 per hour
by_rate = tq.infusion("centr", amount=100, rate="model", start=1)  # 100 at R1: 5 hours
print(pk_rates.solve((0, 12), regimen=by_duration).infusions)      # [(0.0, 4.0, 'centr', 25.0)]
print(pk_rates.solve((0, 12), regimen=by_rate).infusions)          # [(1.0, 6.0, 'centr', 20.0)]
```

In Python, `m.infusion_duration(centr, "D1")` and `m.infusion_rate(centr, "R1")`. The
rules:

- The amount is the regimen's; with `duration="model"` the rate is amount ÷ duration, with
  `rate="model"` the duration is amount ÷ rate. Give `amount=` and nothing else of rate and
  duration.
- `D1` and `R1` are formulas of parameters, > 0, read once per run (as a lag: they cannot
  be given over time). The infusion's end moves when they change, as a lag moves a dose, and
  derivatives follow it, forward and reverse. With respect to the infusion itself, `wrt`
  takes its amount and start (`"infusion 1 amount"`); its rate and duration follow from the
  model.
- Lags and bioavailabilities apply as to any infusion: the whole infusion is shifted, and
  its rate scaled by F.
- At steady state (`steady=True`), the dosing interval must be at least the duration the
  model gives (plus a lag); it is checked at the run's values.
- `"model"` into a place with no such line is an error naming the line to add.
- In a dose table, RATE = -1 and -2 read as `rate="model"` and `duration="model"`.
- The native backend and stacked batches refuse these infusions with the reason.

Here the concentration's derivative with respect to D1, 2 hours into the infusion (during
it, the rate falls as D1 grows):

```python
import jax

f_d1 = pk_rates.simulator(outputs=["conc"]).function(
    tq.Scenario(regimen=by_duration, times=[2.0]), wrt=["D1"])
print(jax.jacfwd(lambda x: f_d1(x)["conc"])(f_d1.x0))     # [[-1.0303]]: -(100/D1²)/k·(1 - e^{-2k})/V
```

## Before or after a dose: `at_dose` and `tq.before`

An output at a dose time shows the state just **after** the doses there (the peak). For the
trough, the value just before, give the run option `at_dose`, or mark single times:

```python
import tenqsp as tq

pk = tq.Model.from_text("""
model pk
param k=0.1, D=100
d_t(A) = -k*A
dose A at t=0: D
dose A at t=12: D
""")
s = pk.solve((0, 24), times=[0, 12, 24], at_dose="both")
print(s.t)       # [ 0.  0. 12. 12. 24.]: two rows at each dose time
print(s["A"])    # [  0. 100.  30.12 130.12  39.19]: before, after, before, after, (no dose)

s = pk.solve((0, 24), times=[0, tq.before(12), 12, 24])
print(s["A"])    # [100.  30.12 130.12  39.19]: the trough and the peak at 12
```

- `at_dose="after"` (default): every output after the doses at its time.
- `at_dose="before"`: every output before them (at a time with no dose, the same value).
- `at_dose="both"`: two rows at each dose time on the grid, before then after; `sol.t`
  repeats the time. For whole grids such as `np.arange(0, 24, 0.1)`.
- `tq.before(t)` in `times`: that time before the doses there, whatever `at_dose` says;
  list it before the plain time when you want both.

The value before is exact: the state where the solver arrives at the dose, before the dose
is added, not a time shifted a little earlier. A time within about 1e-9 (relative) of a
dose time counts as the dose time, so a grid built by adding steps does not miss a dose.
The dose time is when the dose arrives (after a [lag](#lag-time-and-bioavailability)). The
ledger books a dose only from its rows after it. `at_dose` is a simulator option too
(`m.simulator(outputs=..., at_dose="before")`), and derivatives (`sim.function`) follow it
on every backend. A batch takes `tq.before` marks and `at_dose="before"`, but not `"both"`
(it needs one row per output time); pre-runs end after the doses at their end.
[Tutorial 14](../tutorials/14_troughs_and_covariates.ipynb) follows troughs over five days
of dosing.

## Steady-state doses and resets

Two NONMEM records change the state itself rather than adding to it: a dose given **at
steady state** (SS) and a **reset** (EVID 3). Both are part of a regimen.

**`steady=True`** (SS=1) on a repeated dose starts it at steady state: at the regimen's first
time the state is replaced by the periodic steady state that this dose, given every
`every` forever, reaches just before a dose. Then the dose there is given, and the regimen
goes on. Everything before that time is forgotten. With a one-compartment model the trough
is D·e^{-kτ}/(1 - e^{-kτ}):

```python
one = tq.Model.from_text("""
model one
param CL=2, V=10
d_t(A) = -CL/V*A
observable conc = A/V
""")
ss_reg = tq.bolus("A", 100, start=0, every=12, n=3, steady=True)
print(ss_reg)                             # the first dose "at steady state (every 12)"
s_ss = one.solve((0, 36), times=[tq.before(0), 0, tq.before(12), 12, 36], regimen=ss_reg)
print(s_ss["A"].round(2))                 # [9.98 109.98 9.98 109.98 9.98]
k = 0.2
assert np.isclose(s_ss["A"][0], 100 * np.exp(-12 * k) / (1 - np.exp(-12 * k)), rtol=1e-5)
print(s_ss.ledger.table("A"))             # the steady state booked as "steady state"
```

The steady state stands for the dosing history (the dose given every 12 for ever), so
`tq.before(0)` reads the steady state just before the dose there, the trough; `0` reads it
after, with the dose. `n` is the number of doses as usual; left out,
the regimen is one dose at steady state.

**`steady="add"`** (SS=2) adds the steady state to the state there instead of replacing
it: what the repeated dose adds at steady state (its steady state minus the run's starting
values) is added to whatever the state already holds. That is superposition, exact for a
linear model whose starting values are its own baseline (a PK model starting empty):

```python
add = tq.bolus("A", 50, times=[0]) + tq.bolus("A", 100, start=24, every=12, steady="add")
s_add = one.solve((0, 30), times=[tq.before(24), 24], regimen=add)
print(s_add["A"].round(2))                # [10.39 110.39]: 50 e^-4.8 + 9.98, then + 100
```

**`tq.reset(at=t)`** (EVID 3) puts the state back to the run's starting values (the model's
own, with a scenario's `initial=`). Parameters that events set go back to their starting
values, and `once` events may fire again. A dose at the same time is given after the reset
(EVID 4):

```python
again = tq.bolus("A", 100, times=[0, 12]) + tq.reset(at=24) + tq.bolus("A", 100, times=[24])
s_again = one.solve((0, 36), times=[12, tq.before(24), 24, 36], regimen=again)
print(s_again["A"].round(2))              # [109.07 9.89 100. 9.07]
```

The rules:

- **The order at one time**: the reset, then a steady state replacing the state, then a
  steady state added, then the doses there (the steady dose among them).
- **Outputs at that time** read the state after it, as at a dose. `tq.before(t)` and
  `at_dose="before"` read it before the doses there: at a steady state, the steady state
  (the trough before the steady dose; added to the state there for `"add"`), also when a
  reset comes first; at a reset alone, the state before the reset (at the start of the run,
  its starting values).
- **What is forgotten**: doses given before a reset or a replacing steady state, including
  the rest of an infusion running then and a dose whose lag has not brought it in yet.
  Before an added steady state such a dose is refused, since it would have to be kept.
- **The steady state** uses the parameters as they are at its time, and the model's lags and
  bioavailabilities. A parameter given over time
  ([`tq.series`](simulation.md#parameters-over-time-tqseries)) is held at its value at that
  time, as NONMEM uses the SS record's own values: the repeated intervals stand for a
  history with the parameters constant. After that time the run follows the series. The
  steady state is found by repeating dosing intervals until two in a row end in the
  same state within the tolerances (allowing for how slowly they converge, and jumping ahead
  when they converge at a steady rate); `sol.stats["steady_cycles"]` counts them. No steady
  state after 1,000 intervals is an error.
- **The ledger** books what a reset or a steady state changes under `reset` and
  `steady state`, so the books still close.
- **Refused**, with the reason: `steady=` without `every=`; an infusion longer than its
  interval (with `duration="model"` or `rate="model"`, at the duration the model gives), or
  a lag (plus the infusion's duration) longer than it; two steady doses at one
  time with different intervals; a model with [events](events.md) (the cycles would have to
  replay them).

In a model file the same doses are written `dose A at t=0 to 24 every 12: 100 steady` (or
`steady add`) and `reset at t=24`.

In a dose table, SS=1 or 2 with II reads as `steady=True` or `"add"` with `every=II` (and
ADDL more doses), EVID 3 as a reset, and EVID 4 as a reset and the dose:

```python
df_ss = pd.DataFrame({
    "TIME": [0, 48, 72],
    "AMT":  [100, 0, 200],
    "CMT":  [1, 1, 1],
    "EVID": [1, 3, 4],
    "SS":   [1, 0, 0],
    "II":   [12, 0, 0],
    "ADDL": [3, 0, 0],
})
print(tq.regimen_from_table(df_ss, targets={1: "A"}))   # 4 doses from steady state, 2 resets
```

Steady states and resets run on the scipy and JAX backends, in scenarios (and their JSON),
batches and simulator functions. `sim.function` takes their derivatives forward (`"auto"`
chooses forward for them): the steady state's derivatives come from the steady state itself
(the implicit function theorem), not from differentiating the cycles. Here the trough's
concentration with respect to CL and V:

```python
import jax

sim_ss = one.simulator(outputs=["conc"])
f_ss = sim_ss.function(tq.Scenario(regimen=ss_reg, times=[tq.before(12)]), wrt=["CL", "V"])
print(jax.jacfwd(lambda x: f_ss(x)["conc"])(f_ss.x0))   # [[-1.3167  0.1636]]
```

Second derivatives (`jax.hessian`, or `jax.jacfwd` of `jax.grad`) work through a steady
state and a reset: the steady state's derivative comes from the implicit function theorem, and
differentiating it again gives the exact second derivatives.

A list of scenarios with these regimens also runs on the native backend
(`backend="native"`, [Gradients](gradients.md)), steady states included, with first
derivatives; for second derivatives use the JAX backend (the default).

Not yet: reverse derivatives (`derivatives="reverse"`) and stacked batches refuse these
regimens with the reason; derivatives through a
steady state of a model with more than 500 states are refused too. A dose time in `wrt`
moves within its piece of the run only: a dose given at a reset or steady-state time cannot
move, and one moved across such a time gives NaN (`f.status` says why).

## What was given: `sol.doses` and `sol.infusions`

Every solution lists the doses as they arrived, lags and F applied:

- `sol.doses`: `(time, target, amount, rise)` for each bolus, where `rise` is how much it
  raised the state's value (the amount divided by the volume, weight or cell width). A dose
  into a field over continuous axes gives one entry per cell it reached.
- `sol.infusions`: `(start, stop, target, rate)` for each infusion, the stop clipped to the
  end of the run.

## How doses are solved

Doses split a run into **segments**: the solver integrates up to the dose time, the dose is
added to the state, and integration starts again from the new state with a fresh step size.
So a dose is exact (not smeared over a short pulse), and a dose at an output time shows in
that output. Infusion starts and stops are segment ends too, so the solver never steps over
a change of rate.

### Large doses and `atol`

`atol`, the absolute tolerance, is the size below which the solver stops caring about a
state's error. A dose that raises a state by a large amount (a 1e10 inoculum) leaves
rounding errors of about 1e-14 × the dose in the states it feeds. If `atol` is below that,
the solver's error estimate for those states is noise, and the solve fails or succeeds by
chance. The rule is:

$$ \text{atol} \ge 10^{-14} \times \text{the largest dose} $$

`m.diagnostics(sol)` checks it and names the `atol` to use; when a run fails or a segment is
retried, the message says so too. Here an inoculum of 1e10 bacteria into a culture killed by
a drug, at the default `atol` of 1e-6:

```python
culture = tq.Model.from_text("""
model inoculum
param g=1, Bmax=1e11, kill=2, ke=0.3
d_t(B) = g*B*(1 - B/Bmax) - kill*A/(1 + A)*B
d_t(A) = -ke*A
A(0) = 10
dose B at t=2: 1e10
""")
sol = culture.solve((0, 24), times=np.linspace(0, 24, 25))
print(culture.diagnostics(sol))           # warns: use atol=1e-04 or larger
sol = culture.solve((0, 24), times=np.linspace(0, 24, 25), atol=1e-4)
```

More on tolerances in [Numerical choices](numerics.md).
