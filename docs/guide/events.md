# Events

An event acts once, at the moment its condition becomes true, and what it changes stays
changed: a treatment given when the bacterial load passes a threshold, a cell that halves its
mass when it divides, a counter of how many times something happened. That is the difference
from a [conditional](formulas.md) (`k if C > MIC else 0`), which holds only while its
condition does.

## Writing an event

An event is a `when` block: a condition, a colon, and indented lines `target = formula`.
`event name` in front gives it a name (results and the ledger use it); `once` makes it fire
at most once per run.

=== "Notation"

    ```tq
    model on_demand
    param mu=0.8, K=1e10, kmax=3, EC50=1, ke=0.25
    param Bimm=1e7, Btreat=1e8, dose=5
    param kimm=0, doses=0, tdiag=0

    d_t(B) = mu*B*(1 - B/K) - kmax*C/(EC50 + C)*B - kimm*B
    d_t(C) = -ke*C
    B(0) = 1e5

    event immune when B > Bimm:      # switches on and stays on
        kimm = 0.4

    event treat when B > Btreat:     # each time the load climbs back past Btreat
        C = C + dose
        doses = doses + 1

    event diagnosis once when B > Btreat:
        tdiag = t
    ```

=== "Python"

    ```python
    import numpy as np
    import tenqsp as tq

    m = tq.Model("on_demand")
    mu, K, kmax, EC50, ke = m.params(mu=0.8, K=1e10, kmax=3, EC50=1, ke=0.25)
    Bimm, Btreat, dose = m.params(Bimm=1e7, Btreat=1e8, dose=5)
    kimm, doses, tdiag = m.params(kimm=0, doses=0, tdiag=0)
    B, C = m.compartment("B"), m.compartment("C")
    m.ode(B, mu * B * (1 - B / K) - kmax * C / (EC50 + C) * B - kimm * B)
    m.ode(C, -ke * C)
    m.init(B, 1e5)
    m.when(B > Bimm, {kimm: 0.4}, name="immune")
    m.when(B > Btreat, {C: C + dose, doses: doses + 1}, name="treat")
    m.when(B > Btreat, {tdiag: "t"}, name="diagnosis", once=True)
    ```

`if` cannot be used for this in Python (it is a keyword, and a symbolic comparison cannot
delay Python's `if`), so the method is `m.when`, and the notation uses the same word.

```python
on_demand = m
sol = on_demand.solve((0, 72), times=np.linspace(0, 72, 145))
print([(round(t, 2), name) for t, name in sol.events])
# [(5.76, 'immune'), (11.56, 'treat'), (11.56, 'diagnosis'), (59.57, 'immune'), (65.37, 'treat')]
print(sol["doses"][-1], round(sol["tdiag"][-1], 2))   # 2.0 11.56
```

## When an event fires

- **When its condition goes from false to true**: at the exact crossing, found by the
  solver as it finds the moment a dose arrives, or at the moment a dose or another event
  makes the condition true.
- **Never at the start.** The condition's value at the start (after any doses at that time)
  is where it begins: an event whose condition is already true waits until it is false and
  true again. To act at the start, write the starting value instead.
- **`once`**: at most once per run.
- At the moment an event fires, outputs show the state just after it, as at a dose.

## What an event does

- **All formulas read the values just before the event**; then all targets are set
  together (`X = Y` and `Y = X` in one event swap them).
- **Every event whose condition became true at that moment fires**, in the order written,
  each seeing the results of the ones before it, also when one before it makes its
  condition false again (a redose at a trough does not cancel a `once` event on the same
  trough). An event made true by them fires at the same moment; more than 100 such rounds
  is an error ("events trigger each other endlessly").
- **A target** is a compartment, a field (a formula per cell, `I = I/2`), a slice of a field
  (`B[s=R] = 0`), or a scalar parameter. A parameter that an event sets keeps each new value
  until it is set again (a switch, a counter, the time something happened), and it is
  declared like any other (`param tdiag=0`).
- A parameter that an event sets **may not be used** in starting values, dose amounts, lags,
  bioavailabilities, weights or volumes: those are computed once, before the run. Give the
  event its own parameter.

## Conditions

A condition is one true/false value for the whole model: comparisons of states, totals,
integrals, `t` and parameters, joined by `and`, `or`, `not`. Two forms are refused, with the
reason:

- **`==` and `!=`**: a solver never lands exactly on a value, so the event would never fire.
  Write `n <= 0.5` for a count, `X < 1e-9` for "gone", `t >= 30` for a time.
- **A condition that differs cell by cell** (`B > 1` for a field `B`): "fires when" needs one
  answer for the whole model. Compare a total instead (`sum_s(B) > 1`).

A field slice as a target, with a total in the condition:

```tq
model halving
axis s categorical [S, R]
param g[s] = {S: 1, R: 0.5}
field B(s)
d_t(B) = g[s]*B
B(0) = 1
tot = sum_s(B)
when tot > 10:
    B[s=S] = B[s=S]/2
```

## Results

- `sol.events`: the events that fired, `[(time, name), ...]`, in order. An event without a
  name is named by its position among the events (`event3`).
- A parameter set by events is returned over time: `sol["doses"]`, also in
  `sol.parameters` and `sol.to_xarray()`. Observables that read it use the value in force at
  each time.
- The [ledger](simulation.md) books what each event adds to or removes from a state under
  `"event <name>"`, so the balances still close.
- A simulator's outputs (`sim.function`, `sim.batch`) that read a parameter set by events
  (an observable `doses = n`, `first = tfirst`) use its value in force at each output time,
  with derivatives: the time of the first trough moves with CL.

[Tutorial 13](../tutorials/13_events.ipynb) works through dosing at a trough, a switch that
stays on, and cell division, each against a closed form.

## Backends and derivatives

Events run on the scipy and JAX backends, with the same results. The native backend and
stacked batches refuse a model with events, with the reason (the simulator then uses JAX).

[Derivatives](gradients.md) are exact to first order, forward and reverse: the event's time
moves with the parameters, and the change it makes is differentiated through. Second
derivatives through events are refused, as for extinction groups and switches.

Events and [extinction groups](../reference/notation.md#extinction) are separate statements:
an extinction group keeps its own rules (arming, staying extinct). A group that an event
adds to counts as fed, as a group a run doses into.
