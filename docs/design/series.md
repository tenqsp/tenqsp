<!--
SPDX-FileCopyrightText: 2026 Yonsei University Health System
SPDX-License-Identifier: Apache-2.0
-->
# Parameters given over time (`tq.series`)

Status: approved API (2026-12-06); built on the scipy and JAX backends.

## API

```python
tq.Scenario(times=..., params={"WT": tq.series([0, 24, 48], [70, 68, 65])})
m.solve(..., params={"WT": tq.series(t, v, interpolate="linear")})
tq.series(times, values, interpolate="next")   # "next" | "previous" | "linear"
```

The model file is unchanged: `param WT=70` declares the parameter; its default is used when
no series is given. Every formula that reads it follows it over time.

- `"next"` (NONMEM, default): a value applies over the interval ending at its time.
- `"previous"` (Monolix): the last value is carried forward.
- `"linear"`: straight lines between the points.
- Outside the given times: the first value before the first time, the last after the last.

Refused, with a message: a parameter an event sets (each would overwrite the other); a
parameter of a field (one value per cell); a parameter read once per run (a compartment
volume or category size, a dose amount, a lag or bioavailability, a condition on time whose
switch times are solved in advance: `CompiledModel.read_once`); times not strictly
increasing; times and values of different lengths. A series on a parameter read by the
initial conditions uses its value at the start time. The native backend and stacked batches
refuse a scenario with a series for now (`backend="jax"`, `batch="vmap"`).

## Mechanism: parameter doses

A dose is `(time, state, amount)` applied at a segment boundary. A series step is
`(time, parameter entry, value)` applied at a segment boundary: the parameter vector is set
there and held until the next. The backends already carry a parameter vector that changes
during a run (events), so the solve, outputs over time, ledger and derivatives (with
respect to the values, as with dose amounts) reuse that path.

`"linear"` uses a build of the model that reads `WT` as `WT + slope*(t - from)`, with
`slope` and `from` in two theta slots after the floor slots (`CompiledModel(ir,
linear_series=...)`, `lower.Evaluator.name`), set at each change point the same way; NaN
outside a solve reads as no line. `m.solve` and simulators pick that build when a scenario
gives a linear series, so the user never asks for it. One mechanism serves all three.

Simulator functions take the series as program inputs (`ser_t`, `ser_v`, ...); derivatives
with respect to other parameters are exact, forward and reverse (the replay sets the same
values per segment). In a batch every scenario carries the same series rows: one without a
series for a parameter gets a constant one at its own value. Derivatives with respect to the
series' values themselves are not offered yet (the program accepts their tangent).

- `"next"`: on `(t_{i-1}, t_i]` the value `v_i`; at `t0` the value of the first point at
  or after `t0` (or the last value).
- `"previous"`: on `[t_i, t_{i+1})` the value `v_i`; before `t_0`, `v_0`.
- An output at a change time `t_i` shows that point's own value `v_i` for both: with
  `"next"` the interval ending there (as a NONMEM row's prediction uses its own covariates),
  with `"previous"` the interval starting there. States are continuous at a change; only
  formulas that read the parameter differ.

## tenqsp-fit

`p.data(df, ..., interpolate="next")`: a covariate column that changes within a subject (an
individual) becomes a series for that subject; a constant column stays a number.
