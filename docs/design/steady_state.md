<!--
SPDX-FileCopyrightText: 2026 Yonsei University Health System
SPDX-License-Identifier: Apache-2.0
-->
# Steady-state doses, resets and model-set rates

Status: API approved 2026-12-06; phase 1 built (2026-12-06): steady state and resets in
regimens, tables, the scipy and JAX solves, batches and simulator functions with forward
derivatives. Phase 2 built (2026-12-06): model-set durations and rates, infusions, steady
state and resets in model files, `m.to_text()`, RATE -1/-2 in tables. Phase 3 to come.

## API

```python
tq.bolus("depot", 100, start=0, every=12, n=7, steady=True)   # SS=1
tq.bolus("depot", 100, start=0, every=12, steady="add")       # SS=2
tq.infusion("centr", amount=100, duration=2, start=0, every=12, n=7, steady=True)
tq.reset(at=48)                                               # EVID 3
tq.reset(at=48) + tq.bolus("depot", 100, times=[48])          # EVID 4: the reset first
tq.infusion("centr", amount=100, duration="model")            # RATE=-2
tq.infusion("centr", amount=100, rate="model")                # RATE=-1
```

```tq
dose depot at t=0 to 144 every 12: 100 steady
dose depot at t=0 to 144 every 12: 100 steady add
reset at t=48
dose centr at t=0 to 72 every 12: 100 over 2
dose centr at t=0: 100 over D1
duration centr = D1
rate centr = R1
```

`regimen_from_table` reads SS (1, 2) with II, EVID 3 and 4, and RATE -1 and -2.

## Meaning

- **`steady=True` (SS=1)** on a regimen repeated every `II` (`every=`): at the regimen's
  first time `t`, the state is replaced by the periodic steady state that this dose, given
  every `II` forever, reaches just before a dose; then the dose at `t` is given and the
  regimen goes on. Everything before `t` is forgotten (NONMEM: the compartments are reset).
- **`steady="add"` (SS=2):** what the regimen adds at steady state, `y* - y_start` (the
  steady state as for SS=1, minus the run's starting values: for a PK model starting empty,
  the steady-state amounts), is *added* to the state just before `t` (superposition, as
  NONMEM assumes; exact for linear models whose starting values are their own baseline).
- **`tq.reset(at=t)` (EVID 3):** at `t` the state goes back to the run's starting values
  (the model's own, with the scenario's `initial=`), parameters set by events go back to
  their starting values and `once` events may fire again. With a dose at the same time
  (EVID 4) the reset comes first.
- Order at one time: reset, then SS=1 replacement, then SS=2 addition, then the doses.
- The steady state is computed with the parameters as they are at `t`, including parameters
  given over time (`tq.series`) at their value at `t` (NONMEM: the SS record's own values);
  the cycles are a hypothetical history with the parameters constant. After `t` the run
  follows the series. Refused: no interval; an infusion longer than its interval; two steady
  regimens at one time with different intervals; a model with events (the cycles would have
  to replay them).

## Mechanism

**Pieces.** After a reset or an SS=1 replacement at `t` the run does not depend on the
state before `t`. A run is cut at those times into consecutive pieces; each piece is an
ordinary run from a given starting state (`initial`), and the pieces' outputs, ledgers and
event lists are joined. A row before the doses at a cut time (`at_dose`, `tq.before`) reads,
at a steady state, the steady state (it stands for the dosing history: the trough before the
steady dose), with an added one on top; at a reset alone, the end of the piece before.
An SS=2 addition starts the next piece from the previous piece's end plus
the steady state. The backends are unchanged except that the starting state becomes an input
with a tangent (below). In a batch every piece is one more run.

**The steady state** is the fixed point `y* = Φ(y*)`, with `Φ(y)` the state one interval
after starting from `y` just before the dose(s), giving them, integrating to `t + II`.
Found by repeating cycles (the rule of `pre_run(until="steady")`: two cycles in a row end in
the same state within the tolerances), giving up with an error after `t_max`.

**Derivatives** (simulator functions): by the implicit function theorem,
`dy*/dθ = (I - Φ_y)^-1 Φ_θ`, with `Φ_y` (n × n, forward derivatives with respect to the
starting state) and `Φ_θ` from the same program over one interval. The starting state of a
piece is a program input with a tangent (`y_start` in `jax_backend._program`, today fixed).
Cost: n extra directions per cycle map; refused above a number of states where the dense
solve is unreasonable. Reverse derivatives: through the same rule.

**Model-set rates (RATE -1/-2).** `duration centr = D1` / `rate centr = R1` are compartment
properties like `lag`: formulas of parameters, read once per run. An infusion with
`duration="model"` keeps its amount and takes its duration from the formula (its rate is
amount / duration); `rate="model"` the reverse. The infusion's stop time then moves with the
parameter, as a lag moves a dose (`arrive` in `jax_backend`), with derivatives.

## As built (phase 1)

- **Regimen events.** `Bolus` and `Infusion` carry `steady` (`"replace"` or `"add"`) and
  `interval` on the first event of a steady regimen; `Reset(time)` is a third kind of
  event. `to_list`/`from_list` (kind `"reset"`), `repr`, `+` and equality cover them;
  `Regimen.cuts` says whether a regimen has any, `Regimen.plain()` drops them.
  `tq.bolus(..., steady=)` and `tq.infusion(..., steady=)` need `every=`; `n` may be left out
  (one dose at steady state).
- **Plan** (`steady.make_plan`): cuts at the resets and steady doses in `[t0, t1]`; a piece
  per stretch, holding the doses *given* in it (flags dropped); output rows assigned by
  `output_rows` with the cut times counted as dose times. A before-row at a steady-state cut
  is read at the start of the cut's own piece, before its doses (the steady state, or the
  state with the added one; also after a reset at the same time); at a reset alone it reads
  the end of the piece before (the starting values for a cut at `t0`). The jump is booked at
  the cut before those rows, so the ledger closes. A cut at the last output time
  gets a short solve read only at its start. Each piece but the last has an extra
  before-row at its end (its end state), dropped from the output.
- **Edges decided.** Doses given before a reset or SS=1 are forgotten: the rest of an infusion
  running then and a lagged dose not yet arrived (as NONMEM ends infusions in progress at a
  reset). Before an SS=2 time such a dose is refused (it would have to be carried into the
  next piece). The cycle map gives the steady doses with their lags and bioavailabilities;
  a bolus lag not shorter than the interval, or an infusion whose lag plus duration exceeds
  it, is refused. SS=1 and SS=2 at one time both apply, in that order (two fixed points).
- **Steady state.** Cycles `y <- Phi(y)` from the run's starting values; converged when
  the change is within the tolerances and, with a rate of convergence `q` known, the
  estimated distance left (`err q / (1 - q)`) is too, or the change is below a tenth of the
  tolerances (integration noise); when `q` is steady within 1 % over three cycles the
  iterate jumps ahead geometrically (kept only if finite and keeps non-negative states
  non-negative; the next cycles check it). At most 1,000 cycles. Host solves (`steady.solve`):
  one backend solve per cycle. JAX (`steady_function`): a `while_loop` with the same rule.
- **Parameters given over time.** The cycles hold every series at its value at `t`
  (`series.frozen`: a one-point series of the same kind, so a line keeps its slope and start
  slots, with slope zero), on both backends; the pieces after `t` use the series. A series
  may change anywhere, inside the first interval too. Series values are data, not `wrt`
  inputs, so the derivatives of `y*` with respect to the other parameters are unchanged.
- **JAX functions.** The program takes `dot["y_start"]` (a tangent of the starting state).
  A scenario becomes K pieces run by one `lax.scan`; each piece's start is data (starting
  values, end of the piece before, steady state), plus an added steady state, so plain and
  pieced scenarios share one build and one `vmap`. `dy*/dx = (I - Phi_y)^-1 Phi_x` from one
  run of `p + n` directions at the steady state; refused above 500 states. A moved dose time
  past its piece's end (where a cut follows) gives `BAD_REGIMEN`; the time of a dose at a cut
  cannot be in `wrt`. Batches (`sim.batch`, JAX) group pieced scenarios by all their times.
- **Second derivatives.** The steady state gets its derivative from one Newton step on
  `y = Phi(x, y)` from a first-order start (`y*` moved by `D0 dx`), exact to second order
  and plain JAX, so `jax.hessian`, jvp over jvp and jvp over `jax.linearize` all apply.
- **Native backend** (ADR 0011). `backend="native"` runs each piece with the native solver
  (`native.program.native_run`, the JAX program's calling form) and each steady state in one
  native call (`native_steady`, `bdf_template.steady_one`): the cycles with the same rule
  (jumping ahead included), then one run of `p + n` directions from `y*`; the linear solve
  for `D` and the Newton polish stay in JAX. First derivatives only (a second refuses with
  the reason); refused, as for plain runs, for events, noise floors, series and model-set
  infusions.
- **Refused for now:** reverse derivatives (`derivatives="auto"` picks forward),
  `batch="stacked"`, `pre_run(until="steady")` with such a regimen.

## As built (phase 2)

- **Model description (0.14).** `DurationSpec` / `RateSpec` (`durations`, `rates`: place
  and formula, like `LagSpec`); `DoseSpec` gains `duration` (text: a number or a formula),
  `steady` and `interval` (the first time's dose at steady state); `ResetSpec(times)`
  (`resets`). Python: `m.infusion_duration`, `m.infusion_rate`, `m.dose(duration=,
  steady=)` (`steady=(mode, interval)` for one time; otherwise the times' even spacing),
  `m.reset(times=)`. The notation reads `duration X = f`, `rate X = f`, `reset at t=…` and
  the suffixes `over f`, `steady`, `steady add` on a dose line (`steady` only with `to …
  every …`); the writer writes them back, a steady line always as `t0 to tN every I`.
  Validation: durations and rates parameters only, one number, > 0 (also on the values a
  run uses); `over` only into a compartment or one element.
- **Regimen.** `Infusion` gains `model` ("duration" or "rate"), `total` (the amount) and
  `formula` (a dose line's `over D1`; internal); `duration` and `rate` are then None and
  `stop` raises (known only at run time). `to_list` omits duration and rate for them.
- **Compiled model.** `rate_exprs`: one formula per `duration`/`rate` place and per distinct
  `over` formula, `rate_kinds` (1 duration, 2 rate), `rate_values(theta)` (checked > 0),
  `infusion_numbers(f, values) -> (duration, rate, formula index)` (the clear error for
  "model" without a line), and `model_regimen(theta)`: the model's doses as a regimen when
  they include an infusion, a steady dose or a reset (`doses_as_regimen`), amounts at
  `theta`. `steady.regimen_to_run` applies it at the top of both backends' `solve` and in
  `jax_backend._prepare`; `sim.function` converts such scenarios first (refusing a `wrt`
  parameter that a dose amount uses, since the amount is then a number); pre-runs convert
  and use numbers (`steady.numeric_infusions`).
- **Host solves** take each model-set infusion's numbers at the run's theta (start + duration,
  rate x share). `make_plan` checks steady-state infusions with the model's duration.
- **JAX.** `_prepare` adds `i_formula` (the formula index per infusion slot, -1 none) and
  `i_share` when the model has any such formula. `arrive` (program, replay) takes the
  formula's value at theta: duration: stop = start + D, rate = amount / D; rate: rate = R x
  share, stop = start + amount / (R x share), amount = rate x (stop - start) as given (so
  `wrt` on the amount and start still works). The program's jvp of its inputs carries the
  moving stop, so forward, steered and replayed (reverse) derivatives follow, as for a lag;
  a value not > 0 sets `BAD_ARRIVAL`. Pieced runs (steady state) use the same inputs. `wrt`
  on a model-set infusion's rate or duration is refused.
- **Refused:** `batch="stacked"` and `backend="native"` when a scenario has such an
  infusion (the native program and the stacked program do not carry `i_formula`).

## Phases

1. Steady state and resets: regimens, tables, scipy and JAX solves, simulator functions with
   forward derivatives, batches. **Done.**
2. Model-set rates and duration; infusions, `steady` and `reset` in model files
   (`m.to_text()` round trip). **Done.**
3. A steady-state section in Tutorial 14; reverse derivatives (not in phase 1).
