# What TenQSP does not do yet

TenQSP refuses what it does not support, with a message, rather than doing something
different from what you meant. This page lists those limits in one place, so you don't have to
find them one refusal at a time.

Problems found in released versions, and their fixes, are a different list:
`tq.known_issues()` and `tq.check_updates()` ([Install](install.md#known-issues-and-updates)).

## Models

- **A model with equations is solved numerically**, also linear one- to three-compartment
  PK: exact to the solver's tolerance, but slower than a formula would be. If you know the
  closed form, write it as a [model given by formulas](../guide/formulas.md), which needs
  no solver.
- **Parameters given over time** (`tq.series`: a weight or a creatinine clearance per
  visit, [Simulation and exploration](../guide/simulation.md#parameters-over-time-tqseries))
  have no derivatives with respect to their values: such a parameter cannot be in `wrt`
  (refused). The other parameters' derivatives are exact. The native backend and stacked
  batches refuse series.
- **No circular definitions.** Named formulas that depend on each other (`a = b + 1`,
  `b = 2*a`) are refused: they are algebraic equations to be solved at every step (a DAE),
  and TenQSP solves ODEs. Solve the equations by hand where you can, and write the solution.
- **A rate cannot appear inside a formula** (`d_t(X)` on a right-hand side, SBML's
  `rateOf`): name the rate as a formula and use the name in both places,
  `rX = k*A - kel*X`, `d_t(X) = rX`, `E = Emax*rX`.

## Doses

- **Doses at steady state** (`steady=True`, `SS=1` and `SS=2`) take forward derivatives
  only: `derivatives="reverse"` is refused, and `"auto"` picks forward. Forward is exact
  but costs one direction per parameter in `wrt`, so with many parameters it is slower than
  reverse would be. Second derivatives through a steady state or a reset need the JAX
  backend (the default); the native backend gives first derivatives only.
- **Stacked batches refuse steady state and resets.** The scipy, JAX and native backends
  run them ([Doses and regimens](../guide/doses.md#steady-state-doses-and-resets)).
- **Infusions whose duration or rate the model sets** (`duration centr = D1`, `RATE` = -1
  or -2) run on the scipy and JAX backends; the native backend and stacked batches refuse
  them.
- **A dose at steady state needs a model without events** (`when ...:` blocks): the cycles
  would have to replay them. Give the doses that lead to the steady state, or start from a
  pre-run state ([Simulation and exploration](../guide/simulation.md)).

## Estimation and exchange

- **TenQSP itself does not estimate.** It gives exact derivatives for an optimizer or a
  sampler ([Gradients and sensitivities](../guide/gradients.md)), and
  [tenqsp-fit](https://tenqsp.github.io/tenqsp-fit/) uses them to fit models.
- **Many subjects:** a function built for derivatives is compiled once per scenario *shape*
  (how many doses go where, how many output times). Subjects with different shapes can be
  padded to one ([Performance](../background/performance.md#many-subjects)).
- **No SBML import, and no export** to NONMEM, Monolix or nlmixr2 code.
