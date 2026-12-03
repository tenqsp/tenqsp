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
- **Parameters are constant during a run.** A value that changes over time (weight,
  creatinine clearance, a concomitant drug) can be written as a formula of `t` with a
  conditional (`x1 if t < 24 else x2`), but there are no per-subject tables of values over
  time.
- **No events triggered by a state** (planned). A rate may depend on a state through a
  condition (`k if C > MIC else 0`), and an [extinction group](../reference/notation.md#extinction)
  sets a population to 0 below a threshold, but a jump in a state, or a change that lasts,
  when a state crosses a value ("when glucose falls below 3, add 10 to insulin") cannot be
  written. Doses and conditions on `t` cover events at known times.
- **No circular definitions.** Named formulas that depend on each other (`a = b + 1`,
  `b = 2*a`) are refused: they are algebraic equations to be solved at every step (a DAE),
  and TenQSP solves ODEs. Solve the equations by hand where you can, and write the solution.
- **A rate cannot appear inside a formula** (`d_t(X)` on a right-hand side, SBML's
  `rateOf`): name the rate as a formula and use the name in both places,
  `rX = k*A - kel*X`, `d_t(X) = rX`, `E = Emax*rX`.

## Doses

- **No steady-state doses.** Give the doses that lead to the steady state (`ADDL`, `II`), or
  start from a pre-run state ([Simulation and exploration](../guide/simulation.md)).
- From NONMEM dose tables, **resets** (`EVID` 3 or 4) and **rates or durations modelled in
  the model** (`RATE` = -1 or -2) are refused ([Doses and regimens](../guide/doses.md)).

## Estimation and exchange

- **TenQSP itself does not estimate.** It gives exact derivatives for an optimizer or a
  sampler ([Gradients and sensitivities](../guide/gradients.md)), and
  [tenqsp-fit](https://tenqsp.github.io/tenqsp-fit/) uses them to fit models.
- **Many subjects:** a function built for derivatives is compiled once per scenario *shape*
  (how many doses go where, how many output times). Subjects with different shapes can be
  padded to one ([Performance](../background/performance.md#many-subjects)).
- **No SBML import, and no export** to NONMEM, Monolix or nlmixr2 code.
