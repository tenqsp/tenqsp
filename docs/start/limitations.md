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
