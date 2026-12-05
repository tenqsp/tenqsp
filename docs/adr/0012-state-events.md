# ADR 0012 — Events triggered by the model's state (`when …:` blocks)

- **Status:** Accepted by the project lead, 2026-12-05 (notation agreed the same day;
  merged in PR #63).
- **Related:** ADR 0005 decisions 24–25 (extinction groups, conditions on a boundary),
  ADR 0006 (conditionals), ADR 0009 (the differentiable backend), ADR 0011 (native).
- **Design note:** `docs/design/state_events.md`.
- **Code:** `src/tenqsp/notation.py` (`event`), `model.py` (`Model.when`), `ir.py`
  (`EventSpec`, IR 0.13), `validate.py` (`check_events`), `compile.py` (`_parse_events`,
  `event_values`, `event_jump`), `backends/scipy_backend.py`, `backends/jax_backend.py`,
  `backends/jax_replay.py`, `ledger.py`, `results.py`.

## Context

A sweep of 89 published BioModels through TenQSP found no wrong answers, but 11 models were
refused because they use events: a jump in a state, or a lasting change of a parameter, when
a state crosses a value (BIOMD0000000087, 122, 187, 196, 241, 342, 541, 612, 632, 659, 822;
34 events). A conditional (`k if C > MIC else 0`) holds only while its condition does; it
cannot count, remember, or move a state.

## Options considered

1. **Conditionals only**, with helper states to remember (a state that switches from 0 to 1):
   possible for some, unreadable, and still no jump in a state.
2. **Events as doses scheduled by a condition**: covers jumps, not parameter changes or
   counters.
3. **General events**: a condition and assignments to states and parameters, fired on a
   false-to-true crossing, as SBML's events without delays.

## Decision

Option 3, with these rules (the design note has the full list).

1. **Notation.** `[event name] [once] when condition:` followed by indented
   `target = formula` lines; Python `m.when(condition, {target: formula}, name=, once=)`.
   `when`, not `if`: Python's `if` cannot be overloaded, and the notation keeps the same word.
2. **Firing.** On each false-to-true change of the condition: at the exact root, or at the
   moment a dose or another event makes it true. Never at the start (the condition's value
   after the doses at t0 is where it begins; SBML's `initialValue="true"`). `once`: at most
   once per run.
3. **Order.** All formulas of one event read the values before it; every event whose
   condition became true at one moment fires, in written order, each seeing the ones
   before, even if an earlier one makes its condition false again (SBML's persistent
   triggers: a redose at a trough must not cancel a `once` event on the same trough);
   conditions are then checked again and an event made true fires at the same moment (more
   than 100 rounds: an error).
   Then extinction groups are settled and conditionals aimed again.
4. **Targets.** A compartment, a field, a slice of a field, or a scalar parameter. A
   parameter set by events is declared (`param doses=0`). It may not appear in anything
   computed once before the run (starting values, dose amounts, lags, bioavailabilities,
   weights, volumes); validation names the place. So nothing precomputed goes stale.
   (Revised while building: the design draft let an event create a parameter, NaN until
   set; that needed NaN parameter values wherever a parameter is read.)
5. **Conditions.** One true/false value for the whole model; `==` and `!=` refused with a
   rewrite; a condition that differs cell by cell refused. Each comparison is watched as a
   root function `lhs - rhs`, as conditionals are (ADR 0005 decision 25); after a crossing
   its side is held until its value agrees, a jump moves it, or the value goes back past 0
   by more than round-off (64 eps of |lhs| + |rhs|, or of what it moves over 64 eps of the
   time, if more: it touched the boundary and turned), so
   a value standing on the boundary does not fire twice, and one that turns back is watched
   for the next crossing (revised before release: without the last clause, a dose that
   turned the value straight back hid every later crossing). A comparison on `t` is watched too (not precomputed), since
   an event may move it.
6. **Both backends.** scipy and JAX; same events, states and parameters (tests compare
   them on every event model). The JAX program carries theta, the conditions' last values,
   the sides held and a record of firings (1024 per run) in its loop state; a bounded
   `while_loop` settles each moment. Native and stacked batches refuse events, with the
   reason.
7. **Outputs.** At an event's time (to 4 units of round-off, the root finder's resolution)
   outputs show the state just after it, on both backends and in the ledger, as at a dose.
   `sol.events` lists the firings; parameters set by events are returned over time; the
   ledger books each jump under `"event <name>"`.
8. **Derivatives.** First order, exact, forward and reverse. The event time moves by
   `-dg/(dg/dt)`; the whole moment (groups zeroed, doses, every round of events, groups
   zeroed again) is a map of the state, theta and time, differentiated with `jax.jvp`
   (forward) or applied again in the replay at the recorded segment's end (reverse; the
   record keeps 8 rounds per moment, deeper cascades refuse reverse derivatives). Second
   derivatives through events are refused, as for extinction groups and switches.
9. **Extinction groups stay separate statements**, with their own rules; they share the
   solver machinery. A group an event adds to counts as fed.

## Consequences

- The 11 BioModels can be written (3 use `==`, which must be rewritten as an inequality).
- IR 0.13; files of 0.1–0.12 load unchanged.
- `when`, `event` and `once` are reserved words.
- Not done: delays, priorities other than written order, SBML's `persistent="false"`,
  random events, importing SBML events.
- A pre-existing problem found while testing (not caused by events): forward derivatives on
  the JAX backend can fail just after a bolus when the derivative carried starts at exactly
  0 and a state is large; to be fixed separately.
