# State-triggered events. Design note

Status: **built** (steps E1–E5, branch `feat/state-events`; decisions in ADR 0012). Notation agreed 2026-12-05 (`when …:`, optional
`event name … when …:`, `once`). Origin: 11 published BioModels refused for events (tenqsp-lab
sweep, 2026-12-04): BIOMD0000000087, 122, 187, 196, 241, 342, 541, 612, 632, 659, 822.

## 1. What it is

An event acts once, at the instant its condition becomes true, and what it changes stays
changed. That is the difference from a conditional (`k if C > MIC else 0`), which holds only
while its condition does.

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

What the 11 models need (34 events): state jumps 65 %, parameter assignments 44 % (3
counters), 19 repeating and 15 one-shot (all by conditions that never come back), no delays,
5 with `and`, 3 with an exact `==` (rewritten, §2.3).

## 2. Rules

### 2.1 Firing

1. An event fires when its condition goes from false to true: at the exact crossing found by
   the solver, or at the instant a jump (a dose, another event) makes it true.
2. Not at the start. The condition's status at t0 is taken after the doses at t0; an event
   whose condition is already true then waits until it goes false and true again. (SBML's
   trigger `initialValue="true"`; to act at the start, write the initial value.)
3. `once`: the event fires at most once per run.
4. At a firing instant the state reported is the state just after the event, as at a dose.

### 2.2 Assignments

5. Within one event, every right-hand side uses the values just before the event; then all
   targets are set together (`X = Y`, `Y = X` swaps).
6. Every event whose condition became true at an instant fires, in the order written; each
   sees the results of the ones before it, and fires even if one before it made its
   condition false again (SBML's persistent triggers). *(Revised after E4: the first build
   let an earlier event cancel a later one by making its condition false, so a redose at a
   trough cancelled a `once` event on the same trough.)*
7. **Cascades.** After the events of an instant are applied, conditions are evaluated again;
   an event made true by them fires at the same instant (SBML does the same). More than 100
   rounds at one instant is an error ("events trigger each other endlessly: a, b, a, …").
   Then extinction groups are settled (ADR 0005 decision 24) and conditionals re-aimed.
8. **Targets:** a compartment, a field (a formula per cell, e.g. `I = I/2`), a slice of a
   field (`B[s=R] = 0`, as in extinction groups), or a scalar parameter. Not definitions,
   observables, `t`, or parameters with one value per category. A target appears once per
   event. A parameter set only by events is declared as any other (`param tdiag=0`).
   *(Revised while building E1: the draft let an event declare a new name, NaN until set;
   that needed NaN parameter values everywhere a parameter is read. Declaring it is one line.)*
9. **A parameter assigned in an event** starts at its declared (or estimated) value and holds
   each new value until it is assigned again. Outputs that read it (`sol["doses"]`,
   observables) use the value in force at each output time.

### 2.3 Conditions

10. A condition is one scalar Boolean: comparisons of states (compartments, totals,
    integrals), `t` and parameters, joined by `and`, `or`, `not`. A condition that differs
    cell by cell is refused: "fires when" needs one answer for the whole model.
11. `==` and `!=` are refused, with the reason (a solver never lands exactly on a value) and a
    rewrite: `Rad17 == 0` → `Rad17 <= 0.5` (for a count) or `Rad17 < 1e-9`; `t == 30` →
    `t >= 30`.
12. A condition on parameters only (`when doses >= 3:`) can change only at an instant where
    something is assigned; it is checked there (rule 7).

## 3. Relation to what exists

- **Conditionals on a state** (`k if C > MIC else 0`) are unchanged.
- **Extinction groups** keep their notation and their rules (arming, staying extinct, noise
  floors, slices, disjointness). Inside the solver they share the event code: the crossing,
  the settling at one instant, the jump, the ledger, the derivatives. Existing extinction
  results do not change; the extinction tests guard that. A group that an event assigns into
  counts as fed (not held at 0 after an extinction), as a group a run doses into.
- **Doses** still come from the dosing schedule. An event adding to a state (`C = C + dose`)
  is booked in the ledger like a dose, under the event's name.

## 4. Representation

- **Notation** (`notation.py`): `_statements` already joins indented lines to the head line.
  A new handler for `when` / `event NAME [once] when … :` / `once when … :` reads the
  condition and the `name = formula` lines (no `d_t`, no nesting, no `if` block inside;
  one-line conditionals in formulas are fine). `when`, `event` and `once` join `_KEYWORDS`;
  `event` and `when` become reserved names (checked against existing names in the gallery and
  tests).
- **IR 0.13**: `EventSpec(name, condition: str, assign: tuple[tuple[str, str], ...],
  where: tuple = (), once: bool = False)`, `ModelIR.events`. 0.1–0.12 files load (empty
  tuple). An unnamed event is named by its position among the events (`event3`, the
  third), so the writer leaves such names out and the text reads back the same.
- **Builder**: `m.when(condition, {target: value, ...}, name=None, once=False)`. `if` cannot
  be used in Python (a keyword; a symbolic comparison cannot defer Python's `if`).
- **Writer, canonical, LaTeX, explain**: the block is written back as typed; canonical
  compares events by name (condition, assignments, once); LaTeX renders
  "when B > B_treat: C ← C + dose" lines after the equations; `explain` says what each event
  does in one sentence and lists them with the extinction groups.
- **Validation**: rules 8, 10, 11; names claimed; and the parameter restriction in §5.3.

## 5. Solving

### 5.1 Watching a condition

Each comparison in an event's condition is a root function `lhs - rhs`, watched like a
state conditional today: the direction that would change its truth, the `_TINY` offset, the
rule for a value standing exactly on its boundary (ADR 0005 decision 25). A compound
condition is watched through all its comparisons; when any crosses, the whole condition is
evaluated and the event fires if it went false → true (rule 1). Comparisons on `t` are root
functions too (not precomputed segment boundaries), since an event-assigned parameter may
move them.

After a crossing, the comparison's side is held on the side it crossed to (its value is ~0
there, of either sign by round-off) until the value is on that side by itself, a jump moves
it, or the value goes back past 0 by more than 64 eps of `|lhs| + |rhs|` (or of what it
moves over 64 eps of the time, if more, for a comparison with 0). The last case is a
value that touched the boundary and turned back (a treatment that makes the load fall at
once): the side then follows the value, so the next crossing is seen. The held side's watch
is at that distance, so the solver stops where it is released.

Per event, the run carries `was_true` (the condition's last status) and, for `once`, `armed`.

### 5.2 Settling an instant

At an event-solver stop, a boundary (doses), or after a cascade round:

1. evaluate every event's condition at the current (t, y, p); the ones with `was_true =
   false`, now true and armed fire, in written order, each applying its assignments (rule 6);
2. repeat while something fired (rule 7);
3. settle extinction groups (existing rule), re-aim conditionals and event comparisons;
4. record each firing: `(t, name)` for `sol.events`, the state change per target for the
   ledger.

### 5.3 Parameters that events assign

The run's theta becomes part of the carried state for the assigned slots (scipy: the mutable
`th` array already closed over by `fun`; JAX: `theta` and `theta_dot` move into the loop
state). Some quantities are computed once per run from the initial theta: initial values,
dose amounts and times, lags, bioavailability, closed-form time-condition roots, extinction
thresholds, cell widths and group weights. **A parameter that events assign may not appear in
any of these** (validation error naming the place, e.g. "`dose` is assigned in event `treat`
and also used as a dose amount; give the event its own parameter"). This keeps every
precomputed quantity correct without recomputing it mid-run.

### 5.4 Backends

- **scipy**: event comparisons join the watch list after the group and conditional events;
  settling as §5.2.
- **JAX**: event comparisons join `events(t, z)`; `was_true`, `armed` and the assigned theta
  slots join the loop state; settling is unrolled with `jnp.where` masks like extinction
  groups; a record buffer of firings (`EVENT_RECORDS`, as `EXTINCTION_RECORDS`) feeds
  `sol.events` and the ledger. Cascades run in a bounded `while_loop`.
- **native**: refused, with the reason, as other events today (`unsupported`). tenqsp-fit's
  `backend=auto` then uses JAX.
- **Stacked batches**: refused, as other events.
- **Formula models** (no states): events are refused.

## 6. Derivatives

First-order derivatives, exact, on both backends, as for extinction groups now
(docs/design/step4_4_gradients.md §5).

- **Event time**: the comparison that crossed gives `g`; `dt*/dθ = -(∂g/∂θ + ∂g/∂y · s +
  ∂g/∂p · ṗ) / (dg/dt)`, with `ṗ` the tangents of the assigned parameters.
- **Jump**: an event is a map `(y, p) → (y⁺, p⁺)`. Its tangent is taken with `jax.jvp` of
  that map at the state just before the event, moved along the event time:
  `s⁺ = J_y (s + f⁻ dt) + J_p ṗ + J_θ θ̇ − f⁺ dt`, and the same for `ṗ⁺` (with no rate term).
  Extinction (members set to 0) is the special case `J = 0` on its members.
- **Reverse mode** (replay): each segment records the assigned parameter values in force and
  the events that fired at its end; the replay applies the same maps at the event time
  shifted by `first_order_only(shift, THROUGH_EVENTS)`, as for extinction now.
- An instant with a cascade is differentiated through each round in order (the order is
  structural, held fixed nearby).
- Second derivatives through events: refused, as for extinction (`THROUGH_EVENTS`).
- Conditions on parameters only (rule 12) fire at instants set by other events; they add no
  event-time term of their own.

## 7. Results and ledger

- `sol.events`: `[(t, name), …]` in firing order.
- Ledger: the change each event makes to each state is a jump booked as `moved[state][name]`
  with kind `"event"`, so balances still close.
- Assigned parameters are returned as time series (`sol["doses"]`), piecewise constant.

## 8. Not now

- Delays (none of the 11 models uses one).
- Event priorities other than written order; SBML's `persistent="false"` (a trigger going false
  again before a delay ends); random events.
- Second derivatives through events.
- Importing SBML events (tenqsp-lab's converter), after this ships.

## 9. Steps and tests

| step | content | tests (mirror) |
|---|---|---|
| E1 | notation, IR 0.13, builder, validation, writer, canonical, LaTeX, explain | round trip and 0.12 files (test_v17 `…round_trip…`); every refusal in §2–§5.3 with its message; `test_notation_compartments` blocks |
| E2 | scipy: watching, settling, cascades, parameters, ledger, `sol.events` | closed forms: a jump at the exact crossing; a repeating timer (BIOMD 612 shape) firing period; `once`; a counter; same-instant order; a cascade; a dose that makes a condition true; not at t0; a field halved (BIOMD 196 shape); extinction results unchanged |
| E3 | JAX forward loop and forward sensitivities | scipy vs JAX on every E2 case; event time and jump derivatives against closed forms and finite differences (as `test_an_extinction_time_moves_with_the_death_rate`, `test_an_event_after_a_moving_event`) |
| E4 | reverse-mode replay | reverse = forward = finite differences on the E3 cases; second derivative refused |
| E5 | docs (language reference, guide page, limitations: events no longer planned), ADR 0012, native and batch refusals, two gallery models (196, 612 shapes) | native refusal message; docs examples run |

Each step ends with the fast suite green; E3/E4 also the slow derivative tests.
