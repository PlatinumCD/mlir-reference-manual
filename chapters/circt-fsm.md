# CIRCT `fsm` Dialect

A device accepts a job on `start` and stays busy until `done`. The
host can also withdraw a request with `cancel`. What should happen
if the host asserts `start` and `cancel` together?

That is a design decision. Neither the one-bit types nor a drawing
with two arrows leaving a circle answers it. In the controller below
**cancellation wins**. The `fsm` dialect makes that choice visible in
the order of transitions. After conversion to [Comb](circt-comb.md)
and [Seq](circt-seq.md), you would have to recover the same rule
from a network of multiplexers around a register.

## Read one clock edge at a time

Open [gate.mlir](../examples/circt/gate.mlir). The output reports
whether a job is already in progress. It does not predict whether
the next request will succeed.

```mlir
fsm.machine @Gate(%start: i1, %cancel: i1, %done: i1) -> (i1)
    attributes {initialState = "Idle", resNames = ["busy"],
                argNames = ["start", "cancel", "done"]} {
  %off = hw.constant false
  %on = hw.constant true
  fsm.state @Idle output {
    fsm.output %off : i1
  } transitions {
    fsm.transition @Idle guard { fsm.return %cancel }
    fsm.transition @Busy guard { fsm.return %start }
  }
  fsm.state @Busy output {
    fsm.output %on : i1
  } transitions {
    fsm.transition @Idle guard {
      %stop = comb.or %cancel, %done : i1
      fsm.return %stop
    }
  }
}
```

Start in `Idle`. The first transition seems redundant: why write
an arrow back to the state we already occupy? Because **taking that
arrow prevents any later arrow from firing**. Dropping it would
change the answer in the first row below.

| Before | start | cancel | done | After | Why |
|:--|--:|--:|--:|:--|:--|
| Idle | 1 | 1 | 0 | Idle | The first guard wins. |
| Idle | 1 | 0 | 0 | Busy | Only the second guard succeeds. |
| Busy | 0 | 0 | 0 | Busy | No guard succeeds; state holds. |
| Busy | 1 | 0 | 1 | Idle | Completion wins; Busy has no start transition. |

In the last row we deliberately **lose** a simultaneous new request.
A customer who expects back-to-back jobs without a gap needs a
different protocol. You could add a transition for `done && start`
that stays busy, with a higher-priority cancellation rule. You would
also need to arrange for the next job's data to load. Changing just
the light that says “busy” is not enough.

## From states to a register

```bash
circt-opt examples/circt/gate.mlir --convert-fsm-to-core --canonicalize \
  -o gate-hw.mlir
```

The result is an `hw.module` with clock and reset ports in addition
to the data ports. Look for `seq.compreg` and trace its input
backwards. In this encoding `Idle` is zero, `Busy` is one, and the
output is the register itself. Ignoring reset, the truth table
reduces to two cases:

```text
currently idle: next_busy = start AND NOT cancel
currently busy: next_busy = NOT (cancel OR done)
```

There is no loop executing those two lines in succession. Both
expressions can be evaluated continuously. The current state selects
which answer the register samples on the next edge. A rising edge
with reset asserted restores the initial state.

## Core Model

`fsm.machine` defines a machine. It has a symbol name, an initial state name,
a function type for inputs and outputs, optional port names, and a body region.
The body contains `fsm.state` operations and may contain `fsm.variable`
operations.

`fsm.state` defines one named state. It may have an `output` region that
computes the machine outputs for that state and terminates with `fsm.output`.
It may also have a `transitions` region containing `fsm.transition` operations.

`fsm.transition` names the next state. It may have a `guard` region terminated
by `fsm.return` with an i1 condition. If the guard is absent or empty, the
transition is enabled unconditionally. When multiple transitions exist, they are
prioritized in the order they appear. A transition may also have an `action`
region, where side-effecting transition work can happen.

`fsm.variable` declares an internal variable associated with each FSM instance.
`fsm.update` updates such a variable in a transition action region. This avoids
state explosion: not every piece of extended state has to become a distinct FSM
state.

The dialect defines one type, `!fsm.instance`, used by software-style
instantiation.

## Operation reference

::: {.op-index dialect="fsm"}
:::

## Instantiation Modes

The dialect has two ways to instantiate a machine because hardware and software
contexts have different execution models.

In a software-style context, `fsm.instance` creates an instance value and
`fsm.trigger` explicitly advances it. Each trigger represents one opportunity
for the machine to take a transition.

In a hardware-style context, `fsm.hw_instance` consumes inputs and produces
outputs continuously, with clock and reset operands. It is intended for lowering
into HW, Comb, Seq, and SV-style hardware.

This distinction is important. A state machine used as software control flow
needs explicit trigger points. A state machine used as hardware is naturally
clocked and continuously connected.

## Guards, Actions, and Variables

Transition guards describe whether a transition is enabled. Guards are
side-effect-free regions that return an i1. If several transitions are present
in a state's transition region, the first enabled transition wins.

Transition actions describe what happens when a transition is taken. Actions may
update variables using `fsm.update`, and they may contain other operations that
the relevant lowering path supports.

Variables provide extended state. Instead of creating a separate FSM state for
every counter value or data value, the machine can keep a variable such as
`cnt`, update it on transitions, and use it in later guards or output logic.

## Transformations and conversions

`fsm-print-graph` builds an FSM graph for each `fsm.machine` and prints a DOT
graph. This is a debugging and visualization pass, not a lowering pass.

`lower-calyx-to-fsm` lowers a Calyx control schedule into an intermediate
`fsm.machine` inside a Calyx component. `materialize-calyx-to-fsm` gives that
machine top-level group go/done I/O. `calyx-remove-groups-fsm` outlines the
machine and removes the original Calyx groups.

`convert-core-to-fsm` extracts FSM structure from an RTL netlist made of core
hardware dialects. It can use explicitly listed state registers or infer state
registers from names containing `state`.

`convert-fsm-to-core` lowers FSMs to HW, Comb, and Seq-style core hardware IR.
`convert-fsm-to-sv` lowers FSMs to SystemVerilog-oriented hardware, including
SV constructs and emitted enum typedef fragments. `convert-fsm-to-smt` lowers
FSMs into SMT models that can be used for safety-property checking; it can also
include an explicit time parameter.

## Make the priority rule fail

Generate SystemVerilog and run the [testbench](../examples/circt/gate-tb.sv).
It drives inputs before each rising edge and checks the output
after the register update. This avoids racing the simulator.

```bash
firtool gate-hw.mlir --format=mlir --verilog --strip-debug-info \
  --lowering-options=svVarDeclStyle=logic -o Gate.sv
iverilog -g2012 -s tb -o gate-sim Gate.sv examples/circt/gate-tb.sv
vvp gate-sim
```

The original passes. In a scratch copy, exchange the two
`fsm.transition` lines in `Idle`, then repeat the conversion and
simulation. The test stops with `start=1 cancel=1 done=0: expected 0,
got 1`. Both machines are well-formed. Both have the same states
and destinations. Even a test that covered every transition with
only one input high at a time could miss the error.

That distinction motivates [Verif](circt-verif.md): instead of hoping
a stimulus sequence happens to contain a collision, state the
property you want to hold for all allowed inputs.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FSM/FSM.td)
- [State, transition and machine definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/FSM/FSMOps.td)
- [How guards control variable updates](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/FSMToCore/guards.mlir)
- [State encoding and hardware instances](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/FSMToCore/basic.mlir)
- [Construction of the next-state logic](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Conversion/FSMToCore/FSMToCore.cpp)
