# CIRCT `calyx` Dialect

You have an adder, an XOR circuit and a register. Which values feed
the adder? When is the register allowed to capture the answer? How
does the controller learn the write is complete? The first question is
about **wiring**. The other two are about **control**. Calyx keeps
those descriptions separate so a hardware compiler can change the
schedule without losing the resources being scheduled.

This is useful in high-level synthesis (HLS), where a compiler turns
a program into hardware. Use Calyx when you need to name actions,
share a resource across those actions or express that one action must
wait for another. It has both explicitly timed constructs and actions
that report completion. A Calyx program is not necessarily a table of
fixed clock cycles.

## See the resources behind two expressions

The [mix.mlir](../examples/circt/mix.mlir) function also appears in
the [Handshake chapter](circt-handshake.md). For `a = 5` and `b = 3`
the sum is 8. The exclusive OR of `00001000` with `00000101` is
`00001101`, or 13. Both operations work on eight bits.

```mlir
func.func @mix(%a: i8, %b: i8) -> i8 {
  %sum = arith.addi %a, %b : i8
  %result = arith.xori %sum, %a : i8
  return %result : i8
}
```

```bash
circt-opt examples/circt/mix.mlir --lower-scf-to-calyx -o mix-calyx.mlir
```

The function had two data inputs and one result. The generated
`calyx.component` has two data inputs **plus** `clk`, `reset` and
`go`. The outputs are the data result and `done`. The caller now
needs a protocol for starting work and knowing when the result is
ready.

Read the declarations first. In this example the compiler creates
one `calyx.std_add`, one `calyx.std_xor` and a `calyx.register` for
the returned value. Each declaration can have several SSA results.
For the adder, those are the left input port, right input port and
output port. They do **not** represent three arithmetic results.

## Trace one group backward

Look in `calyx.wires` for the return group, named `@ret_assign_0` in
this build. Read the assignment destinations, not their textual order.

| Destination | Source | Why it is there |
|---|---|---|
| Adder left and right | Component inputs 0 and 1 | Compute the sum |
| XOR left | Adder output | Consume the sum |
| XOR right | Component input 0 | Use the original `a` again |
| Return register data | XOR output | Store the final result |
| Return register write enable | True while the group is active | Request the capture |
| Group completion | Return register's `done` | Let control advance after the write |

The two arithmetic operations occupy the same group. Their dependence
is a path through combinational logic, not a promise of an intermediate
register. Counting operations in the source function would predict
neither the number of registers nor a clock frequency. If that path
is too long, a redesigned schedule may have to save the sum and keep
the matching copy of `a` for the next step.

Now find `calyx.control`. Its sequence enables the group. If the
register's input is correct but the result is stale, start with
the group enable, write enable and completion signal. Changing the
XOR cell is unlikely to repair a missing register write.

## Types and attributes

Calyx operations use ordinary MLIR and CIRCT value types such as signless integers, function types, and hardware-related types from dependent dialects.

The important Calyx metadata is carried through operation attributes and interfaces. Component ports have names, directions, and dictionaries of port attributes. Common port attributes include `clk`, `reset`, `go`, and `done`, which identify the control interface required by a normal `calyx.component`.

Cells also expose port information. A register, for example, has `in`, `write_en`, `clk`, `reset`, `out`, and `done` ports. A memory has address, data, enable, clock, read data, and done-style ports. Library operators expose their input and output ports as SSA results.

The dialect uses a `Direction` concept with input and output cases. It also recognizes Calyx-specific attributes such as `external`, `static`, `share`, `bound`, `generated`, and `precious` during emission or lowering. Static groups carry latency information, and control operations such as repeat carry iteration counts.

For a beginner, the key point is that a Calyx SSA value often represents a named hardware port, not just a computed value. When you see `%r.in` or `%r.done`, that is a port of a cell, and assignments connect ports together.

## Operation reference

::: {.op-index dialect="calyx"}
:::

The 68 operations fall into four groups: structural containers, scheduled groups and assignments, control operations, and primitive/library cells.

### Components, Cells, Wires, and Groups

These operations define the main structural shape of a Calyx program:

```text
calyx.component
calyx.comb_component
calyx.wires
calyx.instance
calyx.primitive
calyx.group
calyx.comb_group
calyx.static_group
calyx.assign
calyx.group_done
calyx.group_go
calyx.cycle
calyx.undef
```

`calyx.component` is a stateful Calyx component with input and output ports, cells, wires, groups, and a control schedule. It normally has input ports marked `clk`, `reset`, and `go`, plus an output port marked `done`.

`calyx.comb_component` is the combinational version of a component. It contains combinational cells and wires but no full dynamic control schedule.

`calyx.wires` contains structural wiring, groups, combinational groups, static groups, and assignments. It is where the component's datapath is wired together.

`calyx.instance` instantiates another Calyx component. `calyx.primitive` instantiates an external primitive represented by an `hw.module.extern`.

`calyx.group` is a named scheduled action. It contains `calyx.assign` operations and ends with `calyx.group_done`. `calyx.comb_group` is a combinational group used to compute a condition or immediate value. `calyx.static_group` is a group with a known latency, and `calyx.cycle` creates a one-bit signal active at a specific cycle within that static group.

`calyx.assign` is a guarded or unguarded non-blocking assignment between ports. `calyx.group_go` and `calyx.group_done` model the start and completion handshake for a group. `calyx.undef` is a generic undefined value used before a real source is connected.

### Control Schedule

These operations describe when groups, components, and subprograms run:

```text
calyx.control
calyx.enable
calyx.seq
calyx.static_seq
calyx.par
calyx.static_par
calyx.if
calyx.static_if
calyx.while
calyx.repeat
calyx.static_repeat
calyx.invoke
```

`calyx.control` is the root of a component's schedule. It says how the component's groups execute.

`calyx.enable` runs one named group. `calyx.seq` runs nested control operations sequentially. `calyx.par` runs nested control operations in parallel and completes when all children complete. The `static_seq`, `static_par`, `static_if`, and `static_repeat` forms represent statically timed versions of the same ideas.

`calyx.if` and `calyx.while` use a one-bit condition port. They may reference a combinational group that computes the condition. `calyx.repeat` repeats a dynamic body a fixed number of times, while `calyx.static_repeat` repeats a statically timed body. `calyx.invoke` calls another component, maps input ports, and can map reference cells such as external memories.

This is the part of Calyx that feels software-like. The operations are not arithmetic themselves. They schedule hardware actions.

### Core Primitive Cells

These operations define common stateful or structural cells:

```text
calyx.constant
calyx.undefined
calyx.register
calyx.memory
calyx.seq_mem
```

`calyx.constant` creates a constant cell with an integer or floating-point attribute. `calyx.undefined` is the library-style undefined signal cell. `calyx.register` defines a register with input, write enable, clock, reset, output, and done ports. `calyx.memory` defines a memory with combinational read behavior, while `calyx.seq_mem` defines a memory with sequential read behavior.

Memory ops can have multiple dimensions. Their size attributes describe each dimension, and their address-size attributes describe the width needed to address each dimension.

### Combinational Standard Library Cells

These operations model standard Calyx library primitives:

<details>
<summary>27 names in this group</summary>

```text
calyx.std_add
calyx.std_sub
calyx.std_and
calyx.std_or
calyx.std_xor
calyx.std_lsh
calyx.std_rsh
calyx.std_shru
calyx.std_srsh
calyx.std_lt
calyx.std_le
calyx.std_gt
calyx.std_ge
calyx.std_eq
calyx.std_neq
calyx.std_slt
calyx.std_sle
calyx.std_sgt
calyx.std_sge
calyx.std_seq
calyx.std_sneq
calyx.std_mux
calyx.std_pad
calyx.std_slice
calyx.std_not
calyx.std_wire
calyx.std_signext
```

</details>

These are hardware cells rather than normal MLIR arithmetic ops. For example, `calyx.std_add` exposes left, right, and out ports. `calyx.std_mux` exposes condition, true, false, and output ports. Shift, compare, pad, slice, not, wire, and sign-extension cells follow the same port-based style.

The unsigned comparison cells include `calyx.std_lt`, `calyx.std_le`, `calyx.std_gt`, `calyx.std_ge`, `calyx.std_eq`, and `calyx.std_neq`. The signed comparison cells include `calyx.std_slt`, `calyx.std_sle`, `calyx.std_sgt`, `calyx.std_sge`, `calyx.std_seq`, and `calyx.std_sneq`.

### Pipelined and Floating-Point Library Cells

These operations model multi-cycle arithmetic and IEEE 754-style primitives:

```text
calyx.std_mult_pipe
calyx.std_divs_pipe
calyx.std_divu_pipe
calyx.std_rems_pipe
calyx.std_remu_pipe
calyx.ieee754.add
calyx.ieee754.mul
calyx.ieee754.divSqrt
calyx.ieee754.compare
calyx.ieee754.fpToInt
calyx.ieee754.intToFp
```

The pipelined standard cells have `clk`, `reset`, `go`, input, output, and `done` ports. They are not pure combinational operations. The floating-point cells model Berkeley HardFloat-style interfaces and expose control, rounding, exception, and done ports where needed.

### Complete Op List

For reference, the exact Calyx operation names in this revision are:

```text
calyx.assign, calyx.comb_component, calyx.comb_group, calyx.component, calyx.constant, calyx.control, calyx.cycle, calyx.enable, calyx.group, calyx.group_done, calyx.group_go, calyx.ieee754.add, calyx.ieee754.compare, calyx.ieee754.divSqrt, calyx.ieee754.fpToInt, calyx.ieee754.intToFp, calyx.ieee754.mul, calyx.if, calyx.instance, calyx.invoke, calyx.memory, calyx.par, calyx.primitive, calyx.register, calyx.repeat, calyx.seq, calyx.seq_mem, calyx.static_group, calyx.static_if, calyx.static_par, calyx.static_repeat, calyx.static_seq, calyx.std_add, calyx.std_and, calyx.std_divs_pipe, calyx.std_divu_pipe, calyx.std_eq, calyx.std_ge, calyx.std_gt, calyx.std_le, calyx.std_lsh, calyx.std_lt, calyx.std_mult_pipe, calyx.std_mux, calyx.std_neq, calyx.std_not, calyx.std_or, calyx.std_pad, calyx.std_rems_pipe, calyx.std_remu_pipe, calyx.std_rsh, calyx.std_seq, calyx.std_sge, calyx.std_sgt, calyx.std_shru, calyx.std_signext, calyx.std_sle, calyx.std_slice, calyx.std_slt, calyx.std_sneq, calyx.std_srsh, calyx.std_sub, calyx.std_wire, calyx.std_xor, calyx.undef, calyx.undefined, calyx.while, calyx.wires
```

## Transformations and conversions

The Calyx passes can be read as four related pipelines: prepare structured loops for Calyx, lower source IR into Calyx, compile Calyx control, and lower Calyx into FSM or hardware.

### Lowering into Calyx

`lower-scf-to-calyx` lowers SCF and standard MLIR operations into Calyx. It can choose a top-level function as the entry component and has options for source-location metadata and JSON memory content output.

`lower-loopschedule-to-calyx` lowers the LoopSchedule dialect into Calyx. This is useful when loop scheduling decisions are already represented before entering Calyx.

`calyx-affine-to-scf` lowers Affine to SCF while attaching information used by later SCF-to-Calyx or LoopSchedule-to-Calyx lowering.

`affine-parallel-unroll` fully unrolls `affine.parallel` operations in a Calyx-oriented way, wrapping unrolled bodies in `scf.execute_region` operations so they align better with `calyx.par`.

`affine-ploop-unparallelize` rewrites selected `affine.parallel` operations into `affine.for` forms by an attribute-provided factor.

`exclude-exec-region-canonicalize` canonicalizes legal operations while deliberately avoiding `scf.execute_region`, because the Calyx-oriented unrolling path gives those regions special meaning.

### Calyx Internal Transformations

`calyx-gicm` performs group-invariant code motion. It lifts operations that are not group assignments, `calyx.group_done`, or `calyx.group_go` out to wire scope. After this pass, groups mainly describe wiring between already-existing structures.

`calyx-go-insertion` inserts `calyx.group_go` signals into the guards of a group's non-hole assignments. This prepares groups for schedule compilation.

`calyx-compile-control` compiles a control program bottom-up. It creates groups that implement control operators, drives group go and done ports, and replaces control statements with the generated compilation groups.

`calyx-remove-groups` inlines group assignments and removes the group interface. It wires the component `done` output from the top-level control done behavior and adds the component `go` signal to assignments.

`calyx-remove-comb-groups` transforms combinational groups into proper groups by registering values read from ports and rewriting `invoke`, `if`, and `while` forms that use a combinational condition group.

`calyx-clk-insertion` passes the component clock to subcomponents that need a `clk` port. `calyx-reset-insertion` similarly connects component reset to subcomponents that need reset.

`calyx-native` calls out to the native Rust-based Calyx compiler, runs a specified native pass pipeline, and returns a valid Calyx dialect program.

### Lowering through FSM

`lower-calyx-to-fsm` lowers the Calyx control schedule to an `fsm.machine` nested inside the `calyx.control` region. The intermediate FSM still refers to Calyx groups and can be optimized before final materialization.

`materialize-calyx-to-fsm` gives that FSM explicit I/O: group done signals as inputs, group go signals as outputs, plus the top-level go and done ports.

`calyx-remove-groups-fsm` outlines the FSM to module scope, instantiates it in the Calyx component, replaces group go/done behavior with wires, and removes the remaining group structure.

### Lowering Out of Calyx

`lower-calyx-to-hw` lowers Calyx to the lower CIRCT hardware dialects. Components become HW modules, wires and assignments become hardware wiring, library cells lower to `comb`, `seq`, `sv`, or `hw` constructs where supported, and already-compiled control can become ordinary hardware logic.

### Complete Pass List

The exact Calyx-related pass names covered in this chapter are:

```text
affine-parallel-unroll, affine-ploop-unparallelize, calyx-affine-to-scf, calyx-clk-insertion, calyx-compile-control, calyx-gicm, calyx-go-insertion, calyx-native, calyx-remove-comb-groups, calyx-remove-groups, calyx-remove-groups-fsm, calyx-reset-insertion, exclude-exec-region-canonicalize, lower-calyx-to-fsm, lower-calyx-to-hw, lower-loopschedule-to-calyx, lower-scf-to-calyx, materialize-calyx-to-fsm
```

## Make the controller visible

First stop after adding the clock, reset and group guards:

```bash
circt-opt examples/circt/mix.mlir --lower-scf-to-calyx \
  --calyx-clk-insertion --calyx-reset-insertion --calyx-go-insertion
```

The return register now has explicit clock and reset assignments.
Notice the guard on its write enable: the group's `go` qualifies the
assignment. This explains how two groups can describe different
drivers of a shared resource without both being active at once.
Putting two writers in a parallel block does not by itself arbitrate
their conflict. Either guarantee mutual exclusion or supply distinct
resources.

For a coordinated path through controller generation, use CIRCT's
HLS driver:

```bash
hlstool examples/circt/mix.mlir --calyx-hw --ir --output-level=sv -o controlled.mlir
```

This emits **MLIR**, not a Verilog text file. In this build
`hw.module @mix` contains an instance named `"controller"` of
`@control_mix`. Look for the eight-bit `comb.add` and `comb.xor` in
the data path and the state updates in the control module. The
original group is no longer the unit of execution. Its job has been
distributed between signals in the controller and guarded assignments
in the datapath.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Calyx/Calyx.td)
- [Registers and groups created from arithmetic](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/SCFToCalyx/convert_simple.mlir)
- [Guarding assignments with group activation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Calyx/go-insertion.mlir)
- [Control compiled into state and wires](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Calyx/compile-control.mlir)
- [The HLS driver route through Calyx and FSM](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/Dialect/Calyx/simple_arith.mlir)
