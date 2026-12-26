# CIRCT `verif` Dialect

The [controller test](circt-fsm.md) found a bug because we remembered
to drive `start` and `cancel` together. What if we had forgotten that
case? We can ask the opposite question: **is there any input for which
this controller accepts a job while cancellation is asserted?**

`verif` gives this question a place in the IR, next to the logic it
describes. A normal MLIR verifier can check that a Boolean signal has
the right type. It cannot infer that a high value on a wire called
`cancel` should prevent acceptance. Someone who knows the protocol
must say so.

## Make the property independent of the implementation

[priority.mlir](../examples/circt/priority.mlir) isolates the idle
state's acceptance logic. It has no registers. The two ports are
ordinary one-bit module inputs, so the formal checker can choose
either value for each.

```mlir
hw.module @Priority(in %start: i1, in %cancel: i1) {
  %one = hw.constant true
  %allow = comb.xor bin %one, %cancel : i1
  %accept = comb.and bin %start, %allow : i1
  %conflict = comb.and bin %accept, %cancel : i1
  %ok = comb.xor bin %conflict, %one : i1
  verif.assert %ok : i1
  hw.output
}
```

The first two calculations implement the policy. XOR with one
inverts a bit; `%accept` is true only when a request arrives and
cancellation is low. The last two calculations express the property:
**acceptance and cancellation must never coincide**. We do not
recompute the expected implementation and compare it with itself.
For example, a future design could add a capacity check and still
satisfy this property.

In a CIRCT build with JIT support, set `LIBZ3` to the path of the
compatible Z3 shared library, not the command-line executable.

```bash
circt-bmc examples/circt/priority.mlir --module Priority -b 1 \
  --shared-libs="$LIBZ3"
```

Expect `Bound reached with no violations!`. A bound of one suffices
for this **stateless** fragment: there is no past that could change
the answer. This does not prove that the full controller resets,
finishes work, or even enters its busy state.

## Break the logic, then break the test

In a scratch copy, change only the acceptance calculation:

```mlir
%accept = comb.and bin %start, %one : i1
```

It now accepts every request. Running the checker again gives a
counterexample like this:

```text
counterexample for Priority:
cycle 0:
  start = 0x1
  cancel = 0x1
Assertion can be violated!
```

That is a compact recipe for reproducing the bug in a simulator.
Now **keep the bug** and insert `verif.assume %allow : i1` before the
assertion. The checker reports no violations again. Why?

| start | cancel | Broken accept | Property holds? | Allowed under the new assumption? |
|--:|--:|--:|:--|:--|
| 0 | 0 | 0 | Yes | Yes |
| 0 | 1 | 0 | Yes | No |
| 1 | 0 | 1 | Yes | Yes |
| 1 | 1 | 1 | **No** | **No** |

The proof is now about a host that never cancels. It tells us
nothing about what happens when the host actually does. Remove that
assumption. Also consider a design stuck at `accept = 0`: it satisfies
the original assertion. To exclude it, add a separate requirement
that a request with cancellation low is accepted in this idle
fragment. A cover point for acceptance is a weaker but useful first
check: it asks whether acceptance is possible at all.

## Core concepts

### Assertions, Assumptions, and Coverage

The immediate assertion-like operations are `verif.assert`, `verif.assume`, and
`verif.cover`.

An assertion says "this property must hold." If the property can be false in a
formal run or simulation, that is a verification failure.

An assumption says "the checker may restrict the search to states where this
property holds." Assumptions are powerful because they prune the verification
space, but they also change what is being proven. A design can appear correct
under an unrealistic assumption, so assumptions should describe real environment
constraints.

A cover point says "try to find a trace where this property holds." Covers are
not failures. They are useful for proving that a testbench can reach interesting
states or that a feature is not dead.

All three operations accept an LTL property operand. They may also carry an
optional `i1` enable and an optional string label. The enable acts like a guard:
the property only matters when the enable is true. The label gives generated
output and diagnostics a stable name.

### Clocked Properties

The clocked forms are `verif.clocked_assert`, `verif.clocked_assume`, and
`verif.clocked_cover`. They attach the property to an explicit clock edge. The
edge is represented by the `ClockEdge` attribute, which can be `posedge`,
`negedge`, or `edge`.

In the [deadline example](../examples/circt/deadline.mlir) the
assertion supplies the clock. The temporal rule only says which
samples to compare. You can check that separation directly:

```bash
circt-opt examples/circt/deadline.mlir --verify-clocked-assert-like
```

Try replacing the assertion in a scratch copy with these two lines:

```mlir
%clocked = ltl.clock %rule, posedge %clk : !ltl.property
verif.clocked_assert %clocked, posedge %clk : !ltl.property
```

Even though the two edges agree, the pass diagnoses the nested
clock. Follow the operand of the assertion to the operation that
defines it: the sampling point has been specified twice. The
[implementation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/Verif/Transforms/VerifyClockedAssertLike.cpp#L70)
tests for `ltl.clock`. The diagnostic also mentions a disable
condition, but that wording does not correspond to a second LTL
operation in this revision. Inspect the diagnostic stream; this
pass can print the module as well as the error.

### Reset guards

`verif.has_been_reset` creates an `i1` signal that becomes true only after a
proper reset has been observed. It takes a clock, a reset signal, and an `async`
boolean attribute. This operation is useful for disabling assertions during
startup, before the design has reached a meaningful initialized state.

### Formal and Simulation Entry Points

`verif.formal` defines a formal unit test. Its body contains the hardware under
test, symbolic values, assumptions, assertions, and covers. The op has a symbol
name and a dictionary of parameters. Some parameters have conventional meaning
for test runners, such as `ignore`, `require_runners`, and `exclude_runners`.

`verif.simulation` defines a simulation unit test. Its region receives a
`!seq.clock` block argument and an `i1` init signal. It must end with
`verif.yield` carrying two `i1` values: `done` and `success`. The done signal
tells the simulator when the test is complete; the success signal tells whether
the test passed.

The `verif-lower-tests` pass converts these test operations into top-level
`hw.module` operations so downstream tools can run them.

### Symbolic Values

`verif.symbolic_value` creates an unconstrained value. Formal tools may assign
any concrete value to it, and that value may vary between timesteps. In a
formal test, symbolic values are how you say "let the checker choose the input
that exposes a failure."

The symbolic value op is valid inside `verif.formal` and `hw.module`. The
`verif-lower-symbolic-values` pass lowers it into a backend-friendly form, such
as a module input, an external-module boundary or a SystemVerilog wire marked as symbolic for
Yosys-style flows.

### Contracts

`verif.contract` describes a local specification for a piece of IR. Its body
contains `verif.require` and `verif.ensure` operations.

`verif.require` is a precondition. It describes what must be true about the
inputs or surrounding context for the implementation to be expected to work.

`verif.ensure` is a postcondition. It describes what the implementation promises
when the requirements hold.

Contracts have two related uses. When checking a contract, requirements become
assumptions and ensures become assertions. When applying a contract as a
simplification in another verification task, requirements become assertions and
ensures become assumptions. This distinction matters because a contract is both
a thing to prove and a thing that can help prove larger properties.

### Explicit Checking Problems

`verif.bmc` represents a bounded model checking problem. It has a `bound`, a
number of externalized registers, an array of initial register values, and three
regions: `init`, `loop`, and `circuit`. The conversion to SMT unrolls this
structure into an MLIR program that asks whether the checked property can fail
within the bound.

`verif.bmc.trace` is an internal marker for reporting a named signal at
a particular step of a counterexample. It records a value, not another
condition the design must satisfy.

`verif.lec` represents logical equivalence checking between two circuit
regions. The two regions must have matching input and output signatures. It can
optionally produce an `i1` result saying whether equivalence has been proven.

`verif.refines` represents refinement checking. The second circuit refines the
first when, for each input, the possible outputs of the second are a subset of
the possible outputs of the first. For deterministic combinational circuits,
this is equivalent to logical equivalence. For nondeterministic circuits,
refinement allows the implementation to remove choices. A specification
that permits either 0 or 1 can be refined by a circuit that always
returns 0. The reverse is not true. The current operation is for
combinational circuits, not registers or memories.

`verif.yield` terminates the regions used by `verif.bmc`, `verif.lec`,
`verif.refines`, and `verif.simulation`.

## Operation reference

::: {.op-index dialect="verif"}
:::

## Transformations and conversions

| Pass | Role |
| --- | --- |
| `combine-assert-like` | Conjoins multiple asserts or assumptions in a block into one assert and one assumption. |
| `fold-assume` | Folds the block assumption into assertion enables, after `combine-assert-like`. |
| `prepare-for-formal` | Prepares a top-level `hw.module` for formal verification. |
| `verify-clocked-assert-like` | Validates clocked assert, assume, and cover operations. |
| `verif-lower-tests` | Converts `verif.formal` and `verif.simulation` into top-level `hw.module` tests. |
| `lower-contracts` | Applies contracts in modules and emits formal tests that check them. |
| `verif-lower-symbolic-values` | Lowers `verif.symbolic_value` into blackbox instances, symbolic wires or inputs. |
| `simplify-assume-eq` | Replaces symbolic values that are assumed equal to other values. |
| `strip-contracts` | Removes `verif.contract` ops by replacing them with their operands. |
| `lower-ltl-to-core` | Converts LTL and Verif operations to Core for supported overlapping properties. |
| `lower-verif-to-sv` | Converts Verif constructs to SystemVerilog-oriented operations. |
| `convert-verif-to-smt` | Converts Verif operations to SMT operations for solver-backed checking. |

## Lowering Paths

The SystemVerilog path is used when verification intent should become emitted
hardware verification code. `lower-verif-to-sv` converts `verif.assert`,
`verif.assume`, `verif.cover`, and their clocked variants into SV property
operations. It also lowers `verif.has_been_reset` into
SystemVerilog-oriented constructs. This path is natural when the output is a
SystemVerilog design or testbench that another simulator or formal tool will
consume.

The SMT path is used when the compiler wants to build a solver problem inside
MLIR. `convert-verif-to-smt` lowers assertions, assumptions, logical
equivalence checks, refinement checks, and bounded model checks into SMT,
`scf`, `arith`, and `func` operations. The pass has a `rising-clocks-only`
option that affects how `verif.bmc` is lowered.

The LTL-to-Core path is narrower. `lower-ltl-to-core` can convert LTL and Verif
constructs to Core when the properties fit the supported form, such as
overlapping properties without delays.

## Pick a checking path

```bash
circt-opt examples/circt/priority.mlir --lower-verif-to-sv
```

Look for `sv.assert_property` on the same condition. Lowering
preserves the obligation for a downstream tool; it does not
discharge it. In simulation the assertion observes the input
sequences you actually drive. A bounded checker searches the
allowed input sequences up to its bound. Equivalence checking
instead asks whether two implementations agree on their outputs.
They could agree and **both** violate the cancellation rule.

For a sequential design, write down the sampling edge, initial
state, reset assumptions and the number of cycles a failure needs
before interpreting any result. If the rule says “one cycle later,”
start with [LTL](circt-ltl.md) to describe that delay.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Verif/Verif.td)
- [Passing and failing combinational checks](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/circt-bmc/comb.mlir)
- [Counterexample reporting](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/circt-bmc/counterexample.mlir)
- [Named signals at each step](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Verif/bmc-trace.mlir)
- [Checking and applying contracts](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Verif/lower-contracts.mlir)
