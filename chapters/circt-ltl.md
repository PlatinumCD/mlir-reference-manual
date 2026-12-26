# CIRCT `ltl` Dialect

“When a request arrives, acknowledge it within three cycles.”
Does an acknowledgement on the same edge count? Does the deadline
start when the requester raises its signal or when the receiver
accepts it? A designer and a testbench author can agree with the
sentence and still disagree on every one of those points.

CIRCT uses `ltl` to express temporal behavior in terms of sampled
events. For this example, take `req` to be a one-cycle indication
that a request **was accepted**. We require an acknowledgement at
one of the **next three** rising edges. The same edge does not count.
[Verif](circt-verif.md) says what to do with that rule: assert it,
assume it, or look for a covering trace.

## Test the boundary on paper

Each column is a rising edge. Assume there are no other requests.

| Signal or trace | 0 | 1 | 2 | 3 | 4 | Verdict for the request at 0 |
|:--|--:|--:|--:|--:|--:|:--|
| `req` | 1 | 0 | 0 | 0 | 0 | Opens the window |
| Early `ack` | 1 | 0 | 0 | 0 | 0 | Fails |
| Prompt `ack` | 0 | 1 | 0 | 0 | 0 | Passes |
| Last possible `ack` | 0 | 0 | 0 | 1 | 0 | Passes |
| Late `ack` | 0 | 0 | 0 | 0 | 1 | Fails |

It is worth writing these traces before writing the IR. They
distinguish an off-by-one error from a genuine misunderstanding of
what the protocol promised.

## Encode the deadline

[deadline.mlir](../examples/circt/deadline.mlir) has three inputs and
no output signal. It describes a check, not an acknowledgement
generator.

```mlir
hw.module @Deadline(in %clk: i1, in %req: i1, in %ack: i1) {
  %response = ltl.delay %ack, 1, 2 : i1
  %rule = ltl.implication %req, %response : i1, !ltl.sequence
  verif.clocked_assert %rule, posedge %clk : !ltl.property
  hw.output
}
```

The first constant of `ltl.delay` is the earliest offset. The
second is the **additional** range, not the last offset. Here the
valid offsets run from 1 through `1 + 2 = 3`. The implication begins
checking its right side at the end of a matching left side. Our
left side is a single Boolean, so that point is the request edge.
The enclosing assertion supplies the clock.

```bash
firtool examples/circt/deadline.mlir --format=mlir --verilog --strip-debug-info
```

The emitted SystemVerilog assertion makes the window explicit:

```systemverilog
assert property (@(posedge clk) req |-> ##[1:3] ack);
```

Change just the numbers on `ltl.delay` and regenerate the assertion:

| Delay arguments | Acceptable offsets | Emitted delay |
|:--|:--|:--|
| `0, 0` | The request edge only | `##0` |
| `1, 0` | Exactly the following edge | `##1` |
| `1, 2` | One, two or three edges later | `##[1:3]` |
| `1` | Any finite offset starting at one | `##[+]` |

An omitted range does **not** mean a fixed delay. Also, emitting
the text is not proof that the circuit meets it. A downstream
checker must support the assertion syntax and evaluate it against
a design.

## Types

The dialect defines two explicit types.

| Type | Meaning |
| --- | --- |
| `!ltl.sequence` | A sequence of observations over time, similar to a regular expression over clock cycles. |
| `!ltl.property` | A verifiable temporal claim built from sequences and property operators. |

An `i1` value is also accepted where a sequence is expected: a boolean is a
sequence that holds in the current cycle. An `i1` or `!ltl.sequence` value is
also accepted where a property is expected. This makes simple boolean
assertions, sequence assertions, and full temporal properties fit into the same
verification flow.

The difference is conceptual. A sequence matches behavior. A property states
that behavior must satisfy a temporal claim.

## Operation reference

::: {.op-index dialect="ltl"}
:::

The dialect also defines a clock-edge attribute with the spelling `posedge`,
`negedge`, or `edge`.

## Sequences

Sequences are the part of the dialect that model temporal matching. A plain
boolean value is a one-cycle sequence. `ltl.delay` moves a sequence into the
future. For example, a fixed delay means the input sequence must match exactly
that many cycles later. A delay with a length gives a bounded window. A delay
without a length is unbounded but still finite, meaning the match must happen
eventually after the base delay.

`ltl.concat` combines sequences. It is important that concatenation itself does
not add an implicit clock cycle. It aligns the end of one sequence with the
start of the next. If the intended meaning is "the next sequence starts one
cycle later," that delay must be represented explicitly with `ltl.delay`.

This is one of the dialect's major design choices. SVA writes delays inside
concatenation syntax, such as `a ##1 b`. The LTL dialect separates that into
two concepts: `ltl.delay` for the cycle distance and `ltl.concat` for joining
sequences. That makes zero-length and repeated sequences easier to reason about
in IR.

`ltl.repeat` models consecutive repetition. It can represent exactly N
repetitions, a bounded N-to-M range, or an unbounded finite range. The two
non-consecutive forms, `ltl.goto_repeat` and
`ltl.non_consecutive_repeat`, model SVA-style repetitions where matches may be
separated by cycles that do not match. The go-to form requires the final counted
evaluation to match; the non-consecutive form does not.

## Properties

Properties are temporal claims. `ltl.implication` is the common bridge from a
sequence into a property: if the antecedent sequence matches, then the
consequent property is checked starting at the end point of that match. If the
antecedent does not match, the implication holds vacuously.

The dialect models the overlapping implication form directly. A non-overlapping
SVA implication can be represented by explicitly concatenating a one-cycle delay
before the consequent is checked. This keeps clock-related behavior explicit
instead of hidden inside a separate operator.

`ltl.until` is weak until. It says that the input property holds until the
condition property holds once. Because it is weak, the result can still hold if
the condition never arrives as long as the input keeps holding.

`ltl.eventually` is strong. It requires that the input property hold after a
finite number of cycles. If the input can never hold in the future, the
eventuality does not hold.

`ltl.not`, `ltl.and`, and `ltl.or` provide boolean-style composition at the
property level. `ltl.boolean_constant` gives canonicalization patterns a
property-typed constant.

### Incomplete traces and aborted checks

At the end of a finite trace, the checker may still be waiting for
a sequence to finish. `ltl.strong` requires a complete match.
`ltl.weak` permits an unfinished observation when it has not already
been contradicted. Neither can rescue a deadline that has already
expired. `ltl.accept_on` makes the property hold if its abort
condition becomes true; `sync` requests the sampled form. Treat an
abort as a design decision, not a convenient way to hide failures.

## Clocking and Sampling

Temporal operators need a notion of cycle. `ltl.clock` associates a sequence or
property expression with a clock and edge. The edge can be `posedge`,
`negedge`, or `edge`. The clock applies to the expression tree below it, except
where another nested clock overrides that context.

`ltl.clocked_atom` ties just one Boolean sample to a specified edge.
It does not establish a clock for an entire expression tree.

`ltl.clocked_delay` is more explicit. It carries the clock and edge directly on
the delay operation. This is useful when a delay needs to be tied to a specific
clock without relying on an enclosing `ltl.clock`.

`ltl.past` observes a hardware integer value a fixed number of cycles earlier
on a clock. In the `lower-ltl-to-core` conversion, this operation becomes a
sequential shift register.

`ltl.sampled` models SystemVerilog sampled-value semantics. This is useful in
concurrent assertion action contexts, where the value read in an action block
must be the same sampled value that triggered the assertion.

## Transformations

Several LTL operations have folders or canonicalizers. These are local
simplifications, not full temporal proof engines.

The declarative fold patterns include:

- merging nested `ltl.delay` operations by adding their delays and combining
  bounded lengths,
- pushing `ltl.delay` into the first element of an `ltl.concat`,
- merging nested `ltl.clocked_delay` operations when the clock and edge match,
- pushing `ltl.clocked_delay` into concatenations,
- flattening nested `ltl.concat` operations.

The operation definitions also mark folders or canonicalizers on operations
such as `ltl.delay`, `ltl.clocked_delay`, `ltl.concat`, `ltl.repeat`,
`ltl.goto_repeat`, `ltl.non_consecutive_repeat`, and
`ltl.boolean_constant`. `ltl.and`, `ltl.or`, and `ltl.intersect` have
canonicalization hooks and infer their result type from their operands: if any
operand is a property the result is a property; otherwise, if any operand is a
sequence the result is a sequence; otherwise the result is `i1`.

These transformations make the IR cleaner and remove obvious structural
redundancy. They do not replace model checking or assertion solving.

## Conversion and Emission

`lower-ltl-to-core` is intentionally partial. It can lower boolean-shaped `ltl.and`,
`ltl.or`, `ltl.not`, and `ltl.implication` to `comb` operations when doing so is
legal. For example, boolean implication becomes "not antecedent or consequent."
It lowers `ltl.past` to a `seq.shiftreg` on the given clock. It also handles a
related `verif.has_been_reset` operation. The pass type-converts
`!ltl.sequence` and `!ltl.property` to `i1` where needed for simple assertion
uses, but it does not try to compile every rich temporal property into gates.

The other major path is Verilog emission. CIRCT's ExportVerilog support knows
how to emit LTL expressions as SystemVerilog assertion syntax in appropriate
contexts. For example, `ltl.implication` can emit as an SVA implication, and
repetition operators map to SVA repetition forms. This is why LTL IR may remain
present late in the pipeline: the desired output may be an assertion, not a
hardware circuit implementing the assertion.

## What the property leaves out

If `req` is always low, the implication never sees a matching
antecedent and cannot fail. Cover a real request to check that your
environment allows one. A second subtlety remains: requests at
edges 0 and 1 can **both** be satisfied by one acknowledgement at
edge 2. That edge lies in both windows. If your protocol requires
one response per request, track outstanding transactions or IDs
in a separate model. The sequence has no queue.

Try the core conversion as a final experiment:

```bash
circt-opt examples/circt/deadline.mlir --lower-ltl-to-core
```

The delayed implication is still there in this revision. Remove
the delay operation and use `ltl.implication %req, %ack : i1, i1`.
The assertion can now test `NOT req OR ack` using a Boolean
network. That is a **different requirement**, not an optimization
of the original deadline. Do not weaken a property to make a
backend accept it. For the separate question of representing
clocked verification properties for interchange, see
[Property IR](circt-pir.md).

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LTL/LTL.td)
- [Delay ranges, termination and clocked atoms](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LTL/LTLOps.td)
- [Composing delays and matching sequences](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/LTL/canonicalization.mlir)
- [Boolean cases the core pass recognizes](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/LTLToCore/ltl-to-core.mlir)
- [A solver-backed implication check](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/circt-bmc/ltl.mlir)
