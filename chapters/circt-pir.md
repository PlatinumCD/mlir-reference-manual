# CIRCT `pir` Dialect

You receive a signal named `ok` and the instruction “check that this
is true.” There is still a lot missing. Is `ok` checked continuously
or only during an active transaction? Which clock supplies the
samples? Should a false value during reset fail the test? And is
this a requirement on the circuit or a promise made by its caller?

Property IR (`pir`) keeps these decisions in a separate, typed
description of the check. Its design goal is to let a frontend
communicate verification intent to a checker without requiring both
sides to share a source-language parser. In CIRCT that includes
planned interchange with Yosys. Treat that goal separately from the
**13 registered operations** in this revision.

## One cell, one question

Imagine a receiver that reports whether the current transaction's
format is legal. We want to check that flag when the receiver is
active, except during reset. [legal.mlir](../examples/circt/legal.mlir)
contains the property, not the receiver that implements it.

```mlir
pir.cell @Legal {} {
  %clk, %ok, %reset, %active = pir.input : !seq.clock, i1, i1, i1
  %test = pir.bool_to_clocked_prop %ok
  %sample = pir.clocked %clk, %test : !seq.clock, !pir.clocked_property
  pir.assert_property %sample always disable iff %reset on %active
      : !pir.clocked_property
}
```

`pir.cell` groups the property graph under a symbol. The empty
dictionary after `@Legal` means we have not supplied configuration
parameters. The graph is isolated from its surroundings.
`pir.input` names symbolic inputs **inside** the cell. It neither
instantiates hardware nor connects a wire from a different module
just because the two names happen to match.

The next two operations look redundant. They answer different
questions:

1. `pir.bool_to_clocked_prop` says to interpret the one-bit
   expression as a property of length one. Its result can be
   consumed by a property operation. By default its time base is
   the global step of the checker.
2. `pir.clocked` binds that clocked property to the supplied clock.
   The result is still a clocked property. What changed is the
   sampling context, not the Boolean expression.

The final operation gives the expression a purpose. The `always`
scope is for repeated checks, as opposed to `initial`. The `on`
operand is an enable and `disable iff` supplies the abort
condition. For this one-sample example, imagine the following
observations at the chosen sampling events:

| Reset | Active | OK | How to interpret this sample |
|--:|--:|--:|:--|
| 1 | 1 | 0 | Disabled during reset. |
| 0 | 0 | 0 | No active request for a check. |
| 0 | 1 | 1 | Active, and the flag holds. |
| 0 | 1 | 0 | An active transaction violates the rule. |

A disabled check and a passing active check are not interchangeable
evidence. If your integration leaves `active` permanently low, this
assertion will tell you very little. A companion coverage goal should
ask whether active transactions occur at all.

## Inspect what a consumer receives

```bash
circt-opt examples/circt/legal.mlir --verify-roundtrip
circt-opt examples/circt/legal.mlir --mlir-print-op-generic
```

The first command tests whether printing and reading the cell
preserves its structure. The second removes the custom notation.
Look for the four results of `"pir.input"`, the conversion from
`i1` to `!pir.clocked_property` and the three operands of
`"pir.assert_property"`. The clock has already been attached by
`pir.clocked`. The final operands are the property, reset and enable,
in that order.

In a scratch copy, replace the final assertion with
`pir.assert_property %ok : i1`. The parser expects a clocked
property and rejects the Boolean. A waveform bit, a sequence of
samples and a claim about that sequence are distinct types. This
makes it difficult for an importer to omit the interpretation
silently.

## Matching, checking and limiting the search

Use `pir.bool_to_clocked_seq` to turn a Boolean into a one-sample
match, or `pir.seq_to_clocked_seq` to place an existing unclocked
sequence on the global clock. `pir.clocked_seq_to_clocked_prop`
turns a clocked match into a property while retaining the clock.
This is the distinction between describing a pattern and asking
whether it holds.

Choose the consumer according to the evidence you need:

| Consumer | Question |
|:--|:--|
| `pir.assert_property` | Can the design violate the rule? |
| `pir.assume_property` | What may the checker assume about the environment? |
| `pir.restrict` | Which behaviors should be in scope? It constrains formal analysis like an assumption but is not itself checked in simulation. |
| `pir.cover_property` | Does an execution exercise the property? |

`pir.gclk_sample` describes edge sampling relative to the global
step. An optional definedness bit distinguishes known clock values
from unknown or high-impedance ones. `pir.gclk_future` looks at the
next **global** step. That need not be the next rising edge of a
particular hardware clock.

## Limits of the current implementation

The round trip does not evaluate the four sample rows. This build
has no dedicated `pir` checking or lowering pass registered in
`circt-opt`. Some examples in the design discussion describe a
larger vocabulary. In particular, `always` here is an assertion
scope, not a standalone `pir.always` operation. Check the operation
definitions before treating design sketches as executable IR.

For a runnable solver example use [Verif](circt-verif.md). For a
response window that can be exported as SystemVerilog, follow
[LTL](circt-ltl.md). Neither example depends on an automatic
conversion from a PIR cell.

## Operation reference

::: {.op-index dialect="pir"}
:::

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/PIR/PIR.td)
- [Cell isolation, conversion types and checker operations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/PIR/PIROps.td)
- [Scope and edge spellings](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/PIR/PIREnums.td)
- [Round-trip examples for this implementation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/PIR/basic.mlir)
- [Design intent and planned interoperability](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/docs/Dialects/PIR.md)
