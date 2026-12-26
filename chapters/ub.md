# `ub` Dialect

You lower a function returning two numbers and see
`llvm.mlir.poison` in the result. Has the compiler introduced a bug?
The answer depends on what happens **before anyone relies on the
value**.

Imagine constructing a pair one field at a time. Before the first
insertion neither field holds a usable value. After the first
insertion only field zero does. After the second, both fields can
be read. Requiring an actual zero in each empty field would make a
promise the computation never needed. Using a still-empty field
in a decision would be a very different matter.

The `ub` dialect makes two kinds of undefined behavior explicit.
`ub.poison` is a value that can propagate through computations.
`ub.unreachable` describes a control path on which execution itself
has no defined behavior. Confusing those cases leads to invalid
optimizations and misleading tests.

## Can a poisoned operand disappear safely?

Start with [choice.mlir](../examples/choice.mlir).

```mlir
func.func @choose_valid(%x: i32) -> i32 {
  %unused = ub.poison : i32
  %yes = arith.constant true
  %answer = arith.select %yes, %x, %unused : i32
  return %answer : i32
}
```

```bash
mlir-opt examples/choice.mlir --canonicalize
```

The simplified body just returns the argument. If we supply 27,
the answer is 27. The compiler has not made up a convenient value
for `%unused`. The contract of [`arith.select`](arith.md) says
that an unselected data operand is ignored, even when it is poison.
For a defined, true condition the only relevant data operand is
the first one.

Now change the condition to `false`. The same pass leaves a poison
constant feeding the return. There is no meaningful integer answer
to check with a runner. Inspect the data flow instead. A third
experiment replaces the condition itself with `ub.poison : i1`.
A poisoned condition on `arith.select` produces a poisoned result.
The rule about ignoring an operand applies to an unchosen **data**
input, not to the decision bit.

| Condition | True value | False value | Select result |
|---|---|---|---|
| true | 27 | poison | 27 |
| false | 27 | poison | poison |
| poison | 27 | 12 | poison |

Do not generalize this table to all operations. Each operation's
semantics determine how its operands affect its result. The
[arithmetic definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)
are a useful starting point for checking a specific rule.

## A select cannot undo an earlier failure

Replace the unused poison with an instruction that divides an
integer by zero. That produces a different program. The division
executes before the select and has immediate undefined behavior at
zero. The select cannot repair it. To allow a zero divisor as an
ordinary input, put the division in a guarded region and define a
fallback on the other path. The [side-effects example](terminology/side-effects.md)
does exactly that.

Likewise, `ub.unreachable` is not a command to terminate cleanly or a
request for a debug trap. Suppose a decoder handles messages of kinds
0 and 1. If the source contract *proves* these are the only possible
values here, a compiler may represent an impossible default branch
as unreachable. If an external caller can send 2, the decoder needs
an error path. Replacing it with unreachable would abandon the very
input handling the user expected.

## Audit the producer as well as the use

The `ub` operations are not the only way to obtain poison. On a
signed eight-bit interpretation, adding 1 to 127 violates a
no-signed-wrap promise. A plain `arith.addi` gives the low eight
bits; `arith.addi` carrying `overflow<nsw>` instead produces poison
for that input. The promise changes what the compiler is entitled
to assume.

When reviewing a lowering, mark every potentially poisoned field or
lane. Cross it off when the field is overwritten with a defined
value. At each extract, reduction or branch, check whether an
uncrossed entry could matter. This is more informative than counting
the word `poison` in a dump. A correct aggregate builder can contain
many occurrences, while one unjustified arithmetic flag can create
a bug with none printed explicitly.

## Core concepts

### Deferred Undefined Behavior

`ub.poison` creates a poison value. The operation itself does not immediately
stop execution. The undefined behavior is deferred until the poison value is
used in a way that makes the behavior observable according to the target's
semantics.

This is why `ub.poison` is a value-producing operation:

```mlir
%x = ub.poison : i32
return %x : i32
```

The IR still has a value `%x`, but the value carries poison semantics.

### Immediate Undefined Behavior

`ub.unreachable` is a terminator. If control flow reaches it, the program has
immediate undefined behavior:

```mlir
func.func @bad_path() {
  ub.unreachable
}
```

This function has no defined execution that reaches its body.
It illustrates the terminator's syntax, not an error-handling
routine to call.

### Poison Attributes

`ub.poison` carries a poison attribute. The default is `#ub.poison`, printed
implicitly:

```mlir
%a = ub.poison : i32
%b = ub.poison <#ub.poison> : i32
```

Both forms mean the same thing for the built-in poison attribute. The dialect
also defines `PoisonAttrInterface`, which allows attributes to model more
specific poison semantics, such as a future partially poisoned vector attribute.

### Constant-Like Folding

`ub.poison` is `ConstantLike` and `Pure`. Its folder returns its poison
attribute, so canonicalization can merge identical poison constants:

```mlir
%a = ub.poison : i32
%b = ub.poison : i32
```

After canonicalization, both uses can share one poison operation.

### Inlining

The dialect defines an inliner interface, and UB operations can be inlined. A
function returning `ub.poison` can be inlined into its caller without changing
the meaning of the poison value.

## Operations

::: {.op-index dialect="ub"}
:::

### `ub.poison`

`ub.poison` materializes a compile-time poisoned constant value.

Syntax:

```mlir
%0 = ub.poison : i32
%1 = ub.poison <#ub.poison> : vector<4xi64>
```

Properties:

| Property | Meaning |
| --- | --- |
| Result | Any MLIR type. Tests cover integers, complex values, vectors, and tensors. |
| Attribute | A `PoisonAttrInterface` value, defaulting to `#ub.poison`. |
| Traits | `ConstantLike`, `Pure`. |
| Folding | Folds to its poison attribute. |

Use it when the IR needs a value but the value is intentionally undefined if
observed.

### `ub.unreachable`

`ub.unreachable` is a terminator that represents immediate undefined behavior.

Syntax:

```mlir
ub.unreachable
```

Properties:

| Property | Meaning |
| --- | --- |
| Result | No results. |
| Trait | `Terminator`. |
| Control flow | Ends the current block. |

Use it for paths that cannot be legally executed.

## Attributes and Interfaces

The dialect defines one built-in attribute and one attribute interface:

| Name | Meaning |
| --- | --- |
| `PoisonAttr` / `#ub.poison` | The default poison value attribute. |
| `PoisonAttrInterface` | Interface implemented by poison attributes. |

The helper matcher `ub::m_Poison()` can match poison attributes, poison
constants, and operations that fold to poison attributes. This is useful in C++
rewrite patterns:

```c++
matchPattern(value, ub::m_Poison());
```

## Transformations

The dialect has a small amount of local behavior:

| Transformation | Effect |
| --- | --- |
| Canonicalization / folding | Identical `ub.poison` constants can be merged because the op folds to its poison attribute. |
| Inlining | UB operations are legal to inline. |
| Generic `convert-to-llvm` interface | The dialect registers conversion patterns for the generic LLVM conversion flow. |

There are no large optimization pipelines specific to `ub`. Its main role is to
be consumed by backend conversions.

## Conversions and lowering

The important lowering paths are:

| Pass | Input | Output |
| --- | --- | --- |
| `convert-ub-to-llvm` | `ub.poison`, `ub.unreachable` | `llvm.mlir.poison`, `llvm.unreachable` |
| `convert-ub-to-spirv` | `ub.poison`, `ub.unreachable` | `spirv.Undef`, `spirv.Unreachable` |
| `convert-to-llvm` with UB enabled | `ub` ops | Uses the UB dialect's LLVM conversion interface. |

`convert-ub-to-llvm` has an `index-bitwidth` option. If it is `0`, the pass
derives the index bitwidth from the data layout. Otherwise, it uses the
specified bitwidth for index type conversion.

LLVM example:

```mlir
%0 = ub.poison : index
ub.unreachable
```

can lower to:

```mlir
%0 = llvm.mlir.poison : i64
llvm.unreachable
```

SPIR-V example:

```mlir
%0 = ub.poison : vector<4xf32>
```

can lower to:

```mlir
%0 = spirv.Undef : vector<4xf32>
```

## More examples

This example uses `ub.poison` to return a value whose behavior is intentionally
undefined if observed:

```mlir
func.func @poison_value() -> i32 {
  %bad = ub.poison : i32
  return %bad : i32
}
```

The next example is valid only under a contract that requires `%cond`
to be true on every defined invocation:

```mlir
func.func @only_true(%cond: i1) {
  cf.cond_br %cond, ^ok, ^bad

^ok:
  return

^bad:
  ub.unreachable
}
```

After LLVM lowering, the second example's bad block ends in
`llvm.unreachable`.

## Inspect a real aggregate

```bash
mlir-opt examples/rotate.mlir --convert-complex-to-llvm --convert-to-llvm
```

In the [rotation example](complex.md), take the first poison
structure and follow the two `llvm.insertvalue` operations. Field
0 receives the real coordinate. The second insertion must use
**the result of the first insertion** to preserve that field. If
it started again from the original poison, field 1 would look
correct while field 0 would still be poisoned.

A useful structural test captures the result of each insertion and
checks the next one's input. Two independent checks for the text
`insertvalue` cannot detect the broken chain.

## Common mistakes

- Poison is not the same as zero, null, or a harmless placeholder.
- Follow propagation rules to the actual observer. A poison value in an
  unchosen select arm does not by itself make the program undefined.
- `ub.unreachable` is a terminator. You cannot put ordinary operations after it
  in the same block.
- `ub.poison` can have any result type, but backend conversion still has to be
  able to convert that type.
- `convert-ub-to-llvm` only converts the built-in `#ub.poison` attribute. A
  custom `PoisonAttrInterface` attribute may need custom lowering.
- `spirv.Undef` is the SPIR-V lowering for `ub.poison`; do not read that as a
  normal deterministic value.

## Source references

Use these files in the LLVM repo when you need exact behavior:

| Topic | Files |
| --- | --- |
| Dialect, ops, and attribute definitions | [`mlir/include/mlir/Dialect/UB/IR/UBOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/UB/IR/UBOps.td) |
| Poison attribute interface | [`mlir/include/mlir/Dialect/UB/IR/UBOpsInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/UB/IR/UBOpsInterfaces.td) |
| Matchers | [`mlir/include/mlir/Dialect/UB/IR/UBMatchers.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/UB/IR/UBMatchers.h) |
| Dialect implementation | [`mlir/lib/Dialect/UB/IR/UBOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/UB/IR/UBOps.cpp) |
| LLVM conversion | [`mlir/include/mlir/Conversion/UBToLLVM/UBToLLVM.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/UBToLLVM/UBToLLVM.h), [`mlir/lib/Conversion/UBToLLVM/UBToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/UBToLLVM/UBToLLVM.cpp) |
| SPIR-V conversion | [`mlir/include/mlir/Conversion/UBToSPIRV/UBToSPIRV.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/UBToSPIRV/UBToSPIRV.h), [`mlir/lib/Conversion/UBToSPIRV/UBToSPIRV.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/UBToSPIRV/UBToSPIRV.cpp) |
| Pass declarations | [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td) |
| Parser/printer tests | [`mlir/test/Dialect/UB/ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/UB/ops.mlir) |
| Canonicalization and inlining tests | [`mlir/test/Dialect/UB/canonicalize.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/UB/canonicalize.mlir), [`mlir/test/Dialect/UB/inlining.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/UB/inlining.mlir) |
| Conversion tests | [`mlir/test/Conversion/UBToLLVM/ub-to-llvm.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/UBToLLVM/ub-to-llvm.mlir), [`mlir/test/Conversion/UBToSPIRV/ub-to-spirv.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/UBToSPIRV/ub-to-spirv.mlir), [`mlir/test/Conversion/ConvertToSPIRV/ub.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ConvertToSPIRV/ub.mlir) |
