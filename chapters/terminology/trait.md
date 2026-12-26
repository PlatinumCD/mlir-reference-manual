# Trait

Consider an ordinary integer addition and an addition that also returns
a carry. Both accept two bytes. Both compute the same low byte. Both
let you exchange the two inputs. Only the first can promise that **every**
operand and result has the same type.

That last sentence is the kind of promise MLIR captures in a **trait**.
A dialect author can attach a common structural rule, behavior or
semantic property to a whole operation class. Framework code can use
that promise wherever the operation occurs.

## Compare two additions

```mlir
func.func @two_adds(%x: i8, %y: i8) -> (i8, i8, i1) {
  %plain = arith.addi %x, %y : i8
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  return %plain, %low, %carry : i8, i8, i1
}
```

For 250 and 10 the results are 4, 4 and true. For 3 and 2 they are
5, 5 and false. The values change. The relationship between their
types stays fixed in every instance.

`arith.addi` inherits `SameOperandsAndResultType` through its arithmetic
base class. This explains why the compact syntax can give a single type
for both inputs and the result. The extended operation instead uses
`AllTypesMatch` for the named fields `lhs`, `rhs` and `sum`, leaving
room for a boolean-like carry. If you applied the stronger trait to
the second operation, even the perfectly valid byte example would fail.

Read [the Arith operation definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)
from the concrete `def` up through its base classes. Some traits come
from the base, others appear in the list on the operation, and others
follow from structural declarations such as a fixed number of results.
A search limited to the line that declares `AddIOp` will miss part of
the contract.

Try this as a source search. Open the [arithmetic lookup](../arith.md#operation-index)
and filter for `addi SameOperandsAndResultType`. Change the query
to `addui AllTypesMatch` and look at the three fields in angle
brackets: `lhs, rhs, sum`. Which result is missing? `overflow`
is deliberately outside the equality. This is why a pass changing
the byte width has to update the sum but should keep the scalar
carry at one bit. The record lists selected declarations, so
follow its source link for the full set of constraints.

## Watch a trait reject an operation

Use generic assembly to make the result type independent of the operand
types in the text. The following function is intentionally invalid.

```text
func.func @wrong(%x: i32, %y: i32) -> i64 {
  %sum = "arith.addi"(%x, %y) : (i32, i32) -> i64
  return %sum : i64
}
```

`mlir-opt` reports that the operation requires the same type for all
operands and results. The parser could resolve both arguments and
construct the requested result. The shared
[trait verifier](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/OpDefinition.h#L1114)
enforces the additional relationship.

How should we repair it? That depends on the source language. Suppose
the inputs are unsigned and the intended result preserves the full
sum. Widen both inputs *before* adding.

```mlir
func.func @wide_sum(%x: i32, %y: i32) -> i64 {
  %a = arith.extui %x : i32 to i64
  %b = arith.extui %y : i32 to i64
  %sum = arith.addi %a, %b : i64
  return %sum : i64
}
```

For `0xffffffff` plus one, this produces 4,294,967,296. Adding at
32 bits and extending afterwards would yield zero. Both repaired
forms can satisfy the trait. The source program decides which result
is correct. That is the boundary between checking structure and
choosing semantics.

## Structural rules compose

A terminator offers another example. `cf.br` and `func.return` both
carry the terminator trait. In C++ the common query looks like this.

```cpp
bool endsBlock = op->hasTrait<mlir::OpTrait::IsTerminator>();
```

The answer tells a pass to respect the last position in the block.
It leaves open whether execution jumps to a successor, exits a function
or yields to an enclosing loop. Ask a branch interface for destinations.
Check the parent's rules for the permitted return values.

The [builtin module](module.md) combines a single-block graph region,
absence of region arguments, permission to omit a terminator, isolation
and a symbol table. Each fact contributes a separate constraint. A
function also has an isolation boundary but may contain many blocks.
Assuming that every isolated operation is a single-block container
would make an otherwise generic traversal miss reachable code.

## A semantic promise can enable a rewrite

`Commutative` lets a generic utility exchange the operands of a binary
operation. For integer addition, the low bits of 7 plus 3 equal those of
3 plus 7. For subtraction, exchanging them changes 4 into -4. A test
that checks only whether both operations parse cannot catch a falsely
declared commutativity trait. The optimization trusts the declaration.

Commutativity also gives no permission to regroup three terms. That
requires associativity under the exact operation semantics. An arithmetic
operation can be commutative while rounding makes a change of grouping
observable. Keep those two properties separate when reviewing a pattern.

Some names in ODS expand into several traits. The
[definition of `Pure`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/SideEffectInterfaces.td#L155)
combines `AlwaysSpeculatable` and `NoMemoryEffect`. A division that
performs no memory access can still be unsafe on a path where the divisor
is zero. Declaring that operation unconditionally pure would give code
motion a promise it cannot keep.

## Choosing a trait when defining an operation

Start with the strongest claim that is true for **every** instance.
A reusable type relationship can generate verification and help infer
types in assembly. A structural rule can tell a generic builder how many
regions to create. For a fact that depends on the actual operand, such
as whether *this* divisor is known nonzero, expose an [interface](interface.md)
that can examine the instance. Traits can supply shared implementations
of interface methods, so both mechanisms often appear together.

For a new trait, write one invalid structural example if the property
is checkable and one behavioral example where an optimization depends
on the property. In the byte example, the mismatched result exercises
verification. Exchanging unequal operands exercises the promised
semantics. The [verification chapter](verification.md) follows the order
in which these checks run.
