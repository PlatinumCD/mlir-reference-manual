# Value

A value is an SSA edge in MLIR. It is the thing produced by one operation or
block argument and consumed by other operations.

The intuitive model is: **a value is a named wire in the compiler's dataflow
graph**. It carries a type, has users, and obeys visibility rules.

## Supporting Concepts

```text
Value
├── Type
├── Defining Operation
├── Block Argument
├── Uses
├── Users
├── Replacement
├── Dominance
├── Ownership
├── Lifetime
├── Location Through Defining Op Or Block
└── Role In Rewrites And Analyses
```

## Operation Results And Block Arguments

There are two main kinds of values. An operation result is produced by an
operation:

```mlir
%sum = arith.addi %lhs, %rhs : i32
```

Here `%sum` is a value produced by `arith.addi`.

A block argument is a value introduced at the beginning of a block:

```mlir
^bb1(%x: i32):
  %y = arith.addi %x, %x : i32
```

Here `%x` is a block argument. It behaves like a value, but its producer is the
control-flow edge that entered the block.

## Type

Every value has a type. The type tells operations what kind of data the value
represents.

```mlir
%0 = arith.constant 0 : index
%1 = arith.constant 42 : i32
```

Both `%0` and `%1` are values, but they have different types. A pass cannot
blindly replace one with the other unless the type rules allow it.

## Uses And Users

A use is one operand slot that refers to a value. A user is an operation that
contains at least one use of the value.

This matters for rewrites. If a pass replaces `%old` with `%new`, it updates
the uses of `%old`. If no uses remain and the defining operation has no side
effects, dead code elimination may remove it.

## Replacement

Value replacement is one of the most common rewrite actions. A pattern might
replace an operation's result with an existing operand:

```text
x + 0 -> x
```

The operation disappears, and all uses of its result point to `%x` instead.

## Dominance And Visibility

SSA values are not globally visible. A value can only be used where it is in
scope and dominates the use. In structured IR, region nesting affects that
scope. In CFG-style IR, control-flow dominance matters.

Beginners often read MLIR top-to-bottom and assume a later operation can always
use an earlier value. That is usually true inside a single block, but regions
and control-flow edges add important restrictions.

## Lifetime

An SSA value's lifetime is a compiler concept, not necessarily a runtime memory
lifetime. A tensor value might later bufferize to memory. A memref value might
refer to allocated storage. But the MLIR value itself is just the IR handle.

## Example

```mlir
func.func @twice(%arg0: i32) -> i32 {
  %sum = arith.addi %arg0, %arg0 : i32
  return %sum : i32
}
```

`%arg0` is a block argument of the function entry block. `%sum` is an operation
result. `func.return` uses `%sum`.

## Common Mistakes

Do not confuse the printed name with identity. `%0` is just a printed name.
The in-memory value identity is not the string. Do not confuse an SSA value
with a mutable variable. Most MLIR values are defined once; mutation is modeled
through memory operations, loop-carried values, or explicit state dialects.

## Related Concepts

Values connect to [Operation](operation.md), [Type](type.md),
[Block](block.md), [Region](region.md), [Dominance in Verification](verification.md),
[Rewrite Pattern](rewrite-pattern.md), and [Bufferization](bufferization.md).
