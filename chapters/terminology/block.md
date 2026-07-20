# Block

A block is an ordered list of operations with optional block arguments. Blocks
are the basic structural units inside regions.

The intuitive model is: **a block is a labeled sequence of operations, with
arguments that receive values from the surrounding structure or incoming control
flow**.

## Supporting Concepts

```text
Block
├── Arguments
├── Operations
├── Terminator
├── Predecessors
├── Successors
├── Branch Operands
├── Dominance
├── Insertion Point
├── CFG Role
└── Region Ownership
```

## Arguments

Block arguments are values defined at the beginning of a block. They are not
produced by an operation inside the block. They are supplied by the parent
operation, region entry, or incoming branches.

```mlir
^bb1(%x: i32):
  %y = arith.addi %x, %x : i32
```

`%x` is a block argument. It has a type and can be used like any other value in
the block.

## Operations

A block contains operations in order. Inside a single block, an operation can
use values defined earlier in the block. It cannot normally use values defined
later.

The order matters for side effects and dominance. Even pure operations are
still printed in an order, and transformations must preserve semantic rules
when moving them.

## Terminator

Many blocks must end with a terminator operation. A terminator explains how
control leaves the block or region.

Examples:

```mlir
func.return
cf.br ^next
scf.yield
```

Terminator rules depend on the parent operation and region. A function body
uses `func.return`. An `scf.for` body uses `scf.yield`. A CFG block may use
`cf.br`, `cf.cond_br`, or another branch-like terminator.

## Predecessors, Successors, And Branch Operands

In CFG-style regions, blocks can have predecessor and successor relationships.
A branch operation names successor blocks. Branch operands provide values for
successor block arguments.

```mlir
cf.br ^next(%v : i32)

^next(%arg: i32):
  func.return
```

The branch passes `%v`. The destination block receives it as `%arg`.

## Dominance

Dominance determines whether a value is visible at a use. If a value is defined
in a block that may not execute before another block, the compiler cannot
freely use it there.

This is why block arguments are important. They explicitly model values that
arrive through control-flow edges.

## Insertion Point

Rewriters and builders use insertion points to decide where new operations are
placed. An insertion point is often "before this operation," "after this
operation," or "at the start/end of this block."

Incorrect insertion points are a common source of invalid IR. If a new
operation is inserted after a terminator, or before values it needs are
available, verification may fail.

## CFG Role

In low-level control-flow dialects, blocks behave like basic blocks in a
control-flow graph. In structured dialects, blocks often exist inside regions
that enforce higher-level rules.

The same MLIR block data structure supports both cases.

## Region Ownership

Every block belongs to a region. Moving a block between regions changes its
surrounding semantics, visibility, and terminator requirements.

## Example

```mlir
func.func @select(%cond: i1, %a: i32, %b: i32) -> i32 {
  cf.cond_br %cond, ^then(%a : i32), ^else(%b : i32)

^then(%x: i32):
  cf.br ^done(%x : i32)

^else(%y: i32):
  cf.br ^done(%y : i32)

^done(%z: i32):
  return %z : i32
}
```

The block arguments `%x`, `%y`, and `%z` show how values flow along branches.

## Common Mistakes

Do not treat block arguments as variables assigned inside the block. They are
values supplied from outside the block. Do not ignore terminator rules. A block
that is valid in one region may be invalid in another.

## Related Concepts

Blocks connect to [Region](region.md), [Value](value.md),
[Operation](operation.md), [Verification](verification.md), and
[Pattern Rewriter](pattern-rewriter.md).
