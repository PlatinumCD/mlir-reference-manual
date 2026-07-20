# Region

A region is a nested container of blocks owned by an operation. Regions are how
MLIR represents nested structure such as function bodies, loop bodies,
conditionals, pattern bodies, graph bodies, and transform scripts.

The intuitive model is: **a region is an operation-owned subprogram**. The
owning operation decides what the region means.

## Supporting Concepts

```text
Region
├── Owning Operation
├── Blocks
├── Entry Block
├── Region Arguments
├── Single-Block Region
├── Multi-Block Region
├── Graph Region
├── SSACFG Region
├── Isolation
├── Capture Rules
├── Terminator Rules
└── Nested IR Semantics
```

## Owning Operation

Every region is owned by an operation. The operation defines the region's
semantics. A region under `func.func` is a function body. A region under
`scf.for` is a loop body. A region under `scf.if` is a branch body.

This means you cannot fully understand a region without looking at its owner.

## Blocks And Entry Block

A region contains zero or more blocks. Many regions have exactly one block.
Some control-flow regions can have multiple blocks.

The entry block is the first block. Function entry block arguments correspond
to function arguments. Loop body block arguments correspond to induction
variables and loop-carried values.

## Single-Block And Multi-Block Regions

Single-block regions are common in structured operations:

```mlir
scf.if %cond {
  func.call @then_case() : () -> ()
} else {
  func.call @else_case() : () -> ()
}
```

Each branch is a region. Many structured operations restrict regions to one
block because the operation itself controls the structure.

Multi-block regions are closer to CFGs. They allow internal branches and
multiple blocks.

## Graph And SSACFG Regions

MLIR distinguishes different region kinds. SSACFG regions behave like SSA
control-flow graphs. Graph regions are less order-dependent and are useful for
graph-like IR.

Most beginner examples use SSACFG-style regions, especially functions and
structured control flow.

## Isolation And Capture Rules

Some operations are isolated from above. That means operations nested inside
cannot directly use arbitrary values from outside the isolated operation.
Instead, values must enter through arguments, symbols, or explicit captures.

Isolation is important for parallel compilation and pass management. If an
operation is isolated, passes can reason about it without scanning the entire
surrounding IR for hidden dependencies.

## Terminator Rules

Regions often require specific terminators. An `scf.for` body yields loop
results with `scf.yield`. A function returns with `func.return`. A region with
no values may allow an implicit terminator in some cases.

Terminator rules are part of operation verification.

## Nested IR Semantics

A region is not just a list of operations. It changes the structure of the IR.
Nested regions can define scopes, symbol tables, control-flow boundaries,
transform bodies, and effect boundaries.

## Example

```mlir
%result = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
  %next = arith.addi %acc, %i : i32
  scf.yield %next : i32
}
```

The `scf.for` operation owns a region. The body region has block arguments for
the induction variable and loop-carried accumulator.

## Common Mistakes

Do not assume nested operations are free-floating. They belong to a region, and
the region belongs to an operation. Do not assume a value from outside can
always be used inside. Isolation and capture rules matter.

## Related Concepts

Regions connect to [Operation](operation.md), [Block](block.md),
[Value](value.md), [Function](function.md), [Pass](pass.md), and
[Verification](verification.md).
