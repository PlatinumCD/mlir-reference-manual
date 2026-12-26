# Block

A conditional branch sends control to one of two destinations. What
could it possibly achieve if both destinations were the same block?
Read the arguments on each edge.

```mlir
func.func @pick(%take: i1, %a: i32, %b: i32) -> i32 {
  cf.cond_br %take, ^join(%a : i32), ^join(%b : i32)
^join(%chosen: i32):
  return %chosen : i32
}
```

For `true, 4, 9` this returns 4. For `false, 4, 9` it returns 9.
The branch chooses which value enters `^join`. A drawing with one arrow
from the entry to the join would hide the most important detail in the
function.

## A block has an input list and an operation list

In a control-flow region a block is a stretch of operations entered at
the beginning. Its arguments become available together. Execution proceeds
in order until a terminator determines what happens next. Look again at
`@pick`. There are two blocks, even though only one has a printed label.

The **entry block** begins at the opening brace. Its three arguments are
printed with the function signature. A call to this function supplies
their values. The only operation in the block is `cf.cond_br`. That
branch consumes a condition and carries one operand on each outgoing
edge. The two edges happen to point to the same block.

The **join block** starts at `^join(%chosen: i32)`. The argument
`%chosen` is a fresh definition. A jump on the true edge binds it to
`%a`. A jump on the false edge binds it to `%b`. The return consumes it.
The name `^join` is for readers. The IR keeps a reference to the actual
destination block.

This is MLIR's usual way to express a control-dependent value. If you
know LLVM IR, you may expect a `phi` instruction. In MLIR the destination
declares the input and incoming branches supply it. That arrangement also
handles several values that change simultaneously.

## Why the edge matters more than the predecessor

Remove the arguments from only the second edge in `@pick`.

```text
cf.cond_br %take, ^join(%a : i32), ^join
```

The verifier for this example reports that successor number 1 has zero
operands but its target has one argument. It numbers the destinations
from zero, so the problem is on the false edge. The first edge is still
correct. A pass that finds the one predecessor block and repairs just
the first matching destination would leave the bug in place.

When inspecting an unfamiliar branch in C++, look at
`BranchOpInterface`. It exposes the operand mapping for a *successor
index*. In the simple `cf` cases, the forwarded operands supply the
arguments directly. Other branch-like operations can produce part of
the destination's input themselves. Account for those produced
arguments before indexing into the forwarded list. See the
[successor operand API](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/ControlFlowInterfaces.h).

## Follow a backedge through two trips

A loop is where simultaneous binding becomes especially useful.
Imagine you need to exchange two readings each time a device changes
mode. We represent the number of changes as a nonnegative `index`.

```mlir
func.func @exchange(%n: index, %a: i32, %b: i32) -> (i32, i32) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  cf.br ^test(%n, %a, %b : index, i32, i32)
^test(%left: index, %x: i32, %y: i32):
  %more = arith.cmpi ne, %left, %zero : index
  cf.cond_br %more, ^swap, ^exit
^swap:
  %next = arith.subi %left, %one : index
  cf.br ^test(%next, %y, %x : index, i32, i32)
^exit:
  return %x, %y : i32, i32
}
```

At the header `^test`, make a row in a table every time the branch
arrives. Use the values *before* the jump for every operand on that edge.

| Edge just taken | `%left` | `%x` | `%y` | Next block |
|---|---|---|---|---|
| Entry to test | 2 | 4 | 9 | `^swap` |
| First backedge | 1 | 9 | 4 | `^swap` |
| Second backedge | 0 | 4 | 9 | `^exit` |

The first backedge passes the old `%y` and the old `%x`. Two sequential
assignments `x = y` followed by `y = x` would lose the original 4.
The block argument model expresses the exchange without an artificial
temporary. A target that eventually performs sequential register moves
must still implement that exchange correctly.

Why can `^exit` use `%x` and `%y` directly? The header dominates the
exit. Every path reaching the return has entered the header, even for
zero trips. If you added a shortcut from the entry straight to the exit,
those definitions would no longer dominate the return. You could give
the exit two arguments and supply them on both incoming edges.

## Where a block ends

A **terminator** marks the last operation in a conventional control-flow
block. A branch transfers control to another block in the same region.
A return exits the function. A yield can hand a value to the containing
operation. `ub.unreachable` expresses that execution must never reach
that point. Adding an operation after a terminator produces invalid
structure, even if the added operation has no uses.

Sometimes there is no terminator in the printed text. A structured
operation may let the parser insert an implicit terminator. Other owners,
including `builtin.module`, can permit a single block without one.
`--mlir-print-op-generic` helps distinguish an elided operation from
one that genuinely does not exist. [Region](region.md) explains why
a graph block can also have different ordering rules.

## Editing the graph

Suppose a pass wants to guard the decrement in `^swap`. Splitting the
block before the decrement gives the old block a prefix and the new block
the tail, including the existing branch to `^test`. With
`rewriter.splitBlock` the pass still has to supply control flow out of
the prefix. It must decide what the failing guard means and how the new
paths supply values to any join. A split alone leaves the job incomplete.

Going the other way, a merge must replace each argument of the block
being merged with a value valid at the insertion point. Check the
predecessor and successor restrictions of
[`mergeBlocks` and `inlineBlockBefore`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/PatternMatch.h).
After changing edges, revisit any cached reachability or dominance facts.
A correct splice of operation lists can still leave an incorrect program.

For a smaller experiment, run `mlir-opt pick.mlir --canonicalize` on the
first function. In the build used here the entire decision becomes
`%v = arith.select %take, %a, %b : i32` followed by a return.
Both candidates were already available and there was no intervening work
on either edge. A branch selecting between a store and a call would
require reasoning about whether either action may execute. Compare
[`cf`](../cf.md) with [`scf`](../scf.md) for more ways to represent that
choice.
