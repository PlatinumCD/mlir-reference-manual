# Region

An engineer wants to move a loop body into a helper function. The loop
header lists a lower bound, an upper bound, a step and a starting value.
Would those four parameters be enough to call the helper? Read the
addition in this loop before you decide.

```mlir
func.func @repeat(%n: index, %step: i32) -> i32 {
  %lo = arith.constant 0 : index
  %one = arith.constant 1 : index
  %start = arith.constant 10 : i32
  %end = scf.for %i = %lo to %n step %one
      iter_args(%total = %start) -> (i32) {
    %v = arith.addi %total, %step : i32
    scf.yield %v : i32
  }
  return %end : i32
}
```

The body uses `%total` and `%step`. In this deliberately revealing
example, `%step` is the amount added to the score. The loop itself
advances by `%one`. The value named `%step` never appears in the
header. It enters the computation through a **capture** from the
enclosing function. Missing a capture is an easy way to break a pass
that extracts nested code.

## What lives inside a region?

A region is an ordered list of [blocks](block.md) owned by an operation.
Its owner decides how to enter the region, what the entry arguments
mean and how control or data leaves it. A region can be empty if its
owner permits that. A function declaration has a body region with zero
blocks. A defined function can have several blocks. A well-formed
`scf.for` body has one.

The distinction between an empty region and a region containing a
single empty block matters. Only the latter has an entry block where
you might insert code. If you call `region.front()` unconditionally on
a declaration, you are asking for a block that does not exist.

Use `mlir-opt repeat.mlir --mlir-print-op-generic`. The loop appears as
an operation with four ordinary operands and a nested block. In this
excerpt, the original names stand in for printer-generated numbers.

```mlir
%end = "scf.for"(%lo, %n, %one, %start) ({
^bb0(%i: index, %total: i32):
  %v = "arith.addi"(%total, %step) : (i32, i32) -> i32
  "scf.yield"(%v) : (i32) -> ()
}) : (index, index, index, i32) -> i32
```

Observe the mismatch in counts. Four values enter the loop operation,
two arguments begin its body, one additional value is captured, one
value is yielded and one result comes out. A region has no universal
rule pairing each parent operand with a body argument. Only the loop's
definition explains that mapping.

## Trace the boundary in both directions

For `n = 2` and a score increment of 3 the first trip binds `%i` to 0
and `%total` to 10. The addition reads the captured 3 and yields 13.
On the next trip `%i` is 1 and `%total` is 13. The body yields 16 and
the loop produces `%end = 16`. With `n = 0` the first trip never happens
and the result is 10.

This gives a reason for each part of the loop's interface.

| Part | Role in this calculation |
|---|---|
| Initial operand `%start` | Supplies the first total and the zero-trip answer. |
| Block argument `%total` | Names the current total within one execution of the body. |
| Yield operand `%v` | Supplies the next total or final answer. |
| Result `%end` | Makes the answer available to code after the loop. |

Try returning `%v` directly after the loop. The parser reports an
undeclared SSA name. The inner value is scoped to the body. Even a
hypothetical rule permitting it to escape would have to explain which
iteration supplied it and what to do when there are no iterations.
The loop result already answers both questions.

Adding a second running value, say a count of positive scores, affects
all four positions. Forgetting one produces an arity or type mismatch.
Reordering two `i32` fields inconsistently can be worse. The IR still
verifies and the caller receives the count where it expected a score.
Test a case in which the two results differ.

## Outlining the calculation

Suppose the goal is to extract the work done **once per iteration**.
The helper needs only the current total and the captured increment.
The parent keeps control of iteration. This version spells out the
call boundary.

```mlir
module {
  func.func private @update(%old: i32, %increment: i32) -> i32 {
    %new = arith.addi %old, %increment : i32
    return %new : i32
  }

  func.func @repeat(%n: index, %step: i32) -> i32 {
    %lo = arith.constant 0 : index
    %one = arith.constant 1 : index
    %start = arith.constant 10 : i32
    %end = scf.for %i = %lo to %n step %one
        iter_args(%total = %start) -> (i32) {
      %v = func.call @update(%total, %step) : (i32, i32) -> i32
      scf.yield %v : i32
    }
    return %end : i32
  }
}
```

The function `@update` is `IsolatedFromAbove`. Its body cannot silently
reuse `%step` from the caller. The call passes it as an operand and the
helper receives it as an argument. The induction variable is unused by
the calculation, so the helper needs no position parameter. The
`func.return` belongs to the helper. The `scf.yield` still belongs to the
loop. Neither can replace the other.

In a real transformation,
[`getUsedValuesDefinedAbove`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Transforms/RegionUtils.h)
helps find captures. The pass must also consider which original block
arguments are used. When cloning, an `IRMapping` can map those values
and the captures to the new parameters. Allocate a unique helper name
through a [symbol table](symbol-table.md) and preserve the source
location of the work that moved.

## Control-flow regions and graph regions

Single-block and multi-block describe the *shape* of a region. MLIR
also distinguishes region *kinds*. These are independent questions.

In an **SSACFG region**, control enters the entry block and follows
terminators. A value must be available at its uses under SSA dominance.
The single-block loop body above and a function containing a whole graph
of branches both use these control-flow rules.

In a **graph region**, the owning operation gives meaning to the graph
of dependencies. The current model restricts such regions to at most
one block and permits uses that precede definitions in textual order.
Dialect rules determine which cycles or connections are meaningful.
A module's graph region groups definitions. Encountering a function
definition first in its text does not mean that function executes
first. Hardware dialects provide other examples where textual order
alone cannot schedule computation.

Use the owner's `RegionKindInterface` and documented invariants when
writing a general analysis. A simple walk over nested operations visits
both arms of an `scf.if` even though one execution takes only one arm.
It visits a loop body once even when a program executes it thousands of
times. An analysis of dynamic behavior needs control-flow semantics,
often available through `RegionBranchOpInterface`, in addition to
containment.

The [language reference on regions](https://mlir.llvm.org/docs/LangRef/#regions)
sets out the scope rules. Compare the
[`scf.for` definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L158)
with the [module definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/BuiltinOps.td#L33)
to see how two owners make different uses of the same container.
