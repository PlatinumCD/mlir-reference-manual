# Analysis

Two instructions both compute `x + y`. Reusing the first answer looks
obvious. Now move them into opposite arms of a branch. They still
compute the same number, but on any one execution the first answer
may never exist. What evidence would a compiler need before replacing
the second calculation?

An **analysis** answers a question about the current IR. For a
transformation it often supplies the missing premise in an argument
about correctness. This chapter follows two such questions. Is a
value available here? Which numbers can a value have?

## Experiment 1. Can I reuse that sum?

Put this function in `reuse.mlir` and run `mlir-opt reuse.mlir --cse`.
CSE is common subexpression elimination.

```mlir
func.func @reuse(%x: i32, %y: i32) -> i32 {
  %sum = arith.addi %x, %y : i32
  %again = arith.addi %x, %y : i32
  %product = arith.muli %sum, %again : i32
  return %product : i32
}
```

Both sums have the same operation, inputs, types and arithmetic
semantics. The first sum is available at the multiplication. Evaluating
the second add has no additional observable effect. In this build the
output contains one add followed by `arith.muli %sum, %sum : i32`,
with printer-generated names.

Now use the same command on this version.

```mlir
func.func @separate(%x: i32, %y: i32, %take: i1) -> i32 {
  cf.cond_br %take, ^left, ^right
^left:
  %a = arith.addi %x, %y : i32
  cf.br ^join(%a : i32)
^right:
  %b = arith.addi %x, %y : i32
  cf.br ^join(%b : i32)
^join(%v: i32):
  return %v : i32
}
```

Both additions remain. Trace the false path. It reaches `%b` without
ever visiting `%a`. Replacing `%b` with `%a` would create a use without
a dominating definition. Reversing the replacement fails on the true
path.

A different transformation could place one addition in the entry
block, where it would dominate both branches. This requires deciding
whether the operands are available there, whether executing the addition
there is safe, and whether moving it is worthwhile. An analysis can
tell you where two paths meet or where a value is available. It need
not implement code motion to answer those questions.

### Work the dominance answer out by hand

For a reachable block, start with the blocks on each path from the
entry to it. A block present on every such path dominates the destination.
In the example the entry dominates both arms. At `^join` the blocks
common to the two paths are the entry and the join itself. That set
excludes the left arm and the right arm. Within an ordinary block,
check instruction order as well.

In a pass, you can ask the cached dominance analysis about a candidate
value and a proposed use. This fragment assumes the existing definition
and the user are in the analysis scope.

```cpp
auto &dom = getAnalysis<mlir::DominanceInfo>();
if (!dom.properlyDominates(candidate, user))
  return;
```

A positive answer says the candidate is available for this use. It
cannot prove the candidate computes the desired quantity. For loads,
you also need to reason about writes between definitions, possibly through
aliases. See [Memory Effects](memory-effects.md).

## Experiment 2. Can the check ever fail?

A printer driver widens each byte and tests it against a limit.

```mlir
func.func @byte_ok(%p: i8) -> i1 {
  %wide = arith.extui %p : i8 to i32
  %bound = arith.constant 256 : i32
  %ok = arith.cmpi ult, %wide, %bound : i32
  return %ok : i1
}
```

The input is unknown at compile time. The high 24 bits of `%wide`
are nevertheless known to be zero because of zero extension. The
smallest possible value is 0 and the largest is 255. Every value in
that interval satisfies the comparison. Run
`mlir-opt byte.mlir --int-range-optimizations`. In this build the
function returns a constant true.

Change the limit to 255 and run again. The comparison remains.
An input of 254 passes and an input of 255 fails. The pass can prove
a range without knowing a single exact input. A one-unit difference
in the upper bound changes whether the proof is strong enough.

### How facts propagate

Imagine the byte comes from a branch. One predecessor supplies a
constant 4 and another supplies a constant 9. A range analysis can
combine those facts at the join into the interval [4, 9]. This
interval also includes 5, 6, 7 and 8. It is still enough to prove
the value is less than 10. It cannot prove the value is never 7.
That loss of precision is the cost of summarizing a set by a single
interval.

Loops introduce a second complication. A value produced by the body
can flow back into the same block argument. A data-flow solver revisits
affected facts until they stabilize under its analysis rules. Arithmetic
width and wraparound matter. If an eight-bit counter can move from 255
to zero, reasoning with unbounded positive integers can exclude a real
execution. The [integer range analysis](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Analysis/DataFlow/IntegerRangeAnalysis.cpp)
and [Arith tests](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Arith/int-range-opts.mlir)
show what the implementation can establish.

## How long does an answer stay true?

The pass manager computes a requested analysis on demand and can
cache it for the operation. `getAnalysis<T>()` requests a result,
constructing it if needed. `getCachedAnalysis<T>()` asks whether it is
already there. An empty cache tells you nothing about the property
being analyzed.

Suppose a pass adds an edge from the entry directly to the old join.
Some blocks that used to dominate the join might now be avoidable.
Existing dominance information may also hold pointers to blocks that
have since been erased. A second query inside the same pass can still
find stale information. Plan to finish the analysis-dependent decisions
before editing, update the analysis explicitly, or reconstruct it for
the new graph.

After a pass, the manager normally invalidates analyses unless they
are preserved according to the framework's rules. A read-only reporting
pass can call `markAllAnalysesPreserved()`. A rewriting pass should
preserve a particular analysis only when its result and dependencies
remain valid. Preserving a stale result can produce a failure only when
another pass happens to have populated the cache first.

To debug a suspicious optimization, write down the exact fact the pass
needed and a small input where that fact could be false. For the first
experiment, the false path bypasses the proposed definition. For the
second, 255 distinguishes the two limits. Both are useful
[transformation](transformation.md) tests. See the
[dominance API](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/Dominance.h) and
[analysis management guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/PassManagement.md)
for the corresponding C++ contracts.
