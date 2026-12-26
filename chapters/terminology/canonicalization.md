# Canonicalization

The [sample transformation](transformation.md) expanded a signed maximum
into a comparison and a select. A colleague adds `canonicalize` at the
end of the pipeline. The maximum comes back. Both passes succeeded.
Which one is wrong?

The surprise comes from assigning the two passes the same goal. The
target pass wants a small set of supported instructions. The arithmetic
dialect wants a convenient way to recognize the intent of a calculation.
A single signed maximum makes that intent obvious. A compiler can
reason about a maximum during optimization and expand it later at the
point where the target requires it.

## See a pattern become visible

Consider this version, `score-max.mlir`, where an unnecessary addition
hides the connection between the comparison and the select.

```mlir
func.func @score_max(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %v = arith.addi %a, %zero : i32
  %ok = arith.cmpi sgt, %v, %b : i32
  %result = arith.select %ok, %a, %b : i32
  return %result : i32
}
```

For 9 and 4, `%v` is 9, the comparison succeeds and the select returns
9. For 4 and 9, the select returns 9 again. Before running a pass,
try matching the following rule literally.

```text
Compare X and Y using signed greater-than.
Select X when true and Y when false.
Replace the selection with the signed maximum of X and Y.
```

The comparison in the input uses `%v`. The true arm uses `%a`.
These are different SSA definitions. Their equality is an extra
fact the matcher would have to establish. Now run
`mlir-opt score-max.mlir --canonicalize`. In this revision you get
the following result, up to names.

```mlir
func.func @score_max(%a: i32, %b: i32) -> i32 {
  %result = arith.maxsi %a, %b : i32
  return %result : i32
}
```

We can explain it in three local steps. First an [identity fold](folding.md)
replaces `%v` by `%a`. The compare and select now agree on both input
values. The [signed maximum pattern](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.td#L378)
recognizes the selection and creates `arith.maxsi`. Finally, the compare
and the zero constant have lost their last uses and can be removed.
This is a dependency argument. The worklist need not visit the IR in
precisely this narrative order.

### A near miss that must remain different

Change the calculation of `%v` to subtract one from `%a` and change the
constant accordingly. Leave the select using `%a`. For `a = 5, b = 4`,
the comparison now tests `4 > 4`. It is false, so the result is 4.
The signed maximum of 5 and 4 would be 5. A rule that ignored the
difference between the compared value and the selected value would
miscompile this input. A failed match can be the most important part of
a regression test.

## Who chooses the preferred form?

The canonicalizer collects patterns supplied by loaded dialects and
operations. The greedy driver can also invoke fold hooks, eliminate
dead work and simplify regions. The name *canonicalization* describes
the effort to converge on useful forms. There is no single global
smallest spelling guaranteed for every program.

A good local rule removes an operation, reduces needless uses or makes a
relationship easier for later patterns to see. Consider a second consumer
of `%ok` in the original example. Replacing the select can still be a
good simplification, but the comparison must survive for that consumer.
Counting instructions alone would miss the benefit of making a maximum
explicit. Conversely, a rule that only helps after extensive alias
analysis probably belongs in a dedicated pass.

In ODS, `hasCanonicalizer` lets an operation contribute a set of patterns.
`hasCanonicalizeMethod` supports a single method. A `fold` hook is useful
when the root can be updated in place or replaced with existing values
or constant attributes. A rewrite that must create a new maximum needs
the richer pattern mechanism.

## Simplify a chain without changing its other user

Define `clip(x, n)` to be the [picture operation](dialect.md#build-the-picture-dialect)
with upper limit `n`. Clipping a value to 40 and then to 200
cannot recover anything above 40. Clipping to 200 and then to 40
also yields a maximum of 40. In both cases negative inputs become
zero. For nonnegative limits the whole chain satisfies

```text
clip(clip(x, a), b) = clip(x, min(a, b))
```

The [method](../../examples/picture/picture-opt.cpp) follows
the outer operand back to its defining operation. If that is a
clip, both limits are available even when `x` is unknown.
It replaces the **outer** clip with a new one using the original
input and the smaller limit.

```bash
build/picture/picture-opt examples/picture/clip.mlir --canonicalize
```

Compare the two functions with nonconstant inputs:

- In `@widen` the only use of the clip to 40 was the clip to
  200. After replacement just one clip to 40 is needed. The
  old inner operation has no remaining user and is pure.
- In `@two_outputs` the full display value also goes directly
  to the return. Two clips remain, now side by side. Both read
  `%x`. For `%x = 200` the function still returns 200 and 100.

A tempting shortcut is to change the first clip's limit in
place. That would silently dim the full display too. The
[test](../../examples/picture/test.sh) looks for the two
independent edges *and* runs the function. The number of clips
alone would not establish that the change was correct.

Why does this rule terminate on a chain? Count clip-to-clip edges
along each result's dependency path back to the original input.
Replacing an outer clip skips one such edge. It creates no new
dependence on a deeper clip. That is a more useful measure than
the total operation count, which need not decrease at every step.

## Reproduce the reversal

Use the small driver from [Pass](pass.md). Run both commands on the
same input.

```bash
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --pass-pipeline='builtin.module(require-no-signed-max,canonicalize)'
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --pass-pipeline='builtin.module(canonicalize,require-no-signed-max)'
```

The first output contains `arith.maxsi` in `@larger`. The conversion's
promise held at its own exit. The next pass was free to construct valid
arithmetic operations again. The second output contains `arith.cmpi sgt`
and `arith.select`. If the target consumes this form, check the
restriction after the final pass that can change those operations.

What if both directions ran in a single greedy set? One pattern
decreases the count of maximum operations. The inverse increases it.
Every replacement can expose another match. A larger pattern benefit
can influence which match runs first, but cannot establish convergence
when each form triggers its inverse.

## Debug a canonicalization that will not settle

In the LLVM build used here, the following command checks convergence
under explicit limits.

```bash
mlir-opt score-max.mlir \
  --canonicalize='test-convergence max-iterations=10 max-num-rewrites=100'
```

An iteration can perform many rewrites, so a rewrite limit and an
iteration limit guard different parts of the process. To investigate
a failure, reduce the input, look at the repeating shapes, and identify
a quantity that each proposed rule should decrease. If both directions
are useful at different times, place them in different passes.

A well-designed pipeline can still produce correct output if optional
cleanup misses an opportunity. When a downstream stage absolutely
requires an operation to disappear, express that demand through
[legality](legality.md) and verify it at the handoff. The
[canonicalization guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Canonicalization.md)
describes the shared rules a dialect author can rely on.
