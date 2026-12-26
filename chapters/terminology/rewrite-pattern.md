# Rewrite Pattern

A compiler that encounters `arith.maxsi` has already learned that the
program wants a signed maximum. Has it learned enough to replace it?
The operation can take an `i16`, an `i32`, or even a vector of integers.
Our teaching target only has a recipe for scalar `i32`. The operation
name gets us to the right neighborhood. The pattern must still check
the particular instance.

A **rewrite pattern** packages a local decision and a change to the IR.
It gives a driver a place to start looking, a way to decline the
opportunity, and a procedure to run when the conditions hold. The same
rule can serve a compiler that expands what it can and a compiler that
rejects anything it cannot expand.

## Follow a match through the code

Start with the first function in [maximum.mlir](../../examples/maximum/maximum.mlir).

```mlir
func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}
```

This is the entire pattern from [manual-opt.cpp](../../examples/maximum/manual-opt.cpp).
The [pass chapter](pass.md) explains how to build and run it. You can
also read the code by tracing the two operands with a pencil.

```cpp
struct ExpandMax : OpRewritePattern<arith::MaxSIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MaxSIOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isSignlessInteger(32))
      return rewriter.notifyMatchFailure(op, "expected a scalar i32");

    Value x = op.getLhs(), y = op.getRhs();
    Value larger = arith::CmpIOp::create(rewriter, op.getLoc(),
                                         arith::CmpIPredicate::sgt, x, y);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, larger, x, y);
    return success();
  }
};
```

### Pick a root

The template argument `arith::MaxSIOp` identifies the **root**. It
gives the driver a useful index: when visiting `func.return` it can
skip this pattern entirely. It also gives us a typed handle with
accessors such as `getLhs()` instead of a bare operation and an integer
operand position.

A pattern can inspect more than its root. A fusion pattern might start
at the consumer, follow an operand to its defining operation, then
inspect the other users of that producer. Choosing the consumer as the
root makes it easy to ask what the consumer needs. Choosing the
producer may be more useful when *all* of its users must agree to a
change. In either direction a block argument is a possible stopping
point: it has no defining operation.

### Prove the remaining conditions

The input verifier already checked that the operands and result of
this maximum have the required matching types. That is why one test
on `op.getType()` suffices here. The test asks about the whole result
type. A `vector<4xi32>` has 32-bit elements but is not itself a
signless 32-bit integer. Replacing the check with a test on the element
type would quietly enlarge our promise to the target.

For an unsupported type, `notifyMatchFailure` returns failure and can
tell a listening driver why. This is a normal outcome, not an error
diagnostic about the input program. No operation has been inserted or
erased. Another rule can inspect exactly the same IR.

### Build and replace

For a match, `x` and `y` are the SSA values that arrived at the two
operand positions. The comparison uses `sgt` because `arith.maxsi`
interprets these bits as signed. Its one-bit result feeds the condition
of the new select. A true condition returns `x`; a false one returns
`y`. The select produces the original `i32` type, so the return
operation can consume it directly. The [transformation proof](transformation.md)
checks the equal case, negative inputs and overflow boundaries.

The order in the method is significant. Finish all checks that might
reject the match before constructing the comparison. A pattern must
return success exactly when it has changed the IR, and it must update,
replace or erase its root. Returning success on an unchanged root can
persuade a driver that it should keep trying the same operation.

## Watch a failure without breaking the pass

With an LLVM build that includes debug logging, try this command.

```bash
build/maximum/manual-opt examples/maximum/narrow.mlir \
  --pass-pipeline='builtin.module(func.func(expand-signed-max))' \
  --debug-only=greedy-rewriter
```

Look for `Match Failure : expected a scalar i32`. The output function
still computes a signed maximum on `i16` inputs. Without debug logging
you can still check the output type and operation. Now compare a
different miss, the unsigned maximum in `maximum.mlir`. That one never
reaches the type test. Its root is `arith.maxui`. When debugging a
rule that seems silent, distinguish "the driver never tried my root"
from "a guard rejected this instance."

## Decide how often to apply the rule

The pattern alone never walks the program. A driver owns visitation
and decides which alternatives get a chance.

- `walkAndApplyPatterns` makes a postorder walk through the enclosed
  IR. It is useful when a single visit is enough. It does not
  automatically revisit every new operation and places restrictions
  on which operations a pattern may erase.
- `applyPatternsGreedily` keeps a worklist. If changing one operand
  makes a user simplifiable, that user can get another turn. The
  driver also has folding and cleanup behavior. Removing the only use
  of a pure calculation may make the calculation disappear even though
  no pattern explicitly matched it.
- A [conversion driver](dialect-conversion.md) starts with a target
  condition. Its job is to find a way to legalize operations that
  cannot remain. A legal operation may need no visit from our rule.

Two applicable patterns can compete for one root. A **benefit** is a
local priority used by a cost model. For example, a target might
prefer fusing a multiply and add over expanding the multiply alone.
A higher benefit cannot make a fusion correct when the intermediate
rounding is observable. Put that restriction in the match. Keep cost
and correctness separate.

## Show why the process stops

For our rule, count scalar `i32` signed maxima. Each success removes
one and creates none. That argument stops working if a second pattern
recognizes compare-and-select as a maximum. Each individual rewrite
can be correct while their combination goes in circles.
[Canonicalization](canonicalization.md) demonstrates the reverse
direction on this very input.

A pattern designed to apply recursively, such as peeling a bounded
number of loop iterations, can declare bounded rewrite recursion with
`setHasBoundedRewriteRecursion()`. That declaration expresses a
promise. Identify the decreasing quantity first. A driver iteration
limit is useful for detecting problems, but reaching it is no proof
that the desired result was obtained.

**Try extending the example.** Suppose the target also accepts scalar
`i16` comparisons and selects. Change the guard to accept exactly the
two widths. The current negative test should now fail because it
expected a rejection. Replace it with a positive `i16` case and keep
a new rejection for `vector<4xi32>`. A change to the supported domain
deserves tests on both sides of the new boundary.

The [upstream pattern guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/PatternRewriter.md)
covers driver choices and debugging. The [next chapter](pattern-rewriter.md)
follows the use lists during replacement.
