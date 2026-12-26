# Folding

If we know both inputs to an eight-bit addition, we can calculate
the sum in the compiler. What if we know only that the **second** input
is zero? And what if the operation returns a carry as well as a sum?

These questions expose the three pieces of a fold. The operation
examines the information available at its operands, determines what
can replace each result and reports those answers to the caller. The
caller decides how to materialize constants and update the IR.

## A fold with one unknown operand

Run `mlir-opt carry.mlir --canonicalize` on the following function.

```mlir
func.func @carry_zero(%p: i8) -> (i8, i1) {
  %zero = arith.constant 0 : i8
  %low, %carry = arith.addui_extended %p, %zero : i8, i1
  return %low, %carry : i8, i1
}
```

For every defined unsigned byte, adding zero leaves the byte alone
and produces no carry. The compiler can keep the incoming value and
provide a constant for the second result. In this revision the output
is equivalent to the following.

```mlir
func.func @carry_zero(%p: i8) -> (i8, i1) {
  %flag = arith.constant false
  return %p, %flag : i8, i1
}
```

The original constant was an eight-bit zero. The new constant is a
one-bit false. Although both represent zero, the existing eight-bit
value would have the wrong type for the carry. The first result is
an SSA value already in scope, while the second can be described by
an attribute. Both are valid kinds of `OpFoldResult`.

## A fold that needs exact bit widths

Now supply two constants.

```mlir
func.func @carry_known() -> (i8, i1) {
  %a = arith.constant 250 : i8
  %b = arith.constant 10 : i8
  %low, %carry = arith.addui_extended %a, %b : i8, i1
  return %low, %carry : i8, i1
}
```

The mathematical sum is 260. The low byte is 4 and the carry is
true. You can compute the carry without a wider machine instruction.
For unsigned addition at a fixed width, a wrapped result is smaller
than the first addend. In this example `4 < 250`. With 5 plus 10 the
low byte is 15, which is at least 5, so no carry occurred.

Read [the operation's fold implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L576).
It works with fixed-width `APInt` values and an unsigned comparison.
Using an ordinary signed host integer would make the compiler's own
width and signedness part of the answer. The implementation also has
to deal with poison and shaped inputs. For a vector the carry has
one bit *per lane*. One flag for the entire vector could not express
that the first addition overflowed and the others did not.

## What the hook may return

The generated signature depends on result count. A single-result
operation commonly has `OpFoldResult fold(FoldAdaptor adaptor)`.
A multi-result operation can return `LogicalResult` and fill a
`SmallVectorImpl<OpFoldResult>` supplied by the caller. The adaptor
provides attributes for operands the caller knows are constant.
An unknown entry means that no constant is available through that
path. It does not prove the value varies on every execution.

There are three main outcomes.

* **No change.** Report failure or an empty fold result according to
  the signature. For two unknown addends the operation usually lacks
  enough evidence for a replacement.
* **Update the root in place.** The hook may simplify its own fields
  under the documented in-place convention. For the single-result form,
  returning its own result indicates an actual in-place change. Claiming
  progress without changing anything can make a greedy driver loop.
* **Supply replacements.** Give the caller existing values or attributes
  for every result in order. In `@carry_zero` these are the original
  input and a false attribute. Replacing only the first of the two
  results is insufficient.

The hook cannot create an arbitrary sequence of new operations, delete
other operations, or erase its own root. It can inspect a defining
operation for a simple relationship. When the solution needs to build
a compare and a select, use a [rewrite pattern](rewrite-pattern.md).

## Who creates the constant?

The fold result can describe a number without choosing where to put
a constant operation. A folder can ask the appropriate dialect to
`materializeConstant` for an attribute, type and location, or it can
reuse a suitable existing constant. That decision must respect scope.
A constant defined inside one arm of a conditional cannot supply an
unrelated use outside that arm.

This explains a debugging puzzle. Two identical folds can produce
one shared constant, or separate constants on opposite sides of
an isolation boundary. Counting new operations is a weak test of
whether folding happened. Follow the operands of the return and check
their types and values. The [folder API](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Transforms/FoldUtils.h)
manages reuse and insertion.

The same hook can participate in a builder's `createOrFold` call,
canonicalization, or another framework that requests folding. Simply
parsing a file does not promise to run these simplifications. Compare
the baseline `mlir-opt carry.mlir` with the canonicalized output.

## Follow a pixel from input to attribute

Run the [picture driver](dialect.md#build-the-picture-dialect)
on the function `@swatches` in [clip.mlir](../../examples/picture/clip.mlir):

```bash
build/picture/picture-opt examples/picture/clip.mlir --canonicalize
```

The inputs are -3, 80 and 270. After the pass the return uses
constants 0, 80 and 255. Compare the two methods responsible for
that change in [picture-opt.cpp](../../examples/picture/picture-opt.cpp).
Here is the first:

```cpp
OpFoldResult ClipOp::fold(FoldAdaptor adaptor) {
  auto input = dyn_cast_if_present<IntegerAttr>(adaptor.getInput());
  if (!input)
    return {};
  int64_t value = std::clamp<int64_t>(input.getInt(), 0, getSignedLimit());
  return IntegerAttr::get(getType(), value);
}
```

Why read `adaptor.getInput()` instead of `getInput()`? The latter
returns the **SSA value**. The fold adaptor carries a known
constant **attribute** for that position when one is available.
For the last pixel it contains 270. The method returns an
attribute holding 255, with the clip result type `i32`. It has
not built an `arith.constant` or edited the return.

The second method, `PictureDialect::materializeConstant`,
delegates construction to `arith::ConstantOp::materialize`.
A dialect can define its own arithmetic operation without also
defining its own syntax for every literal.

Compare `@two_outputs` in the same file. Both limits are known,
but the argument is not. The empty return from the hook means
**no fold**, not an answer of zero and not an error. The
[canonicalization method](canonicalization.md#simplify-a-chain-without-changing-its-other-user)
can still do useful work there.

## A tempting rule that needs a stronger premise

Try generalizing an integer identity to floating point. Replacing
`x * 0.0` by positive zero changes the result for infinities, NaNs
and some signs of zero. A folder must obey the operation's precision,
rounding and flag semantics. If the information it needs is missing,
leaving an operation alone is a valid result.

For the extended addition, change the zero in the first test to one.
The input byte 255 produces a low byte of zero and a true carry,
whereas 254 produces 255 and a false carry. No single constant carry
works for both cases. If the carry is unused, a different
[canonicalization](canonicalization.md) can replace the extended
operation with a wrapping add. That change creates a new operation
and depends on its users, exactly the kind of work the pattern
framework supports.
