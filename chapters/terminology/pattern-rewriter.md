# Pattern Rewriter

How many things must change when you replace one line of MLIR? Count
the uses of `%m` in this function before reading on.

```mlir
func.func @twice_and_compare(%x: i32, %y: i32) -> (i32, i1) {
  %m = arith.maxsi %x, %y : i32
  %twice = arith.addi %m, %m : i32
  %left = arith.cmpi eq, %m, %x : i32
  return %twice, %left : i32, i1
}
```

There are two **users** and three **uses**. The addition owns two
operand positions, both referring to `%m`. The equality test owns a
third. A change that updates only one operand per instruction leaves
a reference to the very definition we intend to remove.

A **pattern rewriter** is the editing object supplied by the driver.
It provides an insertion point and IR building facilities. It also
reports changes to the machinery that is tracking the rewrite.
Those two jobs explain why even a small pattern should use it for
*every* mutation.

## Trace the three edges

Run the [example pass](pass.md) on the function above with
`--pass-pipeline='builtin.module(func.func(expand-signed-max))'`.
Here is the result with descriptive value names.

```mlir
func.func @twice_and_compare(%x: i32, %y: i32) -> (i32, i1) {
  %flag = arith.cmpi sgt, %x, %y : i32
  %winner = arith.select %flag, %x, %y : i32
  %twice = arith.addi %winner, %winner : i32
  %left = arith.cmpi eq, %winner, %x : i32
  return %twice, %left : i32, i1
}
```

Take `x = 7` and `y = 7`. The first comparison is false and we
choose the right input. The final equality is true because the
winning *value* equals the left input. It would be wrong to reuse
`%flag` as the result of that equality. A new definition is available,
but it answers a different question.

These two calls do the editing in [the pattern](rewrite-pattern.md).

```cpp
Value larger = arith::CmpIOp::create(rewriter, op.getLoc(),
                                     arith::CmpIPredicate::sgt, x, y);
rewriter.replaceOpWithNewOp<arith::SelectOp>(op, larger, x, y);
```

The call to `create` inserts a comparison through the rewriter,
using the location of the old maximum. It does not redirect any of
the three old uses. The second call builds the select, uses the old
operation's location, replaces the original result, and retires the
old operation. The driver can now reconsider the addition and the
comparison. Neither needs to know how the new maximum was computed.

## Choose the smallest edit that expresses the intent

| Intended change | Ordinary rewriter API | Responsibility of the pattern |
|---|---|---|
| Replace a calculation with an existing value | `replaceOp(op, value)` | The value has the right type and dominates every use. |
| Build a replacement operation | `replaceOpWithNewOp<OpTy>` | Supply the right operands, attributes and result information. |
| Redirect uses but keep the definition | `replaceAllUsesWith(from, to)` | Check the new use graph for cycles and scope violations. |
| Remove an unused operation | `eraseOp(op)` | Show that discarding its behavior is allowed. |
| Change a property of a surviving operation | `modifyOpInPlace` | Preserve all relationships affected by that property. |

For a two-result operation, provide the replacements in result order.
If the old results were a sum and a carry bit, keeping the sum alone
does not account for the carry. Even with equal result types, reversing
two replacements can produce well-typed nonsense. For an ordinary
rewrite, result types must match. [Type-changing conversions](type-conversion.md)
have a separate remapping protocol.

Treat an erased or replaced operation as dead. Read the location or
other information you need *before* replacing it. The C++ handle does
not keep the operation alive. A particular conversion driver might
delay a physical erasure, but relying on that detail makes a pattern
unsafe under another driver.

## Put the new definition where its uses can see it

During ordinary pattern application the rewriter starts at the matched
operation. That is a convenient place for a replacement whose operands
were already available there. Moving the comparison into a conditional
region would make its result unavailable to a select outside that
region. Moving it above a definition of `x` would make the comparison
itself invalid.

A helper that temporarily changes the insertion point can use
`OpBuilder::InsertionGuard guard(rewriter);`. The guard restores the
previous point on leaving scope. It does not check dominance, undo
edits, or make an insertion point into a deleted block valid. When
building nested regions, identify which block owns each new value
before deciding where to insert it.

One common trap is adding a wrapper around an existing value. Suppose
you build `%new = wrap(%old)` and then replace *all* uses of `%old`
with `%new`. The wrapper now consumes its own result. If the goal is
to retain that dependency, use `replaceAllUsesExcept` with the wrapper
as the exception and make sure the wrapper dominates the other uses.
The original definition now has an essential remaining use.

## Why the driver needs to hear about edits

A bare `op->erase()` can leave a pointer to the erased operation in a
driver's worklist. A direct change to an operand can leave a newly
simplifiable user off the list. These bugs may be invisible in a
one-operation test. The IR can even look correct after printing, while
the next visit uses stale driver state.

When keeping the root, an in-place change can be more direct. For
example, a pattern that normalizes `x > y` to `y < x` can update both
operands and the signed predicate together. Inside a method taking an
`arith::CmpIOp op`, the essential code is:

```cpp
if (op.getPredicate() != arith::CmpIPredicate::sgt)
  return failure();
Value x = op.getLhs(), y = op.getRhs();
rewriter.modifyOpInPlace(op, [&] {
  op->setOperand(0, y);
  op->setOperand(1, x);
  op.setPredicate(arith::CmpIPredicate::slt);
});
return success();
```

The guard makes the change one-way. The callback groups a start and
a finalization notification. The lower-level API also has a cancel
notification. Do not assume cancellation provides a general undo
mechanism. Finish the checks before starting to edit.

When a rewrite misbehaves, inspect three artifacts separately: the
new instruction sequence, every operand that used the old results,
and the driver's record of what it visited. The
[rewriter interface](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/PatternMatch.h)
specifies the notification contract. [Dialect Conversion](dialect-conversion.md)
adds a reason to track replacements even when a user cannot yet
accept the type of the new value.
