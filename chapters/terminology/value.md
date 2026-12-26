# Value

A compiler engineer wants to fuse a calculation into its only consumer.
In the following function one operation reads the result of the
subtraction. Does that mean the result has one use?

```mlir
func.func @squared_difference(%a: i32, %b: i32) -> i32 {
  %delta = arith.subi %a, %b : i32
  %square = arith.muli %delta, %delta : i32
  return %square : i32
}
```

There is one distinct *user*, the multiplication, and two *uses*, its
left and right operand slots. A pass that copied the calculation once per
use would duplicate the subtraction. This is the practical reason to
understand a value as a definition with a list of references to it.
Simply counting lines where the printed name appears gives the wrong
answer.

## One definition, several names over time

An MLIR `Value` is a small handle to something defined in the IR. It
can be an operation result (`OpResult`) or a block argument
(`BlockArgument`). Each has a type. In `@squared_difference`, `%a` and
`%b` are the two arguments of the entry block. `%delta` is result zero
of the subtraction. `%square` is result zero of the multiplication.
The return uses a value and creates no result of its own.

The spelling `%delta` is local to the assembly text. A printer can rename
it `%0`. Two distinct subtractions can have identical input values and
types and still define different results. Proving those results
interchangeable is work for an optimization such as common subexpression
elimination. Comparing two `Value` handles for equality only tells you
whether they denote the same definition.

This distinction becomes especially important for a multi-result
[operation](operation.md). Both the sum and carry of
`arith.addui_extended` refer back to the same operation. Comparing only
their defining operations would conflate an integer with the flag that
tells you whether it overflowed.

## Inspect the defining end

Here is the body of a small inspection utility. It assumes a nonempty
`mlir::Value v` and prints enough information to find its definition
without relying on names assigned by the printer.

```cpp
if (auto result = llvm::dyn_cast<mlir::OpResult>(v)) {
  llvm::errs() << result.getOwner()->getName()
               << " result " << result.getResultNumber() << "\n";
} else {
  auto arg = llvm::cast<mlir::BlockArgument>(v);
  llvm::errs() << "block argument " << arg.getArgNumber() << "\n";
}
```

A common shortcut is `v.getDefiningOp()`. For `%delta` it returns the
subtraction. For `%a` it returns a null pointer. That is a normal answer
for an input. To keep tracing an argument you have to inspect *how the
block is entered*. For a function parameter, look at callers. For a
join, look at predecessor branches. For a loop accumulator, examine the
initial value and the yield. There may be more than one source.

## Inspect the consuming end

Each use lives in an `OpOperand`. It records the value that an operation
currently reads in one position. Walking the use list of `%delta` gives
two entries, both owned by the same multiplication.

```cpp
for (mlir::OpOperand &use : v.getUses()) {
  llvm::errs() << use.getOwner()->getName()
               << " operand " << use.getOperandNumber() << "\n";
}
```

Expect operand positions 0 and 1, in either order. The order of the use
list carries no execution guarantee. `getUsers()` gives the owner for
each use and can repeat an operation. `hasOneUse()` is false in this
case. To count distinct users, collect the owners in a set.

Try substituting `%a` for just the second use of `%delta`. For inputs
7 and 4, the original computes `3 * 3 = 9`. The changed version computes
`3 * 7 = 21`. Both are type-correct. Redirecting a use is an edit to
the program's data flow, and it requires a reason that covers the
specific operand being changed.

## Scope and dominance

Consider a different task. Double a number on one path and leave it
unchanged on the other. This deliberately broken function references a
value that does not exist on every path.

```text
func.func @broken(%choose: i1, %x: i32) -> i32 {
  cf.cond_br %choose, ^left, ^right
^left:
  %twice = arith.addi %x, %x : i32
  cf.br ^end
^right:
  cf.br ^end
^end:
  return %twice : i32
}
```

Read it once with `%choose` false. Execution jumps directly to `^right`
and from there to `^end`. It has never evaluated the definition of
`%twice`. The verifier reports `operand #0 does not dominate this use`.
Moving the printed block labels around cannot repair the missing
definition.

In a reachable control-flow block, a definition *dominates* a use when
all paths to the use go through the definition and the ordering inside a
block makes the value available. The solution is to say what each
predecessor contributes.

```mlir
func.func @maybe_double(%choose: i1, %x: i32) -> i32 {
  cf.cond_br %choose, ^left, ^right
^left:
  %twice = arith.addi %x, %x : i32
  cf.br ^end(%twice : i32)
^right:
  cf.br ^end(%x : i32)
^end(%answer: i32):
  return %answer : i32
}
```

Here `%answer` is defined at the entry to `^end`. Its definition
dominates the return even though neither incoming edge dominates the
other. Read [Block](block.md) to see why this design also handles a
loop backedge. [Region](region.md) explains how the rules differ in a
graph region and at an isolation boundary.

## SSA can describe changing state

In the [score loop](../what-is-mlir.md), `%acc` receives a new number
on each execution of the same body. Its *static* definition is a single
block argument. Its *dynamic* value depends on the iteration. The
program expresses the recurrence with the value passed around the
backedge. Nothing assigns into the previous iteration's `%acc`.

Now compare that with memory.

```mlir
func.func @replace_first(%p: memref<1xi32>, %x: i32) -> (i32, i32) {
  %i = arith.constant 0 : index
  %before = memref.load %p[%i] : memref<1xi32>
  memref.store %x, %p[%i] : memref<1xi32>
  %after = memref.load %p[%i] : memref<1xi32>
  return %before, %after : i32, i32
}
```

If the buffer starts with 3 and `%x` is 7, the function returns 3 and
7. The SSA reference `%p` has the same definition throughout. The contents
of the referenced storage change. This is why equal operands alone do
not justify merging two loads. A pass also needs to reason about
[memory effects](memory-effects.md).

## Replacing a definition safely

Suppose a rewrite finds `%delta = arith.subi %a, %zero : i32` and
proves that `%zero` is the integer constant zero. It can redirect both
multiplication operands to `%a`. Before making that edit, check three
properties.

1. **Meaning.** Subtracting zero preserves every input bit pattern here.
   For a different operation, prove the identity under its exact semantics.
2. **Availability.** The replacement is in scope and dominates both uses.
   A value computed in just one branch would fail this test.
3. **Type and lifetime.** The replacement has the type each user expects
   and its owner will survive the rewrite. Handles to an erased
   operation's results become invalid.

Inside a pattern, `rewriter.replaceOp(sub, sub.getLhs())` performs the
redirection and removes the matched subtraction. It also tells the driver
what changed. A lower-level `replaceAllUsesWith` rewires uses but leaves
the original definition in place. If the replacement itself reads the old
value, blindly redirecting **every** use can even produce a cycle through
the replacement. Decide which uses should change before you edit.

The C++ [Value API](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/Value.h) also exposes
`setType`. Changing that field leaves the defining operation and all
its users in need of review. For a real change of representation, the
[type conversion](type-conversion.md) machinery coordinates those edits.
Continue with [Type](type.md) to see which facts travel on each value.
