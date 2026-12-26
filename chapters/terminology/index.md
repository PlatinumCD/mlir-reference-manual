# MLIR Terminology and Core Concepts

When a compiler prints "failed to legalize operation", it is tempting to
start editing the line it printed. Before changing anything, work out
**which question the compiler was answering**. Could it parse the line?
Did the operands make sense together? Did a conversion have permission
to leave this operation in its output? Each question belongs to a
different part of MLIR, and the answer determines where to look.

The chapters in this section follow those distinctions from the text of a
program into the implementation of a pass. You can read them in order or
start with the symptom that led you here.

## One line, three ways to investigate it

A display stores brightness in a byte, with 0 for black and 255 for maximum
brightness. A request to increase 250 by 10 should produce 255. Ordinary
eight-bit addition wraps back to 4. Here is a version that checks whether
the addition carried out of the top bit.

```mlir
func.func @saturating_add(%x: i8, %y: i8) -> i8 {
  %max = arith.constant 255 : i8
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  %answer = arith.select %carry, %max, %low : i8
  return %answer : i8
}
```

**As a programmer**, start with the boundary values. For 245 and 10 the
sum fits exactly. The carry is false, and the select returns 255. For 246
and 10 the low byte is zero and the carry is true. The select chooses
255 again. The two executions give the same answer for different reasons.
Test 12 and 10 as well. The answer must be 22, so a faulty implementation
that always returns 255 cannot pass all three cases.

**As an IR reader**, start at the return and follow its input back to the
select. The select needs a condition and two alternatives. One arithmetic
operation supplies both the condition and the low byte. The values have
different types, different uses and different meanings even though the same
line defines them. [Operation](operation.md) dissects this exact example.

**As a pass author**, try to simplify it. Could a cheaper, single-result
add do the job? Cover the carry operand in the select with your finger.
You can still compute the low byte, but you have lost the information
that distinguishes 250 plus 10 from 2 plus 2. Both have low byte 4.
A compiler may discard the carry when it proves no consumer needs it.
In this version the select needs it.

## Follow a question through the compiler

### How is this program put together?

Begin with [operations](operation.md) and the [dialect](dialect.md) that
defines them. Follow a [value](value.md) to its users, read the
[type](type.md) on that edge, and separate a constant payload or comparison
predicate from the runtime inputs in [Attribute](attribute.md).

Next, look at ownership. A [block](block.md) groups operations, a
[region](region.md) groups blocks, and the surrounding operation determines
how to enter and leave that region. A [module](module.md) holds definitions.
A [symbol](symbol.md) gives a definition a name that survives printing and
parsing. A [function](function.md) combines a callable signature with those
rules for scope and control flow. For a failed call lookup, go directly to
[Symbol Table](symbol-table.md).

### Why did my edit fail?

A [trait](trait.md) may require two fields to agree. An
[interface](interface.md) may supply a check or tell another pass how to
interpret a region. [Verification](verification.md) explains which
constraints a compiler can enforce. If the error mentions punctuation or
an unresolved operand, compare [parsing and printing](parsing-and-printing.md)
with the [custom assembly format](custom-assembly-syntax.md) for the
operation. An omitted type can still impose a constraint.

### Why did a pass change this?

A [pass](pass.md) runs on a particular operation. An [analysis](analysis.md)
supplies evidence. A [transformation](transformation.md) must preserve the
behavior that evidence justifies. Follow an example from
[canonicalization](canonicalization.md) and [folding](folding.md) into a
[rewrite pattern](rewrite-pattern.md) and the
[rewriter](pattern-rewriter.md) that safely changes the use lists.

For questions about removing or moving work, read [Side Effects](side-effects.md)
and [Memory Effects](memory-effects.md) together. For questions about a new
copy or an unexpected dynamic dimension, try [Bufferization](bufferization.md)
and [Shape Inference](shape-inference.md).

### Why is an operation still here?

[Dialect Conversion](dialect-conversion.md) explains how patterns work
together toward a target. [Type Conversion](type-conversion.md) follows a
changing representation across a function boundary. [Legality](legality.md)
explains what success permits. [Lowering](lowering.md) takes the counter
from the [Introduction](../introduction.md) through the LLVM dialect into
LLVM IR. [Pass Pipeline](pass-pipeline.md) and [Tooling](tooling.md) show
how to isolate a change and run a test.

## Choose a hands-on path

There are two small C++ projects in this section. They share a
compiler build but ask different questions.

- [Picture](dialect.md#build-the-picture-dialect) starts with a
  missing dialect and ends with a working compiler for one pixel
  operation. Choose it to see how the definition, generated methods
  and custom C++ code fit together.
- [Maximum](pass.md#build-the-example-driver) uses operations that
  already exist. Choose it to see why the same rewrite can be an
  optional improvement in one pass and a requirement in another.

Both have short executable tests. You can also follow the printed
inputs and expected results without building anything.

## Using the examples

Full functions can go into `mlir-opt` when its build includes the relevant
dialects. Short excerpts use the inputs named in the surrounding discussion.
The C++ examples focus on methods called inside a compiler, where a context,
builder or rewriter already exists. The [source guide](source-map.md)
explains how to find the corresponding declarations, follow a diagnostic
back to its origin and compare the examples with your checkout.

As you read, keep one small input and one edge case beside the IR. Whenever
a pass introduces a new operation, ask where the answer to each input now
comes from. That habit will serve you just as well in an unfamiliar dialect
as in the arithmetic example here.
