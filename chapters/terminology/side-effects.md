# Side Effects

A function that returns nothing can still record the winning score.
A calculation that touches no memory can still be unsafe to execute
early. These are two reasons a compiler cannot decide what to remove
or move simply by counting SSA results.

A **side effect** is behavior such as a write to shared storage that
matters beyond the values returned by an operation. In control-flow
IR we also need to reason about what happens if an operation runs
on a path where it used to be skipped. Let's separate those two
questions with [effects.mlir](../../examples/effects.mlir).

## Can I delete this computation?

```mlir
func.func @record(%log: memref<1xi32>, %x: i32, %enabled: i1) {
  %zero = arith.constant 0 : index
  %unused = arith.addi %x, %x : i32
  scf.if %enabled {
    memref.store %x, %log[%zero] : memref<1xi32>
  }
  return
}
```

Run `mlir-opt examples/effects.mlir --canonicalize`. In `@record`
the addition disappears. The conditional and store remain, even
though the conditional has no results. How could you test that
decision without a compiler?

Start the log at 6 and call the function with `%x = 11`. When
enabled, a later read by the caller must see 11. When disabled,
it must still see 6. Removing the addition changes neither answer.
Removing the store breaks the enabled case. Moving it out of the
conditional breaks the disabled case.

The compiler has to look through the region boundary. An operation
with regions can declare that its effects depend on the operations
inside them. An `scf.if` containing only unused pure arithmetic and
one containing a store look alike if all you inspect is the outer
result list. The nested contents change the answer.

An unused operation is a *candidate* for dead-code elimination.
Generic code can ask `isOpTriviallyDead` rather than implementing
a rule such as "erase everything with no users." Terminators and
symbols have their own reasons to remain. A return transfers
control, and a function may have callers whose references are
stored in attributes rather than in SSA use lists.

## Can I execute this computation earlier?

```mlir
func.func @quotient_or_zero(%x: i32, %d: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %ok = arith.cmpi ne, %d, %zero : i32
  %out = scf.if %ok -> (i32) {
    %q = arith.divui %x, %d : i32
    scf.yield %q : i32
  } else {
    scf.yield %zero : i32
  }
  return %out : i32
}
```

For `%x = 20` and `%d = 4` the answer is 5. For `%d = 0` the
condition is false, the program never divides, and the answer is 0.
A tempting rewrite computes the quotient first and selects the result
afterward. Here is the **incorrect** replacement body for this
contract.

```mlir
%zero = arith.constant 0 : i32
%ok = arith.cmpi ne, %d, %zero : i32
%q = arith.divui %x, %d : i32
%out = arith.select %ok, %q, %zero : i32
return %out : i32
```

The select chooses between two SSA values. It does not guard the
instructions that produced them. With a zero divisor this version
performs an operation with undefined behavior before the choice is
made. The IR can parse and verify and still violate the original
program's promise.

Executing an operation where it might previously have been skipped
is called **speculation**. A proof that the divisor is nonzero at
the proposed insertion point changes the answer for unsigned
division. A proof that it is nonzero *inside* the true branch is
insufficient. The first proof covers every execution at the new
location. The second covers only the executions we already knew
were safe.

## The two checks behind purity

For MLIR's general-purpose helpers in this snapshot,
`isPure(op)` combines two checks.

| Question | Helper | Example of a reason to say no |
|---|---|---|
| Is the operation free of modeled memory effects? | `isMemoryEffectFree` | A store writes through a buffer. |
| Is evaluating the operation speculatively safe? | `isSpeculatable` | A divisor could be zero, or a loop could run forever. |

`MemoryEffectOpInterface` describes effects on resources. The
`ConditionallySpeculatable` interface lets an operation look at its
particular operands and attributes before it answers. A fixed
nonzero divisor may give a more useful answer than an unknown
function argument. A dialect that declares an operation `Pure` is
making a strong promise to every pass using that information.

Even a pure operation needs available operands and a legal location.
Moving a calculation before a branch may also increase how often it
runs. A legality check does not tell you whether the extra work is
worth it.

## Model an unfamiliar operation

Suppose you are adding an operation that displays an integer and
also returns that same integer. A later optimization replaces every
use of the result with the original input. Should the display
disappear? If a user can see it, the display is part of the
semantics. Model the relevant output resource, even if the operation
does not write a conventional array.

Conversely, a diagnostic string attached to the operation for a
compiler developer is not by itself a runtime output effect. Decide
what the source program can observe, then state the contract. Missing
effect information generally forces conservative behavior. Incorrectly
claiming that there are no effects can miscompile a program.

These examples concern ordinary control-flow regions. Graph regions
can have different execution semantics. Consult the owning dialect
before treating textual order as program order. The
[side effects and speculation rationale](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Rationale/SideEffectsAndSpeculation.md)
discusses the scope of the model. [Memory Effects](memory-effects.md)
shows why even two identical-looking reads can disagree.
