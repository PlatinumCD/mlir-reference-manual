# Transformation

Our target can compare integers and choose between them. It has no
instruction for signed maximum. Replacing one maximum with two
operations makes the IR longer. Is that progress?

A **transformation** is a change to the IR with a purpose and a
correctness obligation. For a target lowering, progress may mean that
the next tool can express the computation at all. For a simplification,
it may mean that many equivalent expressions become one recognizable
form. In either case you need a way to check what the new program does.

## State the rule in terms of a result

Here is the input of the [sample pass](pass.md).

```mlir
func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}
```

We want the result to be the greater of the operands interpreted as
signed 32-bit integers. The target's comparison produces a one-bit
answer. The select can turn that bit into the winning input value.

```mlir
func.func @larger(%x: i32, %y: i32) -> i32 {
  %flag = arith.cmpi sgt, %x, %y : i32
  %m = arith.select %flag, %x, %y : i32
  return %m : i32
}
```

A short proof covers all ordinary integer inputs. If `x > y`, the flag
is true and the result is `x`. If `x < y`, it is false and the result
is `y`. If `x = y`, the false arm selects `y` and both inputs have the
same bits. The comparison and select do not introduce a memory access
or a new path through the program. For poison inputs the integer
comparison propagates poison to the condition, so the select cannot
silently choose a defined alternative in place of the original poisoned
maximum.

There is no subtraction in that proof. An alternative implementation
might test whether `x - y` is positive. In 32 bits, choose the greatest
positive signed integer for `x` and -1 for `y`. Their mathematical
difference is 2,147,483,648, whose low 32 bits represent the most
negative signed integer. The subtraction test picks the wrong winner.
A direct signed comparison avoids introducing that overflow case.

## Use examples that distinguish tempting mistakes

Each row below has a purpose. Test a rewrite against the error it
could realistically make.

| `x` | `y` | Expected | What the case checks |
|---|---|---|---|
| 7 | 3 | 7 | The true arm returns the left operand. |
| 3 | 7 | 7 | The false arm returns the right operand. |
| -2 | 3 | 3 | A mistaken unsigned comparison would choose -2. |
| -8 | -2 | -2 | Negative inputs remain negative when both are negative. |
| 4 | 4 | 4 | The equal case still yields a defined input. |
| 2,147,483,647 | -1 | 2,147,483,647 | A wrapped subtraction can reverse the ordering. |

You can execute a test locally. [run.mlir](../../examples/maximum/run.mlir)
contains the original function and an entry point that supplies the
third pair of inputs.

```mlir
func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}

func.func @main() -> i32 {
  %a = arith.constant -2 : i32
  %b = arith.constant 3 : i32
  %answer = func.call @larger(%a, %b) : (i32, i32) -> i32
  return %answer : i32
}
```

With the sample [`manual-opt` executable](pass.md) built and the LLVM
tools on your path, run the transformed program.

```bash
build/maximum/manual-opt examples/maximum/run.mlir --require-no-signed-max |
  mlir-opt --convert-to-llvm |
  mlir-runner -e main -entry-point-result=i32
```

The result is 3. To compare the original on this target, run
`mlir-opt examples/maximum/run.mlir --convert-to-llvm | mlir-runner -e main -entry-point-result=i32`.
This backend can lower both representations, so it serves as a useful
test environment even though the teaching target accepts fewer operations.
Change the inputs in `@main` to try the other rows.

## Decide what must stay outside the rule

The actual pattern matches `arith.maxsi` on scalar `i32` values.
An `i16` maximum has similar mathematical behavior, but the teaching
target only has an implementation for the wider scalar. A pass could
extend both operands, compare at 32 bits, and choose the original
16-bit winner. That would be a different transformation with its own
decision about sign extension and its own tests.

A vector maximum would need a vector of decision bits. A floating
maximum would need a precise rule for NaNs and signed zeros.
A result with the right shape is insufficient evidence that those
cases agree. The [rewrite pattern](rewrite-pattern.md) makes its
supported domain explicit so the next person extending it can see
which proof is missing.

## Preserve the computation around a match

In the example the result flows directly to one return. In a real
program the maximum could feed a store, another addition and a branch.
A correct replacement updates *every* use in scope. Creating a select
before the old maximum puts it after both available input definitions
and before the original users. Replacing the old result through a
[pattern rewriter](pattern-rewriter.md) keeps the use lists and the
driver's worklist consistent.

Inspect other information too. A comparison derived from a source
expression should carry a useful location. An operation with additional
attributes may need a policy for preserving them. If a proposed rewrite
moves a load or duplicates a call, the proof must include memory,
ordering and possible execution on new paths. A calculation that is
safe to replace in place may be unsafe to execute earlier.

## Measure the right outcome

After expansion the sample uses two arithmetic operations instead of
one. The target's restriction can justify that cost. A target with a
native maximum may prefer the original form. In fact,
[canonicalization](canonicalization.md) recognizes the compare and
select and may reconstruct the maximum.

Choose a test for each obligation. An execution test catches incorrect
answers. A structural test checks that the unsupported operation is
gone at the exact handoff. A negative test checks that unexpected
types are either preserved or diagnosed according to the pass's promise.
The [example checks](../../examples/maximum/test.sh) exercise both
sides of that distinction.

The next chapter runs the two directions of this transformation in
opposite orders. It shows why a correct local rewrite can still leave
a pipeline with the wrong final representation.
