# Introduction

Suppose a counter should advance only when a request succeeds. With a
starting value of 41, a success gives 42 and a failure leaves 41. Now imagine
opening a compiler dump and finding **two** additions. Did the compiler
introduce a bug? You can answer that question with a pencil, even if you
have never built a compiler.

This chapter follows the counter through two compiler passes. A *pass* is a
step the compiler runs on a program. The first one simplifies the arithmetic.
The second changes how the program expresses a choice. By the end you will
be able to locate the original decision even after the word `if` disappears.

## Read from the return value

Here is the input for the first experiment, [`counter.mlir`](../examples/counter.mlir). The percent
signs introduce names for values. Read `i1` as a one-bit condition and
`i32` as a 32-bit integer. `@increment_if` names the function.

```mlir
func.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %answer = scf.if %take -> (i32) {
    %next = arith.addi %x, %one : i32
    scf.yield %next : i32
  } else {
    %same = arith.addi %x, %zero : i32
    scf.yield %same : i32
  }
  return %answer : i32
}
```

Begin at the last line inside the function. It returns `%answer`. Look to
the left of each equals sign until you find where that value comes from.
The definition starts with `scf.if` and ends at the closing brace of the
`else` arm. That entire conditional produces one integer.

Where does the integer come from? Each arm ends in `scf.yield`. A yield
hands a value to the enclosing conditional. Control then continues *after*
the conditional, so the function still has to return the answer. Compare
that with a source language where each arm could simply return from the
function. The distinction will matter when we add work after the branch.

Trace just one execution at a time.

| Input | Arm entered | Calculation in that arm | Value handed to the return |
|---|---|---|---|
| `true, 41` | First | `41 + 1` | 42 |
| `false, 41` | Second | `41 + 0` | 41 |

The second addition is redundant. The test is still essential. Removing
the redundant calculation and removing the decision would give different
programs. This is a useful first habit when reading compiler output. Write
down two inputs that exercise different paths before you decide what a pass
is allowed to change.

## Run a pass and explain what disappeared

The examples use `mlir-opt`, a command-line program distributed with MLIR.
You can follow the printed results here without installing it. With the
tool on your path and the input above in `counter.mlir`, run each command
on the **same original file**.

```bash
mlir-opt --version
mlir-opt counter.mlir
mlir-opt counter.mlir --canonicalize
```

The linked file also includes a small `@main` function to supply test inputs.
Focus on `@increment_if` for now. The first command identifies your build. The second parses the text, checks
the IR and prints it again. You may see an outer `module`, different names
such as `%arg0`, or different spacing. Compare that output with the third
command's result to separate printer choices from changes made by the pass.
None of these commands calls the function with a sample input.

In the third output, find the second arm. With our names restored, the
simplified function reads as follows.

```mlir
func.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %answer = scf.if %take -> (i32) {
    %next = arith.addi %x, %one : i32
    scf.yield %next : i32
  } else {
    scf.yield %x : i32
  }
  return %answer : i32
}
```

There are two changes to account for. Adding zero to this integer gives
the original bit pattern for every possible input, so the second yield
can use `%x` directly. That removes the last use of `%zero`. Producing
the constant has no observable side effect, so that operation can disappear
as well. If another operation used the zero, the compiler would have to
account for that use too.

Why does the pass leave the first add? It would need a value equal to
`%x + 1`. The caller supplies `%x`, so the compiler cannot replace the sum
with 42 just because our example uses 41. A fact about one execution makes
a good test. A rewrite needs a reason that covers every allowed execution.

## Find the choice after lowering

The next command explicitly orders the two passes. `builtin.module` names
the container on which this pipeline runs.

```bash
mlir-opt counter.mlir --pass-pipeline='builtin.module(canonicalize,convert-scf-to-cf)'
```

In this build the conversion produces the following control flow. The
labels and value names here describe their roles so you can compare the
paths without tracking numbered temporaries.

```mlir
func.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  cf.cond_br %take, ^advance, ^keep
^advance:
  %next = arith.addi %x, %one : i32
  cf.br ^join(%next : i32)
^keep:
  cf.br ^join(%x : i32)
^join(%answer: i32):
  cf.br ^exit
^exit:
  return %answer : i32
}
```

A caret names a block of instructions. `cf.cond_br` chooses the first
destination for true and the second for false. Only one branch into
`^join` runs on any given call. Its parenthesized argument supplies the
value of `%answer`. Even though `^exit` uses `%answer` without receiving
it as an argument, the only way to reach the exit passes through `^join`.
That guarantee is called [dominance](terminology/value.md).

Run the two test inputs through this version. The answer at the join
should match the answer at the corresponding yield. Counting lines would
suggest the compiler has made the program bigger. Comparing what is
explicit shows why it did so. A later pass can now inspect the destinations
of each jump directly. An earlier pass that wanted to move a whole conditional
would have had an easier job with the nested form.

## Make a change that should fail

Try replacing the second yield in the original function with
`scf.yield %take : i1`. The replacement has a real value and accurately
describes its type. Yet the enclosing `scf.if` promises an `i32` on either
path. The verifier reports a disagreement along the edge from the yield
to the conditional. Read both locations when a diagnostic points to the
parent even though you changed a child.

Now replace the same yield with `scf.yield %one : i32`. This version passes
type checking. With input `false, 41` it returns 1. The verifier enforces
rules defined for MLIR operations. Only you, the author of the counter,
know that a failed request should leave the count alone. This is why
practical compiler tests check both well-formedness and behavior.

## Choose a route through the manual

Continue to [What Is MLIR?](what-is-mlir.md) for the connection between
these printed forms and the program a compiler holds in memory. The
[terminology chapters](terminology/index.md) teach how to inspect and
change it. The [lowering chapter](terminology/lowering.md) takes the same
counter to LLVM IR, and [tooling](terminology/tooling.md) shows how to
run a test with concrete inputs.

When a real dump lands on your desk, use the operation prefix to choose a
chapter. For `scf.if`, start in [`scf`](scf.md). Look for the worked
example, identify the result and conditions that matter to your bug, then
use the operation and pass inventories to locate the exact spelling. If
your question concerns a transition, read both sides. The
[`cf` chapter](cf.md) explains where the values yielded by `scf.if` go.

A fragment in a longer discussion may depend on arguments or declarations
shown earlier. A complete example includes its enclosing function or other
required context. Tool-specific chapters identify the project responsible
for interpreting the IR. The [external ecosystem guide](external-ecosystem.md)
explains why a program accepted by one MLIR tool can be unfamiliar to another.

For more command-line experiments, see LLVM's
[guide to using `mlir-opt`](https://mlir.llvm.org/docs/Tutorials/MlirOpt/).
