# Lowering

When we read "increment the counter if the switch is on," we picture
one decision and one answer. A machine needs to know where to jump,
which value arrives along each path, and how to pass it to the caller.
**Lowering** is the process of making decisions like these explicit
as the program moves toward a particular consumer.

Follow one number all the way through [counter.mlir](../../examples/counter.mlir).
The caller supplies `true` and 41. We expect 42. The interesting part
is where that answer lives when the operation that used to produce it
no longer exists.

## Start with a result on the conditional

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

The result of `scf.if` is available to the return outside both regions.
The true region computes 42. The false one would compute 41. Only the
chosen region executes. Each `scf.yield` says what that region supplies
as the result. The extra addition of zero gives us a small
simplification to watch along the way.

Keeping this form is useful when a transformation wants to examine
the two arms as a unit. The regions tell you exactly where to look.
The price of lowering early is having to recover that structure from
a collection of blocks if you need it again.

## Replace the region results with branch operands

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf
```

Here is `@increment_if` from that stage with labels chosen for clarity.
The file also contains `@main`.

```mlir
func.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  cf.cond_br %take, ^yes, ^no
^yes:
  %next = arith.addi %x, %one : i32
  cf.br ^join(%next : i32)
^no:
  %same = arith.addi %x, %zero : i32
  cf.br ^join(%same : i32)
^join(%answer: i32):
  cf.br ^done
^done:
  return %answer : i32
}
```

The computation used to have one operation with two regions. It now
has a [control-flow graph](../cf.md) with two edges into `^join`.
The chosen predecessor sends its answer to the block argument. With
the switch on, the branch from `^yes` supplies 42. With it off, the
branch from `^no` supplies 41. There is no storage location into
which both arms must write. The data moves with control.

The last unconditional branch can look unnecessary. Lowering often
makes a continuation block for whatever followed the original
operation. A separate simplification can merge blocks when it is safe.
Leaving it visible here makes the original return easy to find.

## Put the graph in the LLVM dialect

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf \
  --convert-to-llvm --reconcile-unrealized-casts
```

Look for `llvm.func`, `llvm.cond_br`, `llvm.add` and `llvm.return`.
The block argument survives. In this build the false path already
passes the original input: adding zero folded away during conversion.
The meaningful part of the function now looks like this.

```mlir
llvm.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = llvm.mlir.constant(1 : i32) : i32
  llvm.cond_br %take, ^yes, ^no
^yes:
  %next = llvm.add %x, %one : i32
  llvm.br ^join(%next : i32)
^no:
  llvm.br ^join(%x : i32)
^join(%answer: i32):
  llvm.br ^done
^done:
  llvm.return %answer : i32
}
```

This is still MLIR. The [LLVM dialect](../llvm.md) is a representation
that MLIR's passes and verifier understand. We have chosen LLVM's
operations, but we have not yet produced LLVM IR, an object file or
a runnable binary.

## Translate the block argument

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf \
  --convert-to-llvm --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir
```

Look for a `phi` instruction. Renaming the numeric identifiers in
the output gives the following LLVM IR.

```llvm
define i32 @increment_if(i1 %take, i32 %x) {
entry:
  br i1 %take, label %yes, label %no
yes:
  %next = add i32 %x, 1
  br label %join
no:
  br label %join
join:
  %answer = phi i32 [ %x, %no ], [ %next, %yes ]
  br label %done
done:
  ret i32 %answer
}
```

MLIR's branches listed the values being sent. LLVM IR's `phi` lists
the incoming value and predecessor pairs at the receiving end. The
association is the same. Notice that `%no` comes first here. The
predecessor label, not the order of the pairs, identifies the value.

To run the program, feed the LLVM *dialect* stage directly to the
runner, which handles translation and execution on a supported host.

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf \
  --convert-to-llvm --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32
```

The result is 42. Change the boolean in `@main` to false and check
for 41. Testing both paths matters: forwarding the incremented value
unconditionally would pass the first test.

## What a missing stage looks like

Try `mlir-opt examples/counter.mlir --convert-to-llvm` alone. In the
build used here, the result has an `llvm.func` that still contains
`scf.if`. The conversion uses dialect interfaces available for that
step. Success there is not a promise that the LLVM translator
understands every remaining operation. The earlier structural
conversion made the missing decision about branches.

When a lowering stalls, identify what information an operation still
carries. Structured control needs a choice of blocks. A tensor
update may still need a choice of storage.
[Bufferization](bufferization.md) tackles that different decision.
The [LLVM target guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/TargetLLVMIR.md) describes
the responsibilities of conversion and translation.
