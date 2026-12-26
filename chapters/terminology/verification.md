# Verification

You change a single line inside the second arm of a conditional. The
compiler points at the *first* line of the conditional. Is the diagnostic
wrong? In MLIR, a parent operation often owns a rule that involves several
children. Reading the diagnostic as a relationship between locations
usually tells you more than reading it as a complaint about one line.

## Reproduce a mismatch

Here is a deliberately invalid file, [bad-yield.mlir](../../examples/bad-yield.mlir). The comments
are instructions for a diagnostic test. A normal parser ignores them.

```text
func.func @broken(%take: i1, %x: i32) -> i32 {
  // expected-error@+1 {{successor operand type #0}}
  %r = scf.if %take -> (i32) {
    scf.yield %x : i32
  } else {
    // expected-note@+1 {{region branch point}}
    scf.yield %take : i1
  }
  return %r : i32
}
```

Run the first command to see the failure. Use the second to check that
the failure has the expected shape.

```bash
mlir-opt examples/bad-yield.mlir
mlir-opt examples/bad-yield.mlir --verify-diagnostics
```

The first command reports that the successor operand type at position
zero is `i1` while the expected input type is `i32`. It identifies
`scf.if` and attaches a note at the second `scf.yield`. The second
command succeeds on the build used here because the expected diagnostic
and note occurred on the specified lines. `@+1` means the line immediately
after the comment. The double braces enclose a matching part of the
message. Use a distinctive part of the diagnostic to test the intended
rule without depending on unrelated wording.

Why is the successor an operation rather than a labeled block? Structured
control flow also transfers values along edges. When the arm finishes,
the yield supplies an input to the continuation of the enclosing
conditional. The parent promises a single `i32` result. The first
arm honors that promise. The second carries a one-bit flag.

## Repair the meaning as well as the type

Suppose a disabled operation should produce zero. One valid repair is
to construct an integer zero in the second arm.

```mlir
func.func @maybe_value(%take: i1, %x: i32) -> i32 {
  %r = scf.if %take -> (i32) {
    scf.yield %x : i32
  } else {
    %zero = arith.constant 0 : i32
    scf.yield %zero : i32
  }
  return %r : i32
}
```

Yielding `%x` in both arms would also satisfy the type checker. On
input `false, 17` that version returns 17. The requirement says zero.
A negative diagnostic test protects a structural rule. A behavioral
test protects the user's intended computation. Keep both when a bug
can arise in either place.

Likewise, a dynamic `memref.load` can have a correct index type and
rank while reading outside the buffer on some calls. Verification
checks what a well-formed instance must satisfy, given the available
information. Runtime preconditions can still require a proof, a guard
or a guarantee from the caller.

## Which check is failing?

Several pieces of the compiler participate in accepting a file.
They see different information, so the fastest way to diagnose a
failure depends on the evidence.

| Symptom | First thing to inspect | Why |
|---|---|---|
| Missing comma or unexpected keyword | Custom assembly or generic syntax | The parser may never have built an operation. |
| Operand expected to have a different type than a prior use | Original definition and type inferred by the parser | Resolving a name imposes a type requirement. |
| Wrong argument count on one branch | That successor's argument list and its incoming edge | A branch has a distinct mapping for each successor. |
| Operand does not dominate its use | A path to the use that bypasses the definition | Name resolution alone does not make the value available. |
| A verified operation failed to legalize | The [conversion target](legality.md) and patterns | A later stage has its own requirements for the output. |

Try the malformed [addition in Trait](trait.md) in generic form.
Because operand and result types are explicit, the operation can be
built before a relationship check rejects it. Changing a compact
spelling can instead trigger an earlier parser error. Two messages
can reflect the same modeling mistake at different stages.

## How a dialect author divides the checks

MLIR verifies an operation in stages so a later check can rely on
basic structure. This matters when a malformed input could otherwise
make a verifier index into a missing operand or block.

1. Structural traits establish the required shape. Generated ODS
   invariants then check such things as operand constraints, attribute
   classes and result counts.
2. Traits and interfaces that can check the operation locally run their
   checks. A handwritten `verify()`, enabled by `hasVerifier`, can
   enforce remaining relationships among the operation's own fields.
3. After the nested operations have been verified, checks that depend
   on their contents can run. These include region-aware traits and
   interfaces and a custom `verifyRegions()` enabled by
   `hasRegionVerifier`.

The IR verifier also checks block structure, isolation and value
availability. In [Verifier.cpp](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/IR/Verifier.cpp#L89)
the dominance walk follows structural verification so a malformed
control-flow graph cannot break construction of the dominance analysis.
The [ODS verification order](https://mlir.llvm.org/docs/DefiningDialects/Operations/#verification-ordering)
gives the precise ordering for operation authors.

For a concrete example, search the [SCF lookup](../scf.md#operation-index)
for `scf.for verifyRegions`. A loop with one initial value and
**no results** fails [`ForOp::verify`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SCF/IR/SCF.cpp#L354).
You can spot the discrepancy just by counting. A loop with one
`i32` initial value, one `i32` result and an `i64` carried block
argument passes that count check. [`ForOp::verifyRegions`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SCF/IR/SCF.cpp#L373)
compares the body argument's type to the result's type. Both
checks matter. An earlier parser or interface check can also
catch a particular mismatch before the custom method runs.

Imagine a custom image operation with a signed axis number and a
ranked tensor operand. After ODS has established the operand class, a
handwritten check can report the actual value and allowed range. This
example assumes zero-based, nonnegative axes and an accessor returning
a signed integer.

```cpp
mlir::LogicalResult SliceOp::verify() {
  int64_t rank = getInput().getType().getRank();
  int64_t axis = getAxis();
  if (axis < 0 || axis >= rank)
    return emitOpError() << "axis " << axis
                         << " outside [0, " << rank << ")";
  return mlir::success();
}
```

If the dialect allowed unranked tensors, this check would have to
handle an unknown rank before asking for it. If it allowed negative
axis numbers as shorthand, it would need a different valid interval.
Verification reflects the operation's actual semantics.

## Verify the setting, not the pixel

The [picture lab](dialect.md#build-the-picture-dialect) has a
single rule for the upper limit: it must be between zero and
255, inclusive. This is easy to confuse with a constraint on
the value being clipped. The whole purpose of the operation is
to handle values *outside* that interval.

| Input | Limit | Decision |
|---:|---:|---|
| -1 | 100 | Valid. The result is zero. |
| 100 | -1 | Invalid. The interval would be empty. |
| 256 | 255 | Valid. The result is 255. |
| 255 | 256 | Invalid. This display cannot represent the limit. |

Only the limit is known at every call site during verification.
The input might be a function argument. The handwritten check
doesn't need to inspect its defining operation.

```cpp
LogicalResult ClipOp::verify() {
  int64_t limit = getSignedLimit();
  if (limit < 0 || limit > 255)
    return emitOpError("expected limit in [0, 255], got ") << limit;
  return success();
}
```

The generated `getLimit()` returns an unsigned C++ integer here.
The [extra method](../../examples/picture/PictureOps.td) reads
the signed value of the integer attribute instead. Both would
let us reject the bits for -1, but reporting 4294967295 would
hide the connection to what the user actually wrote.

```bash
build/picture/picture-opt examples/picture/invalid.mlir \
  --split-input-file --verify-diagnostics
```

The [three inputs](../../examples/picture/invalid.mlir) separate
two sources of diagnostics. Limits of -1 and 256 parse and
reach `verify()`. The third input has no integer after `to`;
the parser fails before this method gets an operation to check.
Remove `--verify-diagnostics` to read the errors directly.

## Catch the first bad edit

During development, enable `--verify-each` and print IR around the
suspect pass. For an in-memory builder, call `mlir::verify(module)`
once the module is complete and handle a failed `LogicalResult`.
Verifying only a new leaf operation can miss the other end of a changed
edge, a caller, or a use in a sibling block.

When a pipeline fails, reduce it to the shortest prefix that produces
the error. Check the IR immediately before that pass as well. A pass
that finishes with a valid but unsupported operation needs a conversion
fix. A pass that leaves an ill-typed edge needs to repair the edit
it made. [Tooling](tooling.md) shows how to record the intermediate
files. For more examples of deliberately malformed IR, read the
[SCF negative tests](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SCF/invalid.mlir).
