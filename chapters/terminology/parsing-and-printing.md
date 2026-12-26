# Parsing and Printing

You send a colleague a small failing program. They run it through
`mlir-opt` without asking for a transformation and return a file with
new names, an extra pair of braces and a shorter spelling of the return.
Has the optimizer already changed the computation?

To answer that question, separate the program's representation on disk
from the objects the compiler holds in memory. **Parsing** constructs
those objects from a representation. **Printing** chooses a representation
for the objects. Both operations can change what you see without changing
the computation.

## Establish a baseline before running a pass

Use this function as `add.mlir`. The `overflow<nsw>` flag promises that
the signed addition will not wrap. Keep an eye on that promise throughout
the experiment.

```mlir
func.func @add_one(%input: i32) -> i32 {
  %one = arith.constant 1 : i32
  %value = arith.addi %input, %one overflow<nsw> : i32
  return %value : i32
}
```

First print it twice using different formats.

```bash
mlir-opt add.mlir
mlir-opt add.mlir --mlir-print-op-generic
```

The first invocation usually supplies an implicit module and renames
the argument `%arg0`. The printer may name the constant `%c1_i32` and
the sum `%0`. The second produces the following structure, with the
longest lines wrapped for reading.

```mlir
"builtin.module"() ({
  "func.func"() <{function_type = (i32) -> i32, sym_name = "add_one"}> ({
  ^bb0(%arg0: i32):
    %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
    %1 = "arith.addi"(%arg0, %0) <{overflowFlags = #arith.overflow<nsw>}>
         : (i32, i32) -> i32
    "func.return"(%1) : (i32) -> ()
  }) : () -> ()
}) : () -> ()
```

Find three connections. The value defined by the constant is operand
one of the addition. The return uses the result of the addition. The
`nsw` flag still belongs to the addition. Those facts survive all the
renaming. In particular, `%0` may refer to a different definition in
each printout. Matching the text of two names across files can be
misleading.

One easily missed detail is the last `() -> ()` on `"func.func"`.
Defining a function consumes and produces no SSA values at the point
of definition. Its *callable signature*, `(i32) -> i32`, lives in the
`function_type` field. Confusing the two signatures makes a valid
function look as though it has no arguments.

## Where a malformed file can fail

Remove the comma between `%input` and `%one`. The parser for the
custom addition expects a separator, so it reports an error at the
next token. At that point there is no complete addition to verify.

Restore the comma and change just the trailing type to `i64`. The
compact format uses that type to resolve both operands. The existing
function argument was declared as `i32`. The parser now reports a
type disagreement and can point to the earlier declaration.

Finally, use the generic form and request an `i64` result with the
original `i32` inputs. This time you can express every field
independently. The [verifier](verification.md) can reject the mismatch
between them. A generic printout is especially helpful for distinguishing
a missing piece of syntax from a broken relationship in the IR.

For an unfamiliar dialect, check registration as well. A custom parser
lives with the dialect. Generic syntax preserves more structure when
inspecting unknown operations, but it cannot supply missing semantics.
See [Dialect](dialect.md) for a controlled experiment.

## Print enough information to locate a bug

The source location on a newly parsed operation usually reflects its
position in the input unless an explicit location says otherwise.
Try these views separately.

```bash
mlir-opt add.mlir --mlir-print-debuginfo
mlir-opt add.mlir --mlir-print-debuginfo --mlir-print-local-scope
```

You may see an alias such as `#loc4` followed by its definition at the
end of the file. Local-scope printing inlines information that would
otherwise use aliases, which can make a fragment easier to share. It
cannot provide the missing definitions of every argument captured from
an enclosing scope. Reproduce a failure with a complete surrounding
function whenever possible.

The printer can also abbreviate large attributes for human inspection.
An elided weights array may leave enough shape information to understand
a dump and too little data to reconstruct the original program. Keep a
lossless copy as the test input. Treat a shortened dump as a view of
that input.

Inside a pass, a small local print can show the operation being changed.

```cpp
mlir::OpPrintingFlags flags;
flags.printGenericOpForm().enableDebugInfo();
op->print(llvm::errs(), flags);
llvm::errs() << "\n";
```

A custom printer can rely on verified invariants. If a pass is halfway
through constructing the operation, use generic printing and finish
the edit before asking the verifier to inspect the enclosing IR.

## Round-trip a file through bytecode

MLIR bytecode stores an IR representation compactly. It is useful when
a compiler moves large modules between tools or when a test needs to
exercise serialization. It is still compiler input. To obtain a runtime
artifact, a separate translation or compilation step is needed.

```bash
mlir-opt add.mlir --verify-roundtrip
mlir-opt add.mlir --emit-bytecode -o add.mlirbc
mlir-opt add.mlirbc --mlir-print-op-generic
```

In the final printout, look for the input width, constant payload,
overflow flag and returned value again. If only the temporary names
differ, the information we set out to protect is intact. If the flag
disappears, a later optimization may be unable to rely on the source's
no-wrap guarantee. A successful round trip also cannot prove the
original source language was translated correctly. You need a separate
test of that translation.

Readers using a project-specific bytecode format should check which
dialect versions the consumer supports. The
[bytecode format](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/BytecodeFormat.md) describes
the common container, and [VHLO](../stablehlo-vhlo.md) shows how one
project manages versioned operation semantics inside a portable artifact.
[Custom Assembly Syntax](custom-assembly-syntax.md) follows the compact
spelling back into its parser and printer.
