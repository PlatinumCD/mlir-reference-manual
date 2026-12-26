# Source Location and Source Maps

A diagnostic says that a comparison failed to lower. You open the
original program at the reported line and find a maximum, not a
comparison. This can be exactly the right location. A single source
expression may become many operations. A useful compiler helps you
find the expression you can change.

There are two trails to follow. A **location** on the IR connects a
generated operation to its origin. A source reference in this manual
connects the behavior of an operation to the compiler code that
implements it. When you are debugging a rewrite, you often need both.

## Follow one expression through a pass

Use the [maximum example](pass.md) with location printing enabled.

```bash
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --require-no-signed-max --mlir-print-debuginfo --mlir-print-local-scope
```

In the supplied [input](../../examples/maximum/maximum.mlir),
`arith.maxsi` starts on line 9 at column 8. Here are the two new
operations with names shortened.

```mlir
%flag = arith.cmpi sgt, %x, %y : i32 loc("examples/maximum/maximum.mlir":9:8)
%m = arith.select %flag, %x, %y : i32 loc("examples/maximum/maximum.mlir":9:8)
```

Look at [the pattern](../../examples/maximum/manual-opt.cpp). The
comparison receives `op.getLoc()` explicitly. The replacement helper
uses the old operation's location when building the select. Both
operations can therefore point a diagnostic back to the original
maximum. The return still has its own location on line 10.

Run without `--mlir-print-local-scope` and the printer can introduce
aliases such as `#loc4`. Follow them to their definitions. Without
`--mlir-print-debuginfo` you usually will not see the locations in
printed text. Writing that abbreviated text out and parsing it again
can replace the original source coordinates with positions in the
intermediate file. Preserve debug locations in dumps intended for
a second debugging session.

## Give a frontend a useful vocabulary

A frontend reading a different language can set locations directly.
Here is a small example with an imaginary input file. This version
uses ordinary wrapping addition.

```mlir
func.func @brightness_step(%x: i8, %delta: i8) -> i8 {
  %sum = arith.addi %x, %delta : i8 loc("brightness"("image.toy":12:9))
  return %sum : i8 loc("image.toy":12:3)
}
```

The named location carries the name of the source expression and
a child location in `image.toy`. A frontend can attach a source
range when one point would be misleading. Select a location that
answers the most useful question for the person reading the error.

| Form | What it retains | A situation where it helps |
|---|---|---|
| `loc("image.toy":12:9)` | A file, line and column | A malformed source expression. |
| `loc("image.toy":12:9 to 12:19)` | A source span | A diagnostic about a compound expression. |
| `loc("brightness"("image.toy":12:9))` | A name and an underlying location | An imported model node with a meaningful name. |
| `loc(callsite("scale" at "image.toy":21:4))` | A callee location and the calling context | Code inlined from a helper used at several sites. |
| `loc(fused["image.toy":12:9, "image.toy":18:5])` | Multiple contributing locations | Two source calculations merged into one. |
| `loc(?)` | No known origin | Truly synthetic work with no honest source position. |

A fused location with two entries is a record of provenance, not
a statement that the first instruction executes before the second.
A call-site location carries a nesting relationship, which is often
more helpful for inlined code than a flat list. An opaque location
can carry additional compiler-side information with a fallback for
printing. Do not depend on a process-local pointer surviving a text
round trip.

The [builtin location definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/BuiltinLocationAttributes.td)
describe the representations. Locations are also distinct from a
finished **source map** or a debugger's line table. A backend still
has to decide which generated instructions or text offsets to
associate with which origin and how to encode the result. For LLVM
IR, inspect [debug translation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/DebugTranslation.cpp)
as well as the input debug metadata. Printing `loc` is not a promise
of a complete debugger experience.

## Find the source of an operation's behavior

Suppose [the brightness example](operation.md) surprises you.
When can `arith.addui_extended` become an ordinary addition?
Use the printed operation name to find the definition, then follow
the generated C++ name.

From an LLVM project checkout, start with these searches.

```bash
rg -n '"addui_extended"' mlir/include/mlir/Dialect/Arith
rg -n 'AddUIExtendedOp::|AddUIExtendedToAddI' mlir/lib/Dialect/Arith
rg -n 'addui_extended' mlir/test/Dialect/Arith
```

1. [ArithOps.td](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)
   gives the result order, type constraints and assembly format.
   Start here to learn what the operation promises.
2. [ArithOps.cpp](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithOps.cpp)
   contains the folder and registers the pattern that can replace the
   extended addition when the carry is unused. Follow the pattern
   name into the rewrite definition to check its guard.
3. [Canonicalization tests](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Arith/canonicalize.mlir)
   show concrete IR and the expected output. Compare the users of the
   second result with those in `brightness.mlir`. Our select uses
   the carry, so an ordinary add would lose essential information.

A declarative definition may inherit a trait or use generated
accessors. A search through only handwritten C++ misses those
relationships. For a pass name, search the exact command-line
spelling in the pass definitions, then find its implementation and
a test with a `RUN:` line. A similarly named helper function might
not be a registered pass at all.

## Revisions used in this manual

These are the upstream default branch revisions retrieved on
**December 26, 2026**. Each short revision links to the full
source tree. The MLIR-DaCe branch still points to its October
2023 commit. Changes after this snapshot are not implied. These projects
use their own LLVM dependencies. The table is **not** a set of
versions intended to build together.

| Project | Repository | Source revision |
|---|---|---|
| LLVM / MLIR | [`llvm/llvm-project`](https://github.com/llvm/llvm-project) | [`b45104688ad7`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4) |
| ONNX-MLIR | [`onnx/onnx-mlir`](https://github.com/onnx/onnx-mlir) | [`20907382691e`](https://github.com/onnx/onnx-mlir/tree/20907382691e30fd0f672774302952c8234e94e5) |
| torch-mlir | [`llvm/torch-mlir`](https://github.com/llvm/torch-mlir) | [`31c2d8c91f22`](https://github.com/llvm/torch-mlir/tree/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1) |
| StableHLO | [`openxla/stablehlo`](https://github.com/openxla/stablehlo) | [`ca898598a8bb`](https://github.com/openxla/stablehlo/tree/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3) |
| IREE | [`iree-org/iree`](https://github.com/iree-org/iree) | [`48232067cb37`](https://github.com/iree-org/iree/tree/48232067cb37163aca47eb285d7e26e92e24de44) |
| CIRCT | [`llvm/circt`](https://github.com/llvm/circt) | [`3112d2c48d56`](https://github.com/llvm/circt/tree/3112d2c48d5603a6e7d111d9cc506ed15a11606a) |
| Intel IMEX | [`intel/mlir-extensions`](https://github.com/intel/mlir-extensions) | [`5ffe22e0705c`](https://github.com/intel/mlir-extensions/tree/5ffe22e0705cea0024c6040395df276b25c3f60e) |
| MLIR-DaCe | [`spcl/mlir-dace`](https://github.com/spcl/mlir-dace) | [`c33a8975b929`](https://github.com/spcl/mlir-dace/tree/c33a8975b9291cec72a95fb062d96ee6d0a9980d) |

The LLVM source here is from the 24 development series. The
operation lookup is generated from definitions at these revisions.
Output examples are observations from specific tool builds, not
promises about the names, exact pass order or formatting in another
build. For a difference in your checkout, compare
`git rev-parse HEAD` with the appropriate revision and check the
tool's own help. A project-specific dialect may need that project's
driver even if its text looks just like an upstream example.

As you enter the [builtin chapter](../builtin.md), use the same two
questions. Where did this particular operation come from? Where is
its behavior specified? They lead to different files and solve
different kinds of problems.
