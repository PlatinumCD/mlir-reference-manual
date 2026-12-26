# Pass

Imagine a small target that can compare two signed 32-bit integers
and choose between them, but lacks a signed maximum instruction. Our
frontend produces this function.

```mlir
func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}
```

We want to express the maximum with a comparison and a select. We
also need to decide *where* this rule runs, *which* operations it may
touch and *what happens* when it sees a width we haven't implemented.
A rewrite pattern describes the local change. A **pass** sets up that
work for the compiler's pass manager.

This chapter starts a small compiler project you can run throughout
the following chapters. It contains two passes using one rule. Seeing
the same input succeed under one pass and fail under the other makes
the reasons for having a pass manager much easier to see.

## Build the example driver

The example uses a C++17 compiler, CMake, an LLVM and MLIR development
build with headers and libraries, and `FileCheck` for the tests. The
code accompanies this manual in `examples/maximum/`. It targets the
[LLVM revision used here](source-map.md) and uses the generated
`Op::create` builder style. A binary-only installation of `mlir-opt`
may lack the development libraries.

The complete project contains [manual-opt.cpp](../../examples/maximum/manual-opt.cpp),
[CMakeLists.txt](../../examples/maximum/CMakeLists.txt), test inputs
[maximum.mlir](../../examples/maximum/maximum.mlir) and
[narrow.mlir](../../examples/maximum/narrow.mlir), an
[executable example](../../examples/maximum/run.mlir) and a
[test script](../../examples/maximum/test.sh). From the manual's source
root, set `LLVM_BUILD` to your LLVM build directory, the one containing
`bin/mlir-opt` and `lib/cmake/mlir`. Use a separate output directory
for the example.

```bash
cmake -S examples/maximum -B build/maximum \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm"
cmake --build build/maximum
PATH="$LLVM_BUILD/bin:$PATH" bash examples/maximum/test.sh build/maximum/manual-opt
```

A successful test run is quiet. If CMake cannot locate `MLIRConfig.cmake`,
check the actual location inside your development build. If `FileCheck`
is missing, you can still run the commands below and inspect the output
directly. All the essential intermediate results are printed in this
section of the book.

## Run one pass on two functions

The first input contains the signed function above and a second one
using `arith.maxui`. Try the following invocation.

```bash
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --pass-pipeline='builtin.module(func.func(expand-signed-max))' \
  --verify-each
```

Read the nesting from the outside in. The pass manager starts at the
module. It finds immediate `func.func` operations and runs the nested
pipeline on each of them. `expand-signed-max` looks inside one function
at a time. With names restored, the first body now contains these lines.

```mlir
%larger = arith.cmpi sgt, %x, %y : i32
%m = arith.select %larger, %x, %y : i32
return %m : i32
```

For -2 and 3 the signed comparison is false and the select returns 3.
An unsigned comparison would treat the bit pattern for -2 as a large
positive number. The second function in the file retains `arith.maxui`
because it asks that different question. A pass can run successfully
on a function without rewriting anything.

## Read the pass from the outside in

The driver contains a small C++ class. These are the essential pieces
of its execution method, inside a pass derived from
`OperationPass<func::FuncOp>`.

```cpp
void runOnOperation() override {
  RewritePatternSet patterns(&getContext());
  patterns.add<ExpandMax>(&getContext());
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    signalPassFailure();
}
```

`getOperation()` is the current function. On a different invocation it
can be a different function. `getContext()` supplies the context owning
the IR. The pattern set holds the rules for this application. The greedy
driver handles traversal, rewrites and local simplifications, including
folding opportunities. If the driver reports failure to converge, the
pass propagates the failure. Reaching a fixed point says that the
driver has finished its work under these rules. It makes no claim that
all signed maxima have disappeared.

`PassWrapper` supplies common pass machinery. `getArgument()` supplies
the command-line name. `PassRegistration<ExpandPass>` makes the driver
aware of that name. The separate `DialectRegistry` makes the input
operations available to the parser. A pass declares dialects it may need
to construct through `getDependentDialects` so the framework can load
them before parallel processing. In this example the dependent dialect
is `arith`. Registering a pass in this driver does not add it to another
executable such as upstream `mlir-opt`.

## Scope determines which changes are safe

A function pass can inspect and change operations inside the current
function. It can inspect ancestor state and may update attributes on its
own anchor. It must leave sibling functions alone, even for a convenient
read of their bodies. Other threads may be processing them. If you want
to introduce a new helper in the parent module and edit every caller,
give that work to a module pass that owns the relevant definitions.

This also explains why an ordinary `scf.for` cannot simply anchor a
nested pass manager. A pass-manager anchor has to be a registered,
isolated operation. A loop body can capture arbitrary values from the
function. A pass over the containing function can find the loop using
a walk or a loop-specific pattern and work safely within that scope.

Keep temporary state local to each invocation. The pass manager can
copy pass objects and need not visit sibling functions in a stable
order. A mutable counter shared across invocations is a poor way to
coordinate a program-wide rename. An [analysis](analysis.md) at an
appropriate scope or an explicit module pass gives the information a
clear owner.

## When a miss becomes a failure

Run the driver twice on the narrower input.

```bash
build/maximum/manual-opt examples/maximum/narrow.mlir \
  --pass-pipeline='builtin.module(func.func(expand-signed-max))'
build/maximum/manual-opt examples/maximum/narrow.mlir --require-no-signed-max
```

The first command succeeds and retains the `i16` maximum. The rule
declines to match that width. The second command reports that it failed
to legalize `arith.maxsi`. It requires the operation to disappear, and
no rule covers this instance. Both outcomes are deliberate. An optional
optimization and a mandatory conversion make different promises.

A pass that signals failure stops the pipeline. It need not restore
the entire original program. If an operation is unsupported, emit a
useful diagnostic close to it and propagate the failure. Continuing to
process a partly transformed program can hide the original problem.

The [pattern chapter](rewrite-pattern.md) explains how `ExpandMax`
establishes its preconditions. [Dialect Conversion](dialect-conversion.md)
explains the second driver. For the exact restrictions on passes see
[Pass Management](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/PassManagement.md).
