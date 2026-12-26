# Dialect

Two compilers agree to exchange a program. The producer calls an
operation `picture.clip`. The receiving tool can see that the operation
takes an integer and produces an integer. Can it safely replace the
result with the input when the input is 128?

It depends. The producer might clip to the range 0 through 255, to a
signed byte, or to a display-specific maximum. It might also count how
many pixels it clips. The type signature cannot tell us. The missing
agreement is what the operation **means**. A dialect gives that
agreement a name and a place to live in the compiler.

## What a namespace buys you

A dialect is a collection of related IR definitions registered with an
MLIR context. It can introduce operations, types, attributes and shared
behavior. The name before the first dot in `arith.addui_extended` identifies
the dialect that defines the operation. Other dots can be part of the
mnemonic. In `gpu.thread_id`, for instance, `gpu` owns the rules for
interpreting the thread dimension.

Return to the [brightness example](operation.md). The addition belongs
to `arith`. The containing function belongs to `func`. The `i8` type comes
from `builtin`. The arithmetic operation can return a value directly to
the function because both use the same SSA machinery and agree on the
type. No communication pass is needed simply because two namespaces
appear next to each other.

A dialect need not own everything it uses. The
[`tensor` dialect](../tensor.md) defines ways to manipulate tensors, while
the ordinary ranked tensor type is built in. A compiler can add a new
operation that consumes that type without inventing another representation
for every existing tensor.

## An experiment with a missing dialect

For this experiment `picture` is an invented dialect. Put the following
program in `clip.mlir`. The quoted operation uses generic assembly so
that we can describe its structure without any custom syntax.

```text
func.func @clip(%x: i32) -> i32 {
  %v = "picture.clip"(%x) : (i32) -> i32
  return %v : i32
}
```

First run `mlir-opt clip.mlir`. In a normal upstream build the parser
reports an unregistered dialect. Now try this inspection command.

```bash
mlir-opt clip.mlir --allow-unregistered-dialect --canonicalize
```

The parser can reconstruct the operand, result and type lists. The
canonicalizer leaves the operation in the function. Admitting the syntax
has supplied no clipping rule, no fold hook and no evidence that an
unused instance could be erased. Even a constant input would leave the
tool without enough information to compute the result.

Try changing the quoted name to `"arith.clip"` and run the second
command again. The build used here reports that `arith` does not allow
unknown operations. Now the namespace is known, and its owner has rules
about which operations are admitted. A misspelled operation in a
registered dialect and a missing dialect are different problems. The
diagnostic tells you which problem to investigate.

For a real file, use `mlir-opt --show-dialects` to check the tool. A
StableHLO model requires a driver with StableHLO registered, for
example. Enabling unknown dialects can help inspect a generic dump.
It cannot supply the custom parser for a line written in the project's
short syntax or make a lowering correct.

## From a C++ library to an operation in memory

In a small tool, these lines make the relationship explicit. The snippet
assumes the relevant dialect headers and libraries are available.

```cpp
mlir::DialectRegistry registry;
registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect>();
mlir::MLIRContext context(registry);
auto *arithmetic = context.getOrLoadDialect<mlir::arith::ArithDialect>();
```

The registry records how to construct a dialect. The context owns a
loaded instance and the shared storage for types and attributes. The
parser can request a registered dialect when it encounters its namespace.
The last line explicitly loads one for code that wants to use it now.
A second context has its own loaded instances. Keep IR and its context
alive together.

A pass that creates operations from a dialect should declare that dependency
in `getDependentDialects` or its TableGen pass definition. Imagine a pass
that replaces `picture.clip` with integer comparisons and selects. On
one test the input already contains arithmetic constants, so parsing it
loads `arith`. On another it contains only arguments and a clip. Relying
on the first test to load a dependency makes the second test fragile,
especially when the pass manager prepares parallel work.

Three registrations solve different problems. The tool must link and
register the dialect for parsing. A pass needs registration to appear by
name on a command line. An external interface model may need a dialect
extension for an analysis to see its implementation. If a file parses
but bufferization reports an unknown operation, inspect the interface
registration before changing the source text.

## Design a definition around a decision

Suppose we specify clipping as taking a signed `i32` input, returning
an `i32` in the interval [0, 255] and having no side effects. We can
already implement those rules with upstream operations.

```mlir
func.func @clip_byte_range(%x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %limit = arith.constant 255 : i32
  %above_zero = arith.maxsi %x, %zero : i32
  %bounded = arith.minsi %above_zero, %limit : i32
  return %bounded : i32
}
```

Trace -3 through the signed maximum. It becomes zero. Trace 270 through
the minimum. It becomes 255. If we used an unsigned maximum and minimum,
the bit pattern for -3 would be interpreted as a huge positive integer
and produce 255. These two programs accept the same types. Your choice
of lowering encodes a fact about the source language.

When is a new operation worth defining? A display compiler might want to
fuse a sequence of clips into a hardware instruction, preserve a precise
rounding policy, or diagnose unsupported ranges at import. Keeping those
decisions visible can justify a domain operation. If every consumer
immediately needs the two comparisons above, emitting the existing
operations makes all the current arithmetic analysis and lowering
available from the start.

## Build the picture dialect

The opening question was deliberately underspecified. We can
now settle it with a small implementation. The operation clamps a
**signed** `i32` to the interval from zero to a constant limit.
The limit must fit in an unsigned byte and defaults to 255.
The result still has type `i32`. An input of 128 is unchanged at
the default limit and becomes 100 at a limit of 100. Neither
operation counts pixels or touches memory.

The code is an optional lab. It defines a teaching dialect, not
an addition to the upstream registry. Use a development build at
the [LLVM revision for this book](source-map.md), CMake 3.31 or newer,
and a C++17 compiler. You need `mlir-tblgen`, `mlir-opt`,
`mlir-runner` and `FileCheck` from that build. Set `LLVM_BUILD` to
the directory that contains `bin/` and `lib/cmake/`. From the manual
root:

```bash
cmake -S examples/picture -B build/picture \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm"
cmake --build build/picture
build/picture/picture-opt examples/picture/clip.mlir
```

Locate the first function in the output. Here are its original
names from [clip.mlir](../../examples/picture/clip.mlir):

```mlir
func.func @two_outputs(%x: i32) -> (i32, i32) {
  %full = picture.clip %x : i32
  %preview = picture.clip %full to 100 : i32
  return %full, %preview : i32, i32
}
```

The first clip describes the full display; the second describes
a dimmer preview of the same image. Trace four values before
looking at an optimization.

| Input | Full | Preview | Difference |
|---:|---:|---:|---:|
| -3 | 0 | 0 | 0 |
| 80 | 80 | 80 | 0 |
| 200 | 200 | 100 | 100 |
| 270 | 255 | 100 | 155 |

Only the last two cases would catch an implementation that
always returned the preview twice. `@main` uses 200. That test
distinguishes the outputs without also depending on the high
clamp at 255.

### Find the three pieces that made the command work

1. [PictureOps.td](../../examples/picture/PictureOps.td) gives the
   namespace and the `clip` mnemonic. The input and result are
   constrained to `i32`. The `limit` is an attribute, not an extra
   wire carrying a pixel. The record declares a syntax, a verifier,
   a fold hook and a canonicalization method.
2. [CMakeLists.txt](../../examples/picture/CMakeLists.txt) runs
   TableGen. In `build/picture/PictureOps.h.inc` find `ClipOp`,
   `getInput()` and `getLimitAttr()`. In `PictureOps.cpp.inc` find
   `ClipOp::parse` and `ClipOp::print`. These are real C++ methods,
   generated from the definition. Edit the definition, not the
   generated files.
3. [picture-opt.cpp](../../examples/picture/picture-opt.cpp)
   supplies the handwritten behavior and registers the dialect with
   a small driver. The generated dialect constructor registers the
   operation because the definition opts into default operation
   registration. It also loads `arith`, which the dialect uses to
   materialize constants. Registering `--lower-picture` separately
   makes the conversion available by name. It does not cause that
   conversion to run automatically.

Try the original quoted `"picture.clip"` file with `picture-opt`.
The missing limit takes the default. The tool can now print the
short syntax without `--allow-unregistered-dialect`. Conversely,
upstream `mlir-opt` still cannot parse the short spelling. Building
a new executable did not change the registry of an existing one.

### Run the whole experiment

```bash
PATH="$LLVM_BUILD/bin:$PATH" bash examples/picture/test.sh build/picture/picture-opt
```

[The script](../../examples/picture/test.sh) checks the
[deliberately invalid inputs](../../examples/picture/invalid.mlir),
a round trip and the structure of the rewritten program. It then
executes the program twice. Both lines should end in 100.
One route lowers immediately. The other simplifies before lowering.
The point of the second route is to check whether the optimizer
changed a behavior that matters to a caller.

For a first reading, follow a single question through the files:
how does the compiler know what `to 100` means? See
[the format](custom-assembly-syntax.md#how-to-read-an-optional-limit),
[the range check](verification.md#verify-the-setting-not-the-pixel),
[the constant case](folding.md#follow-a-pixel-from-input-to-attribute),
[the shared result](canonicalization.md#simplify-a-chain-without-changing-its-other-user)
and [the lowering](dialect-conversion.md#remove-the-last-picture-operation).

For a larger project layout, compare the
[standalone dialect declaration](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/examples/standalone/include/Standalone/StandaloneDialect.td)
and its [operation definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/examples/standalone/include/Standalone/StandaloneOps.td)
with the [registry](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/DialectRegistry.h).
Then follow the value returned by `arith.minsi` into the [next chapter](value.md).
The [ecosystem guide](../external-ecosystem.md) shows the same division
of responsibilities across independently built compiler projects.
