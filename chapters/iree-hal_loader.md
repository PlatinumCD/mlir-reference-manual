# IREE `hal_loader` Dialect

Suppose an application can call a kernel synchronously on the local
machine, but the kernel arrives as a separate blob of executable bytes.
A plain function call is not enough. Something has to recognize the
format, load those bytes, find the named entry point and pass the right
buffer ranges to it. IREE makes those steps visible in `hal_loader`.

**Dynamic** here refers to bringing executable code into use, not to a
tensor's dimensions or an asynchronous device queue. A fully static
`2x3` tensor is enough to see all the steps. This is the alternative
to the local function wrapper in [HAL Inline](iree-hal_inline.md).

## Two ways to call the same kernel

Compile [channel-bias.mlir](../examples/ecosystem/channel-bias.mlir)
twice from the manual root. Keep both files; generated identifiers can
change between builds, so compare the operations and their operands.

```bash
src=examples/ecosystem/channel-bias.mlir
iree-compile "$src" --iree-execution-model=inline-static \
  --iree-hal-target-backends=vmvx-inline --compile-to=hal -o static.mlir
iree-compile "$src" --iree-execution-model=inline-dynamic \
  --iree-hal-target-backends=vmvx --compile-to=hal -o dynamic.mlir
grep -E 'hal_loader\.|util.call|util.global.(store|load)' static.mlir dynamic.mlir
```

| Place to look | Static version | Dynamic version |
|---|---|---|
| Kernel representation | Local wrapper function | Serialized VMVX bytecode |
| Before an invocation | Directly named function is available | Initializer queries the format, loads the executable and caches a handle |
| Inside `@bias` | `util.call` to the wrapper | Load cached handle, resolve function, dispatch |
| Output boundary | Create the `2x3` buffer view | Create the same `2x3` buffer view |

Both paths use `hal_inline` to get at local storage. Only the second
needs `hal_loader`. The difference is in **how to reach the code**, not
the mathematical definition of the addition.

## Read the dynamic dump in execution order

Start at `util.initializer`. Skip the long literal containing the binary;
you are interested in its users. The query asks whether the runtime
supports `"vmvx-bytecode-fb"`. A successful query allows an attempt to load
the data. A successful load gives a `!hal.executable`, which the initializer
stores in a private global. The unsupported path reports that none of the
module's executable binaries is supported. Reading the body of `@bias`
alone would miss this possible failure before the first call.

Now follow the global load inside `@bias`. The lookup uses the handle
and an export reference to obtain a function ID. The ID is a token for
that loaded executable. It is neither a memory address you should
dereference nor a stable number you can copy from a different build.

The dispatch has a `[1, 1, 1]` grid and three buffer bindings in this
example. Their byte lengths are 24, 12 and 24: six input floats, three
bias floats and six output floats. One workgroup handles the tile; the
grid is **not** the output shape. The second binding is shorter because
the kernel reuses each bias value for two rows. A mismatch in that
binding cannot be diagnosed by inspecting the workgroup counts alone.

## Types and attributes

`hal_loader` does not define its own custom types in this revision. It borrows types from IREE HAL and Util dialects.

The most important borrowed type is `!hal.executable`, represented in TableGen as `HAL_Executable`. It is the runtime executable handle produced by `hal_loader.executable.load`, cached by materialization, and consumed by function lookup and dispatch.

`hal_loader.executable.lookup.function` returns a `HAL_FunctionId`, which is an alias for `i64`. This is an opaque runtime function id. It is meaningful only for the executable it was looked up from.

Workgroup dimensions use `HAL_Dim`, an alias for index. Binding offsets and lengths use `HAL_DeviceSize`, also index-shaped in this IR. Executable binary data and dispatch binding buffers use `!util.buffer`.

String attributes are important. Executable formats are string attributes, and export references are symbol references. The compiler preserves symbol references long enough to resolve ordinals or names, even though later executable serialization may remove the original export declarations.

## Operation reference

::: {.op-index dialect="hal_loader"}
:::

The six operations have three roles: discovering executables, resolving names and launching work.

### Executable Query and Load

```text
hal_loader.executable.query_support
hal_loader.executable.load
```

`hal_loader.executable.query_support` asks the runtime whether a particular executable format is supported. It returns an `i1`. A true result means the loader supports that format, not that every binary using that format is guaranteed to load successfully.

`hal_loader.executable.load` creates, loads, and dynamically links an executable. It takes a format string, a `!util.buffer` containing executable data, and optional `i32` specialization constants. It returns `!hal.executable`.

These two operations usually appear in initializer code created by the materialization pass. The initializer tries available executable binaries, queries support for each format, loads a supported binary, and stores the result in a global.

### Executable Lookup

```text
hal_loader.executable.lookup
hal_loader.executable.export.ordinal
hal_loader.executable.lookup.function
```

`hal_loader.executable.lookup` is a pseudo-operation used during conversion as a placeholder for a globally cached executable. It references a `hal.executable` symbol and returns `!hal.executable`. After executable materialization, this lookup is replaced by a load from the generated executable global.

`hal_loader.executable.export.ordinal` resolves an executable export symbol reference to an index value once export ordinals have been assigned. The `iree-hal-loader-resolve-export-ordinals` pass replaces it with an `arith.constant` index.

`hal_loader.executable.lookup.function` maps an executable export name to a runtime function id. It takes an executable handle and an entry-point symbol reference, and returns an opaque `i64` function id. During VM lowering, this becomes a call to the `hal_loader.executable.lookup.function` runtime import.

### Executable Dispatch

```text
hal_loader.executable.dispatch
```

`hal_loader.executable.dispatch` performs the inline executable dispatch. It takes:

- an executable handle,
- a function id,
- three workgroup counts,
- optional `i32` push constants,
- binding buffers,
- binding offsets,
- binding lengths.

The operation verifies that the number of binding buffers, offsets, and lengths match. It also has a canonicalization pattern that folds `util.buffer.subspan` into the dispatch binding by replacing the subspan buffer with its source buffer and adding the subspan offset to the binding offset.

During VM lowering, this operation becomes a variadic call to the `hal_loader.executable.dispatch` runtime import. The variadic call packs constants and bindings in the import format expected by the runtime module.

### Complete Op List

For reference, the exact `hal_loader` operation names in this revision are:

```text
hal_loader.executable.dispatch, hal_loader.executable.export.ordinal, hal_loader.executable.load, hal_loader.executable.lookup, hal_loader.executable.lookup.function, hal_loader.executable.query_support
```

## Transformations and conversions

Three passes handle different parts of this boundary.

`iree-hal-loader-conversion` converts selected input dialect operations to the inline HAL and HAL Loader dialects. The conversion pass allows common MLIR dialects such as `func`, `scf`, `arith`, and `affine` to remain legal, converts stream operations mostly to `hal_inline`, and overrides executable-related stream dispatch handling with `hal_loader` patterns. A stream dispatch becomes an executable lookup, a function lookup, and a `hal_loader.executable.dispatch`. Full `hal` operations are converted into inline HAL where applicable.

`iree-hal-loader-materialize-executables` materializes executable globals and loader code. It walks `hal.executable` operations, creates a private `!hal.executable` global for each one, builds a Util initializer, and emits a chain of query/load blocks. Each executable binary gets a query block using `hal_loader.executable.query_support` and a load block using `hal_loader.executable.load`. If no binary format is supported, the initializer reports an unavailable status. Existing `hal_loader.executable.lookup` operations are then replaced with loads from the generated globals.

`iree-hal-loader-resolve-export-ordinals` resolves `hal_loader.executable.export.ordinal` operations. It finds the referenced `hal.executable.export`, reads its assigned ordinal attribute, replaces the pseudo-op with an `arith.constant` index, and erases the lookup operation.

The conversion from `hal_loader` to VM is registered as a dialect conversion interface on the dialect itself. That interface parses and inserts the embedded `hal_loader.imports.mlir` module, marks the `hal_loader` dialect illegal for VM conversion, and populates patterns that lower loader ops to VM calls.

At the VM boundary:

- `hal_loader.executable.query_support` calls `hal_loader.executable.query_support`.
- `hal_loader.executable.load` calls `hal_loader.executable.load` with a rodata format string, executable data buffer, and packed constants buffer.
- `hal_loader.executable.lookup.function` calls `hal_loader.executable.lookup.function` with the executable handle and a rodata function name.
- `hal_loader.executable.dispatch` calls `hal_loader.executable.dispatch` as a variadic VM call carrying executable, function id, workgroup counts, constants, and binding tuples.

The registered `iree-hal-inline-dynamic-transformation-pipeline` coordinates the dynamic inline model. The driver selects this pipeline from `--iree-execution-model=inline-dynamic`.

## Distinguish loading from dispatch

Change the dynamic command to `--compile-to=vm`. Find the calls, not
just the import declarations:

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-execution-model=inline-dynamic --iree-hal-target-backends=vmvx \
  --compile-to=vm | grep 'vm.call.*@hal_loader'
```

The dispatch is `vm.call.variadic`. Here the list of push constants is
empty and the list of bindings has three tuples. The fixed arguments
still include the handle, function ID and three workgroup counts. This
is why changing the number of bindings does not require defining a new
dispatch operation for every possible arity.

For a second target, use `--iree-hal-target-backends=llvm-cpu
--iree-llvmcpu-target-cpu=host` with the dynamic model. On the AArch64
machine used here the query became `"embedded-elf-arm_64"`. The format
can differ on your host. The three binding lengths do not change.
Using `vmvx-inline` for this dynamic path fails to serialize an executable:
that backend provides inline IR, not the binary the loader needs.

When the module does not start, check runtime support for the requested
format and whether loading succeeded. When a named kernel cannot be
found, follow the export used by the function lookup. When the kernel
runs but computes a wrong answer, compare the binding order, offsets,
lengths and grid to the compiled entry point. These are three distinct
places to debug, even if all you see at the application boundary is
a failed invocation.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Loader/IR/HALLoaderOps.td)
- [Initializer, format checks and cached globals](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Loader/Transforms/MaterializeExecutables.cpp)
- [Expected load and fallback paths](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Loader/Transforms/test/materialize_executables.mlir)
- [Folding subspan offsets into binding ranges](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Loader/IR/test/dispatch_folding.mlir)
- [VM calls and binding tuples](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Loader/Conversion/HALLoaderToVM/test/executable_ops.mlir)
