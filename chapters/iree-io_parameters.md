# IREE `io_parameters` Dialect

Imagine deploying the same computation with a different set of learned
weights for each customer. If the weights live inside the compiled code,
every change can require producing another binary. Separating the program
from the data lets you keep the compiled operations and supply different
parameter bytes when you load the module.

IREE gives a parameter a **scope** and a **key**. The program asks for a
range of bytes under that name. A runtime provider supplies them, perhaps
from an IREE parameter archive (`.irpa`). The `io_parameters` operations
make those transfers explicit, including which device will use the data
and how the program knows a transfer has completed. A named parameter
in the source and a runtime load are different stages of that process.

## Build once, change the data twice

Use three offsets instead of a large model. In
[offsets.mlir](../examples/ecosystem/offsets.mlir) the initial values
are ordinary constants, so the program is still self-contained.

```mlir
util.global private @offsets = dense<[10.0, 20.0, 30.0]> : tensor<3xf32>

func.func @adjust(%x: tensor<3xf32>) -> tensor<3xf32> {
  %b = util.global.load @offsets : tensor<3xf32>
  %r = arith.addf %x, %b : tensor<3xf32>
  return %r : tensor<3xf32>
}
```

From the manual root, run the export pass. The explicit minimum size
makes even this tiny constant eligible.

```bash
iree-opt examples/ecosystem/offsets.mlir \
  --pass-pipeline='builtin.module(iree-io-export-parameters{path=model=weights.irpa minimum-size=0})' \
  -o external.mlir
iree-dump-parameters --parameters=model=weights.irpa
```

There are now **two** artifacts. In `external.mlir` the initializer is
`#flow.parameter.named<"model"::"offsets">`. In the archive listing,
`offsets` has length 12 because each of the three `f32` values occupies
four bytes. The archive file itself is larger; it includes an index and
layout information. Do not use total file size to infer the tensor shape.

Compile the named version and run it with the exported parameters:

```bash
iree-compile external.mlir --iree-hal-target-backends=vmvx -o weights.vmfb
iree-run-module --device=local-task --module=weights.vmfb --function=adjust \
  --parameters=model=weights.irpa --input='3xf32=1 2 3' \
  --expected_output='3xf32=11 22 33'
```

Now produce a **splat**, an entry that describes one repeated value.
Keep the key, scope and logical length. Do not run the compiler again.

```bash
iree-create-parameters --splat=offsets=3xf32=5 --output=flat.irpa
iree-run-module --device=local-task --module=weights.vmfb --function=adjust \
  --parameters=model=flat.irpa --input='3xf32=1 2 3' \
  --expected_output='3xf32=6 7 8'
```

Both runs check their answers. The second adds 5 to each component.
A splat is useful for testing the wiring without shipping full weights.
It is a poor test for permutations: swapping two identical entries
changes nothing. The first archive is the better test of element order.

## Find the load and the wait

```bash
iree-compile external.mlir --iree-hal-target-backends=vmvx \
  --compile-to=hal | grep -A3 'io_parameters.load'
```

In this build the initializer requests a 12-byte buffer and supplies
a signal fence. The next `hal.fence.await` waits for completion.
Obtaining a buffer handle and being able to read the bytes are distinct
events. An asynchronous load and a synchronous initialization policy
are therefore compatible: the caller waits at a chosen boundary.

Use `load` when the provider should return the storage. Use `gather`
when several named ranges must be placed into an existing buffer. Use
`scatter` for the reverse direction, with a provider and entries that
support writes. For instance, reading two 12-byte bias vectors into
one 24-byte staging buffer calls for destination offsets 0 and 12, not
0 and 3. These are byte ranges, not `f32` indices.

## Operation reference

::: {.op-index dialect="io_parameters"}
:::

Pick the operation by direction of transfer and ownership of the destination.

| Operation | Role |
| --- | --- |
| `io_parameters.load` | Asynchronously reads one or more parameters and returns HAL buffers containing the results. |
| `io_parameters.gather` | Asynchronously gathers one or more parameter spans into a single target HAL buffer. |
| `io_parameters.scatter` | Asynchronously scatters spans from one source HAL buffer into one or more parameters. |

The operation set is small because the dialect is focused. It does not model
general file I/O, general tensors, or arbitrary resource management. It models
parameter access in the form needed by IREE's HAL and VM lowering pipeline.

## `io_parameters.load`

`io_parameters.load` reads one or more parameters from an external parameter
provider and returns one HAL buffer per requested parameter span. It takes a
device, queue affinity, wait fence, signal fence, optional source scope, source
keys, source offsets, memory type requirements, buffer usage requirements, and
result lengths.

This operation is useful when the program wants the runtime to allocate or
produce buffers for parameter data. Depending on the provider and target memory
requirements, a result may alias cached storage, map directly to the parameter
origin, or be produced by an allocate-and-read style operation. The IR leaves
that choice to the lowering and runtime implementation.

The verifier requires the source keys, source offsets, and result sizes to be
one-to-one. In other words, every requested key has a matching source offset and
requested length. Its custom assembly groups each request as a parameter
reference plus offset, result type, and length.

Use `io_parameters.load` as the mental model for "give me buffers containing
these parameters."

## `io_parameters.gather`

`io_parameters.gather` reads one or more parameter spans into a single existing
target buffer. It takes the same kind of device, queue, and fence operands as
`io_parameters.load`, plus an optional source scope, source keys, source
offsets, a target buffer, target offsets, and target lengths.

This operation is equivalent to many parameter reads into different locations of
one buffer, but it exposes the batch to the compiler and runtime. If a provider
can combine lookups, reads, or copies, a gather gives it the chance to do that
with less overhead than a long sequence of individual calls.

The verifier requires source keys, source offsets, target offsets, and target
lengths to be one-to-one. The parser also enforces that all rows in a single
gather use the same scope and target resource. That is why the operation is a
single batch into one target buffer rather than a general list of unrelated
copies.

Use `io_parameters.gather` as the mental model for "read these parameter slices
into this buffer."

## `io_parameters.scatter`

`io_parameters.scatter` is the write-side counterpart to gather. It takes spans
from a single source HAL buffer and writes them into one or more parameters. Its
operands include the device, queue affinity, wait and signal fences, source
buffer, source offsets, source lengths, optional target scope, target keys, and
target offsets.

This is useful for runtime-updated parameters, caches, checkpoints, or any flow
where the program writes parameter storage rather than only reading from it. As
with gather, the point is batching: many logical writes can be expressed as one
operation.

The verifier requires source offsets, source lengths, target keys, and target
offsets to be one-to-one. The custom parser enforces that all rows use the same
source resource and scope. This keeps the scatter operation shaped like one
batched transfer from one buffer to one parameter scope.

Use `io_parameters.scatter` as the mental model for "write these source buffer
slices back to these parameters."

## Archive Passes

The module defines three named passes for parameter archive management.

| Pass | What it does |
| --- | --- |
| `iree-io-export-parameters` | Exports large serializable global constants to a parameter archive and replaces their initial values with named parameter references. |
| `iree-io-import-parameters` | Imports selected named parameters from archives back into global initial values when the type and size rules allow it. |
| `iree-io-generate-splat-parameter-archive` | Creates a `.irpa` archive with zero-splat entries for all parameters found in the module. |

`iree-io-export-parameters` scans `util.global` operations. If a global has a
serializable initial value and meets the configured minimum size, the pass adds
it to an archive builder. Immutable splat values can become splat archive
entries. Other serializable values become data entries. The pass then changes
the global initializer to a `flow` named parameter attribute containing the
scope and key.

`iree-io-import-parameters` goes the other direction. It opens one or more
archives, grouped by optional scope, and looks for globals initialized by named
parameter attributes. It imports a parameter when its key is explicitly listed
or when its storage size is below the configured maximum. Currently, import is
limited to shaped integer or floating-point element types with common storage
widths, and packed types are not yet supported.

`iree-io-generate-splat-parameter-archive` is a utility pass. It finds all named
parameters referenced by globals and flow tensor constants, then writes a
parameter archive with default zero-splat entries. This is useful for producing
a placeholder archive that has the right parameter names and sizes.

## Conversions

The dialect registers two conversion interfaces rather than standalone pass
names in this directory.

| Conversion | Direction | What it does |
| --- | --- | --- |
| Stream to IO Parameters | `stream.cmd.parameter.*` to `io_parameters.*` | Converts Stream parameter commands into HAL-buffer-level `io_parameters` operations with devices, queue affinities, and fences. |
| IO Parameters to VM | `io_parameters.*` to VM calls | Converts `io_parameters.load`, `io_parameters.gather`, and `io_parameters.scatter` into calls to VM imports from `io_parameters.imports.mlir`. |

The Stream conversion maps `stream.cmd.parameter.load` to
`io_parameters.load`. It maps parameter read and gather commands to
`io_parameters.gather`, and parameter write and scatter commands to
`io_parameters.scatter`. During that lowering it also resolves device and queue
affinity, creates or forwards fences, and chooses memory properties for loaded
buffers.

The VM conversion makes the runtime ABI explicit. It lowers the three dialect
operations to VM calls named `io_parameters.load`, `io_parameters.gather`, and
`io_parameters.scatter`. It builds key tables and key data buffers for parameter
names. When all keys are compile-time constants, the conversion uses inline
rodata tables. When keys are dynamic, it constructs the key table and key data
at runtime. It also builds an indirect spans buffer containing the parameter
offsets, buffer offsets, and lengths.

This conversion also handles the optional scope. A missing scope becomes a zero
VM buffer reference. A present scope is passed through as the scope buffer.

## Diagnose a missing provider

Change only `--parameters=model=flat.irpa` to `--parameters=flat.irpa`.
The runner now registers the archive in the global scope. It reports
`NOT_FOUND` for scope `model` during context creation, before the first
addition. An archive can contain the correct key and enough bytes yet
still be invisible to the program. Check the named initializer, the
runtime scope argument and the archive listing in that order.

If you want to put these small constants back inside the IR, run:

```bash
iree-opt external.mlir \
  --pass-pipeline='builtin.module(iree-io-import-parameters{paths=model=weights.irpa})'
```

The printed initializer is dense again, with values 10, 20 and 30.
This changes the compiler input; it does not modify `weights.vmfb`.
Embedding can enable constant folding, but a binary that bakes in those
values no longer consults an archive for them at run time.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/IO/Parameters/IR/IOParametersOps.td)
- [Data and splat entries in an exported archive](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/IO/Parameters/Transforms/test/export_parameters.mlir)
- [Which constants can be reimported](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/IO/Parameters/Transforms/test/import_parameters.mlir)
- [Lowering Stream reads and writes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/IO/Parameters/Conversion/StreamToParams/test/parameter_ops.mlir)
- [Calling the runtime provider](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/IO/Parameters/Conversion/ParamsToVM/test/parameter_ops.mlir)
- [Scope resolution and runtime transfers](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/modules/io/parameters/module.c)
