# IREE `vmvx` Dialect

The [channel-bias example](external-ecosystem.md) adds three channel
offsets to **both** rows of a matrix. At the tensor level this is a
broadcast followed by an addition. A runtime routine that receives only
pointers cannot see a broadcast. How can you tell it to add the same three
numbers twice, without first allocating a second row of offsets?

A row stride of zero does it. In IREE's `vmvx` dialect, the compiler can
describe a small operation in the terms that a runtime routine understands:
which buffers to use, where to start, how to walk each one and when to
stop. For some workloads a VM call performs the whole computation over a
tile. For others the compiler generates loops of ordinary [VM](iree-vm.md)
instructions. **VMVX as an executable target does not require every
arithmetic operation to turn into a VMVX call.**

## Encode a broadcast with three buffer descriptions

Here is [strided-bias.mlir](../examples/ecosystem/strided-bias.mlir).
It deliberately starts late in lowering so that we can inspect a single
conversion. Assume `%x` and `%y` each have room for six `f32` values and
`%b` for three. Use separate buffers for the experiment.

```mlir
func.func @channel_add(%x: !util.buffer, %b: !util.buffer, %y: !util.buffer) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  vmvx.binary op("add" : f32)
      lhs(%x offset %zero strides[%three, %one] : !util.buffer)
      rhs(%b offset %zero strides[%zero, %one] : !util.buffer)
      out(%y offset %zero strides[%three, %one] : !util.buffer)
      sizes(%two, %three)
  return
}
```

For output position `(i, j)` the element index in each buffer is
`offset + i * row_stride + j * column_stride`. The runtime accounts for
the element width when mapping the buffer. Do not replace the 3 in this
example with 12 just because three floats occupy twelve bytes.

| Position | Input index | Bias index | Output index |
|---|---:|---:|---:|
| (0, 0) | 0 | 0 | 0 |
| (0, 2) | 2 | 2 | 2 |
| (1, 0) | 3 | 0 | 3 |
| (1, 2) | 5 | 2 | 5 |

With inputs `[1, 2, 3, 4, 5, 6]` and `[10, 20, 30]` the last position
gets `6 + 30 = 36`. A mistaken bias row stride of 3 would first go out
of range at `(1, 0)`. A mistaken **output** row stride of zero would
reuse the first three destinations, not broadcast a value. Read and write
strides deserve separate tests.

## Look at the call, not just the imports

```bash
iree-opt examples/ecosystem/strided-bias.mlir \
  --iree-vm-target-index-bits=64 --iree-vm-conversion --canonicalize \
  | grep 'vm.call'
```

The call is `vm.call @vmvx.add.2d.f32`. Its 14 arguments are three
groups of four (buffer, offset, row stride, column stride) plus two
sizes. The index operands are now `i64`, the buffers are `!vm.buffer`
and there is no returned tensor. The routine writes the third buffer.
The dump also declares imports for other operations. A declaration tells
you what could be called; look for the call inside the function to learn
what this path uses.

## Core concepts

### VM Runtime Imports

The elementwise, copy and fill operations lower to calls into a VM module named `vmvx`. Descriptor queries are resolved during compilation.

The compiler embeds declarations from `vmvx.imports.mlir`. The runtime side has
matching exports in [`runtime/src/iree/modules/vmvx/exports.inl`](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/modules/vmvx/exports.inl) and
implementations in the VMVX runtime module.

Examples of runtime export names include:

- `add.2d.f32`;
- `add.2d.i32`;
- `copy.2d.x32`;
- `fill.2d.x32`;
- `abs.2d.f32`;
- `mmt4d`;
- `pack` and `unpack`.

The dialect op is therefore not the final executable instruction. It is a
compiler-level form that can be converted into the right VM import call.

### Buffer-Oriented ABI

The runtime-facing operations work on buffers,
offsets, strides, sizes, scalar values, and element type attributes.

For example, `vmvx.binary` carries:

- an opcode such as `add` or `mul`;
- left-hand-side buffer, offset, and strides;
- right-hand-side buffer, offset, and strides;
- output buffer, offset, and strides;
- sizes;
- an element type.

This is much closer to a runtime ABI than to a high-level tensor IR.

### Late Buffer Descriptors

`vmvx.get_buffer_descriptor` delays the decision of where a buffer really comes
from. It queries a base buffer, offset, sizes, and strides from a memref-like
source. Canonicalization can move it through view-like operations, and a later
pass resolves it to concrete sources.

This keeps buffer plumbing flexible while earlier lowering stages are still
rewriting views and subspans.

### HAL Interface Bindings

VMVX executable functions use a VMVX-specific calling convention. HAL interface
bindings, constants, and workgroup values need to become VMVX-compatible values.

`vmvx.get_raw_interface_binding_buffer` exists for cases where lowering needs
the raw backing buffer for a binding rather than a memref subspan.

## Types and attributes

The VMVX dialect mostly uses aliases and constraints rather than many custom
types.

| Type or attribute | Meaning |
| --- | --- |
| `!util.buffer` | The runtime buffer type used by VMVX buffer operands. |
| `index` | Used for VMVX offsets, sizes, and strides. |
| `i8`, `i16`, `i32`, `i64`, `f32`, `f64` | Supported element types in the inspected TableGen constraints. |
| element type attribute | Records the element type used by `vmvx.binary`, `vmvx.copy`, and `vmvx.unary`. |
| device and host size aliases | Size-like aliases over `index` used by the VMVX ABI. |

## Operation reference

::: {.op-index dialect="vmvx"}
:::

The first two operations recover storage information. The other four request work on that storage.

| Operation | Purpose |
| --- | --- |
| `vmvx.get_buffer_descriptor` | Late-bind a memref-like source to a base buffer, offset, sizes, and strides. |
| `vmvx.get_raw_interface_binding_buffer` | Get the raw VMVX buffer associated with a HAL interface binding. |
| `vmvx.binary` | Run a strided 2D-style binary elementwise runtime operation over two input buffers and one output buffer. |
| `vmvx.copy` | Copy strided data from one buffer to another. |
| `vmvx.fill2d` | Fill a 2D tile in an output buffer with a scalar. |
| `vmvx.unary` | Run a strided unary elementwise runtime operation over one input buffer and one output buffer. |

## Transformations and conversions

VMVX support is split between dialect transforms, codegen passes, conversion
patterns, and registered pipelines.

### Dialect Passes

| Pass | What it does |
| --- | --- |
| `iree-vmvx-conversion` | Converts from multiple dialects into VMVX-compatible IR. |
| `iree-vmvx-materialize-constants` | Materializes executable constant global values for VMVX lowering. |
| `iree-vmvx-resolve-buffer-descriptors` | Resolves remaining `vmvx.get_buffer_descriptor` operations. |

The conversion pass uses pattern families such as:

- `populateHALToVMVXPatterns`;
- `populateStandardToVMVXPatterns`;
- generic structural conversion patterns;
- TOSA rescale to arithmetic conversion patterns where needed.

### Codegen Passes

| Pass | What it does |
| --- | --- |
| `iree-vmvx-assign-constant-ordinals` | Assigns executable constant ordinals across VMVX variants. |
| `iree-vmvx-select-lowering-strategy` | Selects a VMVX lowering pipeline attribute for an executable variant. |
| `iree-vmvx-link-executables` | Links VMVX HAL executables in the top-level module. |
| `iree-vmvx-lower-executable-target` | Lowers an executable target using the selected pipeline attribute. |
| `iree-vmvx-lower-linalg-microkernels` | Lowers Linalg operations to the VMVX microkernel library. |

### VM Conversion

`populateVMVXToVMPatterns` converts VMVX operations into calls to VM imports.
For example:

- `vmvx.binary` selects an import name based on opcode, rank, and element type;
- `vmvx.copy` selects a typed copy import;
- `vmvx.fill2d` selects a typed 2D fill import;
- `vmvx.unary` selects an import name based on opcode and element type.

This is the point where `vmvx` IR becomes ordinary VM-level calls.

### Registered Pipelines

| Pipeline | Purpose |
| --- | --- |
| `iree-vmvx-configuration-pipeline` | Runs the full VMVX dialect configuration pipeline. |
| `iree-vmvx-transformation-pipeline` | Runs the full VMVX dialect transformation pipeline. |
| `iree-codegen-vmvx-configuration-pipeline` | Runs VMVX codegen configuration. |
| `iree-codegen-vmvx-lowering-pipeline` | Runs VMVX codegen lowering. |
| `iree-codegen-vmvx-linking-pipeline` | Links VMVX HAL executables and assigns constants. |

## Check the other implementation

Start from the original StableHLO program, not the hand-written
buffer-level example. Ask for readable executable code before it is
serialized, then compile the same input to a runnable module.

```bash
src=examples/ecosystem/channel-bias.mlir
iree-compile "$src" --iree-hal-target-backends=vmvx \
  --compile-to=executable-targets -o dispatch.mlir
iree-compile "$src" --iree-hal-target-backends=vmvx -o bias.vmfb
iree-run-module --module=bias.vmfb --device=local-task --function=bias \
  --input='2x3xf32=1 2 3 4 5 6' --input='3xf32=10 20 30' \
  --expected_output='2x3xf32=11 22 33 14 25 36'
```

In this build the dispatch contains two `vm.buffer.load.f32` operations,
`vm.add.f32` and a store inside loops. The bias load uses just the column
index. The matrix load and output store use the combined index. This is
the same reuse of a row that the zero stride described above, expressed
in address arithmetic instead of call arguments.

If the result is wrong only on the second row, check the two address
expressions before questioning the floating-point addition. If the
module fails to load with a missing import, compare the exact imported
name and signature with the runtime's exports. These are different
failures at different layers.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VMVX/IR/VMVXOps.td)
- [Binary operation to VM call](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VMVX/Conversion/VMVXToVM/test/binary.mlir)
- [Import declarations used by the compiler](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/VMVX/vmvx.imports.mlir)
- [Runtime export list](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/modules/vmvx/exports.inl)
- [Element offsets and bounds for two-dimensional buffer views](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/modules/vmvx/module.c#L132)
