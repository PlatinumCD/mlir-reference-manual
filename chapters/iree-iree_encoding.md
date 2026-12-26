# IREE `iree_encoding` Dialect

A matrix has 128 rows and 64 columns. After a compiler pass its
type is still `tensor<128x64xf32>`, except for a long attribute
after the element type. Has the compiler already copied the
matrix? Are the rows still contiguous?

The logical shape tells you which coordinates exist. An IREE
**encoding** records information a later pass can use to choose
how those coordinates map to storage. Until that decision is
materialized, counting encoding operations is not a way to count
copies. We'll take one encoded program and make it produce
two different implementations.

## See what the encoding knows

[encode-product.mlir](../examples/ecosystem/encode-product.mlir)
is the [CPU chapter's product](iree-iree_cpu.md) with a small
test target attached to the function. It names an AArch64
resolver so `iree-opt` can exercise the layout code without
compiling a whole application. The target format `example` is a
fixture, not an executable format to deploy.

```bash
iree-opt examples/ecosystem/encode-product.mlir \
  --pass-pipeline='builtin.module(func.func(iree-dispatch-creation-annotate-data-tiling-hints,iree-dispatch-creation-set-encoding))' \
  -o encoded.mlir
```

Find the three `#iree_encoding.encoding` attributes at the top.
All three describe `iteration_sizes = [128,96,64]`. Why would
a **two-dimensional** matrix need three numbers? They describe
the computation that consumes the matrix. Think of the loops
as `m,n,k`. Each operand uses a different projection:

| Operand index | Role | Access at `m,n,k` | Shape |
|---:|---|---|---|
| 0 | Left input | `A[m,k]` | `128x64` |
| 1 | Right input | `B[k,n]` | `64x96` |
| 2 | Accumulator and result | `C[m,n]` | `128x96` |

Follow `operand_index` to the corresponding indexing map.
A resolver can now distinguish the left and right roles even
if the matrices happen to be square. In this output there are
two `set_encoding` operations, not three: the empty destination
and its zero fill are already created with the result encoding.
There is no old result to repack.

## Resolve the same request twice

```bash
iree-opt encoded.mlir \
  --pass-pipeline='builtin.module(func.func(iree-codegen-materialize-encoding-into-nop))' \
  -o plain.mlir
iree-opt encoded.mlir \
  --pass-pipeline='builtin.module(func.func(iree-codegen-materialize-device-encoding))' \
  -o packed.mlir
```

Start with `plain.mlir`. The no-op materialization leaves an
ordinary `linalg.matmul`. Now find the two `linalg.pack`
operations in `packed.mlir`. The checked resolver gives the
following shapes:

- `128x64` becomes `16x64x8x1`. Left position `[17,5]`
  maps to `[2,5,1,0]`: row group 2, column 5, row 1 inside
  that group, and the only position in a tile of width 1.
- `64x96` becomes `12x64x8x1`. The second pack permutes
  the outer dimensions. Right position `[5,17]` therefore
  also maps to `[2,5,1,0]`, in a **different** packed tensor.
- The result of `linalg.mmt4d` has shape `12x16x8x8`.
  Its outer axes enumerate column groups and row groups in
  that order. `linalg.unpack` restores `128x96`.

If the operands appear reversed at the multiply, check the
permutations on both packs and the unpack before reporting a
transposition bug. The compiler can form the transposed product
in an internal layout and restore the logical orientation at
the end. An external user still indexes the answer as `C[m,n]`.

## Operation reference

::: {.op-index dialect="iree_encoding"}
:::

### `iree_encoding.set_encoding`

`iree_encoding.set_encoding` adds an encoding attribute to a ranked tensor value. It preserves logical rank and logical extent. The source tensor must not already have a tensor encoding, and the result must have a valid IREE encoding.

The optional `encoding_dims` operands carry dynamic values needed by the encoding. For matmul-style encodings, those dimensions may be the problem dimensions such as M, N, and K. These values allow runtime-sensitive layout selection while still keeping the IR statically structured.

### `iree_encoding.unset_encoding`

`iree_encoding.unset_encoding` removes an encoding attribute and returns a default-layout tensor. In IREE's current model, the default layout is row-major. Like `set_encoding`, it preserves logical rank and shape. Dynamic result dimensions are passed explicitly when needed.

This operation usually appears after an encoded compute operation. For example, IREE may encode the lhs, rhs, and output tensors for a `linalg.matmul`, run the matmul with encoded tensor types, and then unset the result encoding so later IR sees an ordinary logical tensor.

## Layout attributes

Most of the dialect's meaning is in attributes, not ops.

- `#iree_encoding.encoding` records data-tiling information for an operand or result of an operation. It stores an `operand_index`, an operation type, element types, optional original element type, optional user indexing maps, and optional iteration sizes.
- `#iree_encoding.layout` wraps one or more serialized layout attributes. It is used when the compiler has resolved possible target layouts.
- `#iree_encoding.packed_storage` marks packed storage for sub-byte element types such as 4-bit values. It is only valid for sub-byte power-of-two bitwidth element types.
- `#iree_encoding.padding` records per-dimension padding. Padding may be static, zero, or dynamic with `?`.
- `#iree_encoding.identity` represents an identity encoding, meaning the encoded type is effectively the same as the unencoded type.
- `#iree_encoding.identity_resolver` is a resolver that maps an encoding to identity behavior.
- `#iree_encoding.unsupported_resolver` is a resolver that intentionally fails layout resolution, mainly for default or testing paths.
- `#iree_encoding.testing` is a testing attribute that can carry optional layouts and original element type information.
- `#iree_encoding.unknown` is a testing-oriented unknown encoding attribute.
- `#iree_encoding.specialization_resolver` is a testing resolver that produces specialized layouts from a seed value.
- `#iree_encoding.specialized` is a serialized testing layout identified by a seed and optional type.

The `#iree_encoding.encoding` operation type enum currently includes `matmul`, `scaled_matmul`, and `conv`. These tags tell the compiler what kind of operation the encoding came from, which is necessary because the same tensor shape can need different layouts depending on the consuming computation.

## What a resolver decides

Encoding attributes fall into two broad roles.

Encoding type attributes are attached to tensor types. They describe the intended layout transformation at a high level. `#iree_encoding.encoding`, `#iree_encoding.padding`, and `#iree_encoding.packed_storage` are examples.

Encoding resolver attributes know how to turn abstract layout intent into something target-specific. The important interfaces are:

- `LayoutResolverAttr`, which converts verbose encodings into target-informed serialized encodings.
- `SerializableAttr`, which represents serialized encodings and can answer questions such as storage size.
- `LayoutMaterializerAttr`, which knows how to lower encoded tensors into physical operations and types.
- `EncodingPropagationAttrInterface` and `EncodingPropagationOpInterface`, which let encodings move through compatible operations.
- `ContractionEncodingAttrInterface`, which exposes information such as reduction dimensions for contraction-style encodings.

The beginner takeaway is that the dialect separates "what layout do we want" from "how does this exact backend implement it." This is why the same `#iree_encoding.encoding` can later resolve differently depending on affinity, target, or executable specialization.

## Transformations and conversions

The first relevant pass is `iree-dispatch-creation-annotate-data-tiling-hints`. It adds hints to eligible linalg operations. By default, the pass targets matmul and scaled matmul families, and it can be configured for convolution as well.

The pass `iree-dispatch-creation-set-encoding` introduces encoding operations. It reads the tiling hints, creates `iree_encoding.set_encoding` for inputs and init tensors, clones the compute operation on encoded tensors, and then creates `iree_encoding.unset_encoding` on the result. This is the main pass that makes encodings visible in the IR.

The pass `iree-dispatch-creation-hoist-encoding-ops` moves encoding operations out of dispatch regions when possible. It can bubble `iree_encoding.set_encoding` upward through compatible producers, such as certain bit-extension or broadcast-like `linalg.generic` operations, so encodings can be placed at more useful boundaries.

The pass `iree-dispatch-creation-fuse-encoding-ops-into-dispatch-regions-pass` does the opposite when that is profitable: it fuses a top-level `iree_encoding.set_encoding` with the producer dispatch region or forms a dispatch around it. This helps avoid unnecessary standalone layout work.

The pass `iree-dispatch-creation-propagate-encodings` propagates encodings across operations that implement the encoding propagation interfaces. In the current source, one visible pattern swaps `tensor.cast` with `iree_encoding.set_encoding` when the encoding can be bubbled through the cast.

The pass `iree-dispatch-creation-convert-encoding-to-flow` converts top-level Encoding ops outside `flow.dispatch.region` into `flow.tensor.encode`. This is the bridge from the Encoding dialect to the Flow dialect. Inside dispatch regions, Encoding ops may remain because dispatch-level lowering can still reason about them.

The pass `iree-stream-unify-encoding-for-globals` is a Stream-level optimization that can unify multiple encodings of the same immutable global, reducing memory use when the same source parameter would otherwise be encoded several different ways.

The pass `iree-stream-specialize-encodings` resolves serializable encodings based on Stream affinity analysis. This is where verbose encodings become layouts attached to Stream tensor operations and executable bindings. If a dispatch executable can run on multiple devices with different layout interpretations, the pass can duplicate executables and update dispatches so each device gets the right binding types.

The pass `iree-stream-materialize-encodings` materializes `stream.tensor.encode` operations as dispatches to generated executables. The passes `iree-stream-encode-host-tensors` and `iree-stream-encode-device-tensors` lower tensor-like objects into storage/binary forms and resolve encoding-dependent storage details such as sub-byte packing.

## Test a tile that doesn't fit

Replace every `128x` in the source fixture by `130x` and run
the first and third commands again. Sixteen groups of eight
rows now leave two rows uncovered. Look for a padding value
and a seventeenth group in the left pack. Its type is
`17x64x8x1`, providing space for 136 rows. The six extra
rows correspond to 384 floats, or 1,536 additional bytes
of logical packed payload if fully materialized. That is
not a measurement of extra memory traffic.

The intermediate result has shape `12x17x8x8`. The unpack
must stop at 130 rows. A result of 136 rows would leak a
physical layout decision into the public interface.

For a numerical cross-check on the **original** 128-row
example, compile the materialized files and use the same
nonuniform test data for both:

```bash
scratch=$(mktemp -d)
script="$PWD/examples/ecosystem/matrix-inputs.py"
(cd "$scratch" && python3 "$script")
for variant in plain packed; do
  iree-compile "$variant.mlir" --iree-hal-target-backends=vmvx \
    -o "$variant.vmfb"
  iree-run-module --module="$variant.vmfb" --device=local-task \
    --function=product --input=@"$scratch/a.npy" --input=@"$scratch/b.npy" \
    --expected_output=@"$scratch/answer.npy"
done
```

This uses [NumPy inputs](../examples/ecosystem/matrix-inputs.py)
to check the two Linalg representations on the same runtime.
It tests indexing, not whether packing was profitable on the
CPU the resolver describes. Packing a constant weight once
and reusing it for many invocations can make sense even when
packing an input that changes every time would be too costly.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Encoding/IR/EncodingOps.td)
- [Which computations receive encodings](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/DispatchCreation/test/set_encoding.mlir)
- [Identity layout resolution](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/materialize_encoding_into_nop.mlir)
- [AArch64 operand packing and permutations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/materialize_encoding_aarch64.mlir)
- [Rejected encoding boundaries](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Encoding/IR/test/invalid.mlir)
