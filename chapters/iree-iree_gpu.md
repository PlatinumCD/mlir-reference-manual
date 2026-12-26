# IREE `iree_gpu` Dialect

If a workgroup contains 64 threads and the output has 12,288
elements, how many workgroups do you need? Dividing by 64 only
works if each thread produces exactly one output. The compiler
might give a thread four outputs, ask several threads to
cooperate on one value, or do both at different stages.

IREE's `iree_gpu` dialect records how the compiler intends to
share work between GPU workers. It also represents intermediate
steps such as synchronizing values, exchanging data within a
subgroup and organizing cooperative transfers. Read it before
the target-specific [NVVM](nvvm.md) or [ROCDL](rocdl.md)
instructions obscure those choices.

## Threads are not tiles

Use [product.mlir](../examples/ecosystem/product.mlir)
from [Codegen](iree-iree_codegen.md). A compiler with the CUDA
target can select a configuration without a physical GPU:

```bash
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=cuda --iree-cuda-target=sm_80 \
  --compile-to=executable-configurations -o cuda.mlir
```

Here is how to read one observed choice from the 3.16.0rc20261225 compiler.
These numbers illustrate that choice; they are not defaults for
all CUDA devices.

- `workgroup_size = [8,8,1]` describes the launch shape.
  Its product is 64 threads. `subgroup_size = 32` gives two
  subgroups per workgroup.
- The root contraction's `workgroup` tile covers 8 rows and
  32 columns. That is 256 **outputs**, or four per thread
  on average. The `thread` tile starts with `[1,4]`.
- The matrix is `128x96`, so covering it with those output
  tiles needs 16 row tiles by 3 column tiles, or 48 tiles.
  This arithmetic describes the output partition. Look at
  the generated count region for the actual mapping to X,
  Y and Z.
- The reduction tile is 32 along the inner dimension of 64.
  Each output still depends on all 64 products. Two chunks
  of the reduction are not two independent output tiles.

Compare the [ROCm choice](iree-rocm.md) for this same source.
The destination shape doesn't change when the compiler changes
the worker geometry.

## Check the product on a GPU

Configuration tells you how work is divided. It cannot tell you
whether the last column tile was actually written. To test that,
drop the early stop at `executable-configurations` and compare
the **whole** result with an independent product. This optional
step needs NumPy, an IREE runtime built with CUDA support, and a
compatible device and driver. Check for a CUDA device with
`iree-run-module --list_devices` first.

```bash
scratch=$(mktemp -d)
script="$PWD/examples/ecosystem/matrix-inputs.py"
(cd "$scratch" && python3 "$script")
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=cuda --iree-cuda-target=sm_80 \
  -o "$scratch/product.vmfb"
iree-run-module --module="$scratch/product.vmfb" --device=cuda \
  --function=product --input=@"$scratch/a.npy" --input=@"$scratch/b.npy" \
  --expected_output=@"$scratch/answer.npy"
```

The [input script](../examples/ecosystem/matrix-inputs.py)
uses small integers and computes the answer with integer arithmetic
before converting the arrays to `f32`. Each term has magnitude at
most `3 * 5 = 15`. Even summing 64 terms cannot exceed 960 in
magnitude, so these integers and partial sums are exactly
representable in `f32`. This keeps rounding from obscuring an
indexing error. It does not test general floating-point accuracy.

Look for a report that all outputs matched. The
[CPU exercise](iree-iree_cpu.md#test-the-output-and-inspect-the-instructions)
uses the same inputs and reference. Both targets must produce the
same 128 by 96 matrix even though they divide the job differently.

## What can the compiler synchronize together?

[barriers.mlir](../examples/ecosystem/barriers.mlir) isolates
the value-level part of the question. It needs only `iree-opt`:

```mlir
func.func @together(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %x = iree_gpu.value_barrier %a : vector<4xf32>
  %y = iree_gpu.value_barrier %b : vector<4xf32>
  %s = arith.addf %x, %y : vector<4xf32>
  return %s : vector<4xf32>
}
```

```bash
iree-opt examples/ecosystem/barriers.mlir \
  --iree-codegen-gpu-combine-value-semantic-barriers
```

The pass produces one `iree_gpu.value_barrier` with two inputs
and two results. Both inputs are already available. There is
no computation that has to occur between the two synchronization
points. The transformation hasn't added the vectors together
early or made a copy of either vector.

Now change the definition of `%y` to the following two lines:

```text
%p = arith.mulf %x, %b : vector<4xf32>
%y = iree_gpu.value_barrier %p : vector<4xf32>
```

Both barriers now survive. To synchronize `%p` at the first
barrier, it would have to be available before the multiply
that produces it. That multiply itself needs the result of the
first barrier. Tracing three SSA edges gives a much better
answer than a rule like “barriers close together are redundant.”
This is a compiler transformation test, not a timing test or
a claim that two hardware instructions must survive.

## Operation reference

::: {.op-index dialect="iree_gpu"}
:::

| Operation | Role |
| --- | --- |
| `iree_gpu.barrier_region` | Wraps a region of shared code whose inputs and results require worker synchronization. |
| `iree_gpu.value_barrier` | Synchronizes tensor or vector SSA values without giving the operation copy or data-movement semantics. |
| `iree_gpu.yield` | Terminates regions used by `iree_gpu.barrier_region` and `iree_gpu.subgroup_scan`. |
| `iree_gpu.subgroup_scan` | Performs an inclusive or exclusive prefix scan across lanes in a subgroup cluster and also returns the cluster total. |
| `iree_gpu.buffer_resource_cast` | Marks a tensor as using an AMDGPU-style buffer resource memory space before bufferization when that lowering path applies. |
| `iree_gpu.coalesced_gather_dma` | Represents cooperative gather-style movement designed for coalesced GPU access. |
| `iree_gpu.async_dma` | Represents asynchronous movement between memories, either in tensor value-semantics form or memref buffer-semantics form. |
| `iree_gpu.global_subgroup_barrier` | Represents a synchronization-only barrier across all subgroups in a workgroup. |

## Synchronization Operations

`iree_gpu.barrier_region` is a structured synchronization operation. It contains
a region, takes optional inputs, and yields results through `iree_gpu.yield`.
The source comments describe it as arising naturally when producer and consumer
`scf.forall` regions with the same mapping are fused together. In that situation
the compiler may need a barrier between the producer side and the consumer side,
but it still wants to keep the combined computation in a structured form.

This operation can later lower to more concrete barriers around its operands and
results. The important beginner point is that `iree_gpu.barrier_region` is not
just a low-level fence. It is a way to keep a synchronized region visible while
the compiler continues to transform the code.

`iree_gpu.value_barrier` is smaller. It takes tensor or vector inputs and returns
equivalent results. It does not copy data. It does not perform a transfer. In a
parallel context, it means that workers synchronize around the value. Outside a
parallel context, it is effectively a no-op. That makes it useful as a
value-semantics marker that can survive until the compiler has enough context to
place lower-level synchronization correctly.

`iree_gpu.global_subgroup_barrier` is a synchronization-only barrier across all
subgroups in a workgroup. The important limitation is that it has no memory fence
semantics. Memory operations may still be reordered around it unless a separate
fence or memory-ordering mechanism is present. A reader should therefore avoid
interpreting this operation as a complete memory synchronization primitive.

## Subgroup Operation

`iree_gpu.subgroup_scan` performs a prefix scan across lanes in a subgroup
cluster. The operation has a region that defines the combiner. The combiner
takes two values of the scan type and yields one value with `iree_gpu.yield`.

The scan can be inclusive or exclusive. In inclusive mode, each lane receives the
combination of values up to and including its own lane. In exclusive mode, each
lane receives the combination of earlier lanes, with an identity value supplied
for the first lane. The operation also returns a second result: the total
reduction for the cluster.

The combiner must be associative, because the compiler and hardware may group
the computation in different ways. It does not have to be commutative, so the
order of values still matters. That distinction is important when reading
lowering code: associativity gives the compiler freedom to reassociate the
grouping, but not to arbitrarily reorder operands.

## Memory Movement Operations

`iree_gpu.async_dma` represents asynchronous data movement. It can appear in a
tensor form, where the result aliases the destination value and can be combined
with `iree_gpu.value_barrier`, or in a memref form, where it writes directly into
the destination buffer. The operation carries a transfer type, source and
destination indices, and optional permutation and in-bounds metadata. Source
indices can also describe gather-like access.

This operation is useful because GPU code often needs to stage data into a
faster memory space while other work continues. Keeping that movement explicit
as `iree_gpu.async_dma` lets the compiler reason about the transfer before it
chooses a specific backend implementation.

`iree_gpu.coalesced_gather_dma` represents cooperative gather movement where
lanes work together to produce a coalesced access pattern. It has both
tensor-style and buffer-style forms. The operation is designed to live in a
parallel combining context such as `scf.forall.in_parallel`, and it can lower to
an AMDGPU gather-to-LDS form when requirements are met. Otherwise, it can lower
through a more general vector gather path.

`iree_gpu.buffer_resource_cast` is a specialized marker used before
bufferization. It nominally casts a tensor to an AMDGPU buffer-resource memory
space. If the value eventually bufferizes into the expected storage-buffer form,
the cast information applies. If not, the operation is dropped without changing
program meaning. That makes it a hint for a particular lowering path, not a
frontend-level semantic conversion.

## Transformations and conversions

The dialect's pass file defines five passes.

| Pass | What it does |
| --- | --- |
| `iree-gpu-distribute-inner-tiled-to-lanes` | Distributes `iree_codegen.inner_tiled` operations to GPU lanes and performs cleanup and producer fusion around the resulting lane-level loop. |
| `iree-gpu-expand-undistributed-inner-tiles` | Expands inner dimensions of undistributed `iree_codegen.inner_tiled` operations so their shapes match the thread layout. |
| `iree-gpu-lower-ops` | Performs post-bufferization lowering of `iree_gpu` operations before later backend-specific lowerings. |
| `iree-gpu-unroll-to-intrinsics` | Unrolls IREE codegen inner-tiled operations toward intrinsic-sized forms, then folds unit dimensions and removes hoistable conversions. |
| `iree-gpu-convert-forall-to-generic-nest` | Converts `scf.forall` operations with GPU thread mappings into nested `pcf.generic` operations using subgroup and lane scopes. |

These passes show how `iree_gpu` fits into the broader IREE pipeline. Some of
them do not primarily rewrite `iree_gpu` operations. For example,
`iree-gpu-distribute-inner-tiled-to-lanes`,
`iree-gpu-expand-undistributed-inner-tiles`, and
`iree-gpu-unroll-to-intrinsics` mainly operate on IREE codegen tiled operations.
They are still part of the GPU dialect's transform package because they prepare
GPU-specific structure for the same lowering flow.

`iree-gpu-lower-ops` is the most direct lowering pass for the dialect. Its
implementation populates patterns for `iree_gpu.value_barrier` and IREE codegen
inner-tiled operations, applies them greedily, and eliminates hoistable
conversions. This is a post-bufferization stage, so it is close to the point
where value-semantics helper operations need to disappear or become lower-level
IR.

`iree-gpu-convert-forall-to-generic-nest` is a conversion pass. It looks for
`scf.forall` operations whose mapping attributes are GPU thread mappings. It
then converts them into nested `pcf.generic` operations. The outer scope is a
subgroup scope and the inner scope is a lane scope. See [PCF](iree-pcf.md) for how the two levels of parallelism are represented.

## Offsets inside a subgroup

Suppose four lanes have produced records of lengths `[3,1,4,2]`.
Before writing into a common array each lane needs its starting
position, and the group needs the total space to reserve.
An exclusive scan gives both in
[lane-prefix.mlir](../examples/ecosystem/lane-prefix.mlir):

```mlir
func.func @prefix(%x: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %offset, %total = iree_gpu.subgroup_scan(%x, identity = %zero : i32)
      cluster(size = 4) {
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      iree_gpu.yield %r : i32
  } : i32
  return %offset, %total : i32, i32
}
```

Read `%x` as one scalar **per lane**. The four lanes in this
cluster receive the following pairs:

| Lane | `%x` | `%offset` | `%total` |
|---:|---:|---:|---:|
| 0 | 3 | 0 | 10 |
| 1 | 1 | 3 | 10 |
| 2 | 4 | 4 | 10 |
| 3 | 2 | 8 | 10 |

Lane 3 starts at 8 and writes positions 8 and 9. Using its
prefix as the total would leave it no space. If a header
occupies the first 10 positions, add 10 to each offset **after**
the scan. This differs from the seeded [TMTensor
scan](torch-mlir-tm_tensor.md): the exclusive lane operation
requires a combining **identity**, here zero, and exposes a
separate cluster total.

Run `iree-opt examples/ecosystem/lane-prefix.mlir`, then remove
`, identity = %zero : i32`. The verifier rejects an exclusive
scan without an identity. It can check that an argument was
supplied. You still have to choose an identity appropriate to
the combiner, such as one for multiplication. The table follows
from the operation semantics; the standalone function doesn't
launch a GPU.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUOps.td)
- [Launch, subgroup and lowering configurations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.td)
- [Barrier combination and counterexamples](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/GPU/test/gpu_combine_value_semantic_barriers.mlir)
- [Cluster membership and scan results](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUOps.td#L193)
- [Invalid GPU operations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/GPU/IR/test/invalid.mlir)
