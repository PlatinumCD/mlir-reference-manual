# IREE `iree_cpu` Dialect

Search a compiled module for operations beginning with
`iree_cpu.` and you can come away thinking the CPU backend
made no decisions. Search for **`#iree_cpu.`** instead. In
this snapshot the dialect defines attributes, not operations.
Its decisions are attached to other people's operations.

For instance, `linalg.matmul` tells you **which product**
the program needs. A lowering configuration can tell you how
much of the product a worker should compute at a time, which
axes to tile for vectors and which part of the work is a
reduction. This separation makes a useful experiment possible:
hold the product fixed, then change just the CPU target.

## Decode a configuration one axis at a time

Compile [product.mlir](../examples/ecosystem/product.mlir)
with an IREE build that includes LLVM CPU support:

```bash
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host \
  --compile-to=executable-configurations -o cpu.mlir
```

In a 3.16.0rc20261225 compiler run on an Arm host, the dispatch carried
`#iree_cpu.pipeline<DoubleTilingExpert>`. The matrix multiply
inside it had the following settings. Your host can select a
different strategy.

```text
distribution           = [16, 48, 0]
cache_parallel         = [16, 48, 0]
vector_common_parallel = [ 8,  8, 0]
vector_reduction       = [ 0,  0, 4]
```

Label the three loop axes before interpreting the numbers.
For `C[m,n] += A[m,k] * B[k,n]` they are `m`, `n` and `k`.
The sizes are 128, 96 and 64 respectively. These aren't the
three dimensions of either input tensor.

- A `16x48` output tile has 768 elements. Eight tiles cover
  the rows and two cover the columns. That gives 16 logical
  tiles, **not** a request for 16 CPU threads.
- The zero on `k` in the distribution level means “don't tile
  that dimension here.” Each result still sums 64 products.
  It does not mean zero iterations or a tile of length one.
- An `8x8` parallel vector tile fits twice down the row axis
  of this output tile and six times across the columns. The
  reduction level groups the 64 terms in chunks of four.
  A vector tile is a compiler shape. It may take several
  machine instructions to implement.

Why leave the reduction out of the distribution? Different
workers can own disjoint output tiles with no agreement on
partial sums. Splitting `k` across workers would instead give
several contributions to **the same** element. A separate
reduction scheme would be needed to combine them.

The [lowering configuration definition](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/CPU/IR/IREECPUAttrs.td#L231)
also cautions against setting a nonzero tile on the same axis
in multiple **vector** levels. The verifier doesn't enforce
that expectation in this revision. A configuration that parses
is not necessarily one the lowering can interpret consistently.

## Attributes

The eight attributes cover instruction selection, tiling and layout resolution.

```text
#iree_cpu.mma_intrinsic<...>
#iree_cpu.mma_semantics<>
#iree_cpu.data_tiled_mma_layout<...>
#iree_cpu.ukernel_provider
#iree_cpu.pipeline<...>
#iree_cpu.lowering_config<...>
#iree_cpu.cpu_encoding_resolver<...>
#iree_cpu.vmvx_encoding_resolver<...>
```

`#iree_cpu.mma_intrinsic<...>` is the enum attribute wrapper for the CPU `MMAIntrinsic` enum. In practice, you most often see the enum value nested inside `#iree_cpu.data_tiled_mma_layout`, for example `intrinsic = MMA_X86_AVX512_1x16x1_F32_F32`.

`#iree_cpu.mma_semantics<>` describes CPU semantics for `iree_codegen.inner_tiled`. In this revision it is currently a unit attribute: CPU tiles are undistributed and expanded, so there are no parameters to print. It still matters because it implements the inner-tiled semantics interface expected by codegen.

`#iree_cpu.data_tiled_mma_layout<...>` describes a CPU data-tiled MMA layout for `iree_codegen.inner_tiled`. It carries an `intrinsic` enum value, optional unrolling factors `intrinsics_m`, `intrinsics_n`, and `intrinsics_k`, and optional `lhs_type`, `rhs_type`, and `acc_type` parameters used by the generic scalar fallback. This is the key attribute for packed CPU matmul lowering.

`#iree_cpu.ukernel_provider` implements IREE's microkernel provider interface for LLVMCPU. It can rewrite an `iree_codegen.inner_tiled` operation with a CPU data-tiled MMA layout and an `iree_codegen.ukernel` descriptor into an `iree_codegen.ukernel.generic` call, then attach matching CPU bitcode as a `hal.executable_object`.

`#iree_cpu.pipeline<...>` identifies the CPU lowering pipeline to build. It implements the IREE pipeline attribute interface by delegating to the CPU pipeline builder registered by LLVMCPU codegen.

`#iree_cpu.lowering_config<...>` carries CPU tiling and vectorization configuration. It is a dictionary-based attribute whose known keys include `distribution`, `cache_parallel`, `cache_reduction`, `vector_common_parallel`, `vector_reduction`, and `vector_inner_parallel`. Values are tile-size lists, and some vector levels may use scalable-vector notation such as `[[4], [4], 0]`.

`#iree_cpu.cpu_encoding_resolver<...>` is the encoding resolver for CPU backends. It participates in layout serialization and materialization through external interface models.

`#iree_cpu.vmvx_encoding_resolver<...>` is the analogous resolver for VMVX. It lets the same encoding materialization infrastructure use VMVX-specific layout decisions.

## MMA Intrinsic Values

The `MMAIntrinsic` enum names CPU matrix-multiply-accumulate strategies. Some correspond closely to hardware intrinsics. Others are virtual descriptions that tell lowering to cast, widen, broadcast, or fall back to generic scalar code.

The 28 entries include `None` and 27 concrete strategies:

<details>
<summary>28 names in this group</summary>

```text
None
MMA_X86_AVX2_FMA_1x8x1_F32_F32
MMA_X86_AVX2_FMA_8x1x1_F32_F32
MMA_X86_AVX512_1x8x1_F64_F64
MMA_X86_AVX512_8x1x1_F64_F64
MMA_X86_AVX512_1x16x1_F32_F32
MMA_X86_AVX512_16x1x1_F32_F32
MMA_X86_AVX512_1x16x1_F32_F16_CASTF32
MMA_X86_AVX512_16x1x1_F32_F16_CASTF32
MMA_X86_AVX512FP16_1x32x1_F16_F16
MMA_X86_AVX512FP16_32x1x1_F16_F16
MMA_X86_AVX512BF16_1x16x2_F32_BF16
MMA_X86_AVX512BF16_16x1x2_F32_BF16
MMA_X86_AVX512_1x16x2_I32_I16
MMA_X86_AVX512_16x1x2_I32_I16
MMA_X86_AVX512VNNI_1x16x2_I32_I16
MMA_X86_AVX512VNNI_16x1x2_I32_I16
MMA_X86_AVX512_1x16x2_I32_I8_CASTI16
MMA_X86_AVX512_16x1x2_I32_I8_CASTI16
MMA_X86_AVX512VNNI_1x16x2_I32_I8_CASTI16
MMA_X86_AVX512VNNI_16x1x2_I32_I8_CASTI16
MMA_X86_AVX512VNNI_1x16x4_I32_UI8_I8
MMA_X86_AVX512VNNI_16x1x4_I32_I8_UI8
MMA_X86_AVX512VNNI_16x16x2_I32_I8_CASTI16
MMA_ARM_SVE_FMLA_1x4VLx1_F32_F32
MMA_ARM_SVE_FMLA_4VLx1x1_F32_F32
MMA_GENERIC_SCALAR_1x1x1_REG8
MMA_GENERIC_SCALAR_1x1x1_REG16
```

</details>

The name shape is meaningful. `MMA_X86_AVX512_1x16x1_F32_F32` says the architecture family is x86 AVX-512, the conceptual tile is `1x16x1`, and the accumulator/input type family is `f32`. Suffixes such as `CASTF32` and `CASTI16` tell lowering that widening is part of the strategy. The `UI8_I8` and `I8_UI8` forms preserve signedness intent even though IR storage may use signless integer types.

The generic scalar values are type-polymorphic fallbacks. They use the `lhs_type`, `rhs_type`, and `acc_type` parameters on `#iree_cpu.data_tiled_mma_layout` because the enum value alone does not determine the element types.

## Pipeline Values

`#iree_cpu.pipeline<...>` uses this `LoweringPipeline` enum:

```text
Default
DoubleTilingExpert
ConvTileAndDecomposeExpert
Mmt4dTilingExpert
BufferOpsTileAndVectorize
DataTiling
LinalgExtTileAndVectorize
```

`Default` is the general CPU lowering route. `DoubleTilingExpert` is used for double-tiling strategies, often around matmul-like operations. `ConvTileAndDecomposeExpert` targets convolution lowering. `Mmt4dTilingExpert` is for packed matrix multiplication paths. `BufferOpsTileAndVectorize` handles buffer-level tiling and vectorization. `DataTiling` is the packed-data tiling route that pairs naturally with `#iree_cpu.data_tiled_mma_layout`. `LinalgExtTileAndVectorize` covers IREE's linalg-extension operations.

The pipeline attribute is usually nested in `#iree_codegen.translation_info`, for example:

```text
#iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
```

Read this as "lower the dispatch using IREE's CPU double-tiling pipeline."

## Transformations and conversions

IREE defines CPU passes in the common CPU and LLVMCPU code generation libraries. They are the passes that read or create `#iree_cpu.pipeline`, `#iree_cpu.lowering_config`, `#iree_cpu.data_tiled_mma_layout`, and related attributes.

Pass names to look for in a diagnostic dump:

<details>
<summary>28 names in this group</summary>

```text
iree-codegen-cpu-lower-to-ukernels
iree-codegen-cpu-prepare-ukernels
iree-codegen-cpu-propagate-data-layout
iree-convert-to-llvm
iree-llvmcpu-2d-scalable-to-1d-scalable
iree-llvmcpu-assign-constant-ordinals
iree-llvmcpu-assign-import-ordinals
iree-llvmcpu-assign-workgroup-local-memory
iree-llvmcpu-check-ir-before-llvm-conversion
iree-llvmcpu-emit-vectorization-remarks
iree-llvmcpu-expand-f16-op-to-f32
iree-llvmcpu-link-executables
iree-llvmcpu-lower-executable-target
iree-llvmcpu-mmt4d-vector-lowering
iree-llvmcpu-peel
iree-llvmcpu-select-lowering-strategy
iree-llvmcpu-split-reduction
iree-llvmcpu-synchronize-symbol-visibility
iree-llvmcpu-tile
iree-llvmcpu-tile-and-fuse-producer-consumer
iree-llvmcpu-tile-to-vector-size
iree-llvmcpu-unfuse-fma-pass
iree-llvmcpu-vector-contract-custom-kernels
iree-llvmcpu-vector-shape-cast-lowering
iree-llvmcpu-vector-transpose-lowering
iree-llvmcpu-verify-linalg-transform-legality
iree-llvmcpu-verify-vector-size-legality
iree-llvmcpu-virtual-vector-lowering
```

</details>

`iree-llvmcpu-select-lowering-strategy` is the pass that chooses CPU lowering strategy information for executable variants. It is where you expect to see `#iree_cpu.pipeline` and `#iree_cpu.lowering_config` appear or be refined.

`iree-llvmcpu-lower-executable-target` consumes a selected pipeline attribute and runs the target lowering sequence. Internally, `#iree_cpu.pipeline<...>` dispatches to the registered CPU pipeline builder, which maps enum values such as `Default`, `Mmt4dTilingExpert`, or `DataTiling` to concrete pass pipelines.

`iree-llvmcpu-tile`, `iree-llvmcpu-tile-and-fuse-producer-consumer`, and `iree-llvmcpu-tile-to-vector-size` are the tiling passes that use the tiling levels stored in `#iree_cpu.lowering_config`.

`iree-llvmcpu-split-reduction` handles reduction splitting. `iree-llvmcpu-peel` performs loop peeling on non-distributed loops. `iree-llvmcpu-2d-scalable-to-1d-scalable` replaces unsupported scalable dimensions with loops, currently important for Arm SME-style constraints.

`iree-codegen-cpu-propagate-data-layout` propagates pack, unpack, and reshape operations so a whole dispatch uses a consistent layout. `iree-codegen-cpu-prepare-ukernels` rank-reduces operations to fit existing microkernel requirements. `iree-codegen-cpu-lower-to-ukernels` separates out IR that should become a microkernel call.

`iree-llvmcpu-mmt4d-vector-lowering`, `iree-llvmcpu-virtual-vector-lowering`, `iree-llvmcpu-vector-transpose-lowering`, `iree-llvmcpu-vector-shape-cast-lowering`, and `iree-llvmcpu-vector-contract-custom-kernels` are vector-level lowering passes. They are where packed matmul, vector contracts, transposes, shape casts, and target custom kernels become lower-level vector or LLVM constructs.

`iree-llvmcpu-expand-f16-op-to-f32` widens selected f16 operations to f32 and then narrows results as needed. `iree-llvmcpu-unfuse-fma-pass` converts LLVM FMA operations into separate multiply and add operations when the target path wants unfused arithmetic.

`iree-llvmcpu-assign-workgroup-local-memory` lays out marked workgroup-local allocations and records the required local memory. `iree-llvmcpu-assign-constant-ordinals` and `iree-llvmcpu-assign-import-ordinals` assign executable ordinals for constants and imports. `iree-llvmcpu-synchronize-symbol-visibility` keeps LLVM linkage consistent with MLIR symbol visibility.

`iree-llvmcpu-check-ir-before-llvm-conversion`, `iree-llvmcpu-verify-vector-size-legality`, and `iree-llvmcpu-verify-linalg-transform-legality` are validation passes. They make sure the IR handed to late CPU lowering is legal for the backend.

`iree-convert-to-llvm` is the final CPU-side conversion path from higher-level IR such as Linalg, HAL, Shape, Vector, and standard MLIR dialects to LLVM dialect. `iree-llvmcpu-link-executables` links LLVMCPU HAL executables in the top-level module.

There is also an important transform dialect pattern used in tests:

```text
transform.apply_patterns.iree.lower_inner_tiled
```

This is not an `iree_cpu` operation. It is a transform pattern that lowers `iree_codegen.inner_tiled` operations using `#iree_cpu.data_tiled_mma_layout` and `#iree_cpu.mma_semantics<>`. Depending on the intrinsic, the result may include broadcasts, widening casts, `vector.contract`, LLVM intrinsic calls such as FMA or x86 dot-product intrinsics, and accumulator updates.

## Test the output and inspect the instructions

Compile again without the early stop. The dump flag keeps
target-specific intermediates outside the source file.

```bash
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host \
  --iree-hal-dump-executable-intermediates-to=cpu-dump -o product.vmfb
iree-run-module --module=product.vmfb --device=local-task \
  --function=product --input='128x64xf32=1' --input='64x96xf32=2' \
  --expected_output='128x96xf32=128'
```

Every dot product adds 64 copies of 2. This checks the reduction
length but it is a weak test of the addresses. Swapping two
rows of identical inputs wouldn't change the answer.

Use [matrix-inputs.py](../examples/ecosystem/matrix-inputs.py)
for a stronger test. Run it in a scratch directory with Python
and NumPy; it writes `a.npy`, `b.npy` and `answer.npy` there.
The commands below keep the compiled module in the project root:

```bash
scratch=$(mktemp -d)
script="$PWD/examples/ecosystem/matrix-inputs.py"
(cd "$scratch" && python3 "$script")
iree-run-module --module=product.vmfb --device=local-task \
  --function=product --input=@"$scratch/a.npy" --input=@"$scratch/b.npy" \
  --expected_output=@"$scratch/answer.npy"
```

The reference multiplies small integers **before** converting
to `f32`. Each product has magnitude at most 15, so even the
sum of 64 absolute values is at most 960. All these integers
are exactly representable in `f32`. This separates an indexing
mistake from an argument about floating-point tolerances.

Finally inspect the assembly in `cpu-dump`. The Arm example
produced instructions like `fmla v2.4s, v8.4s, v31.s[0]`:
four accumulators receive products of a vector with one
selected lane. Find a load supplying that lane and a store
of the resulting vector. The assembly shows that the compiler
used vector instructions. It does not establish that this
configuration is faster than another. Measure both on the
same target and keep input checks enabled during development.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.td)
- [CPU attributes and tiling rules](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/CPU/IR/IREECPUAttrs.td)
- [Matrix strategies and lowering pipelines](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/CPU/IR/IREECPUEnums.td)
- [How a strategy is chosen](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/LLVMCPU/LLVMCPUSelectLoweringStrategy.cpp)
- [Loop tails and vectorization](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/LLVMCPU/test/pipeline_peel_and_vectorize_tests.mlir)
