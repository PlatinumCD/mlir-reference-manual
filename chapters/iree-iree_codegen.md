# IREE `iree_codegen` Dialect

A kernel processes four elements at a time. The host launches
two workgroups for ten elements. Every instruction the kernel
executes could be correct, yet the last two elements never
change. Generating a working executable requires agreement
between the **shape of the work** and the **code that does it**.

IREE's `iree_codegen` dialect carries that agreement through
the part of compilation where an abstract dispatch acquires a
target-specific implementation. Some operations do real work,
such as querying tile sizes or invoking a microkernel. Some
attributes tell another pass which algorithm to run. A useful
first distinction is between configuration for an **entry
point** and configuration for an **operation inside it**.

## Follow a dispatch into its implementation

Compile [channel-bias.mlir](../examples/ecosystem/channel-bias.mlir)
to two adjacent stages. These files can be much smaller than
a dump after every pass.

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=executable-configurations -o configured.mlir
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=executable-targets -o translated.mlir
```

In the first file, find the nested function implementing the
addition. It still contains a `linalg.generic`, but its
`translation_info` points to `#iree_codegen.vmvx_pipeline`.
This is a choice of translation strategy, not a VM instruction.
A nearby `iree_codegen.dispatch_config` names the same entry
and yields three counts. A placeholder can still appear in the
count calculation.

In the second file the target has had a chance to implement
the strategy. In this build, two `vm.buffer.load.f32` operations
feed `vm.add.f32`, which feeds a `vm.buffer.store.f32`. Trace
the indices: the matrix and result use a flattened position;
the bias uses just the column. This is the same broadcast
[Flow](iree-flow.md) encoded in a Linalg indexing map. A change
of representation needn't change the proof that column 2
uses the third bias value.

## Make the grid calculation visible

The [count-blocks.mlir](../examples/ecosystem/count-blocks.mlir)
fixture contains an empty kernel and a deliberately simple HAL
export. Its only purpose is to isolate how launch information
gets into the module that code generation is about to transform.

```mlir
hal.executable private @blocks {
  hal.executable.variant public @example target(#hal.executable.target<"", "">) {
    hal.executable.export public @step layout(#hal.pipeline.layout<constants = 1, bindings = []>)
        count(%dev: !hal.device, %n: index) -> (index, index, index) {
      %one = arith.constant 1 : index
      %four = arith.constant 4 : index
      %count = arith.ceildivui %n, %four : index
      hal.return %count, %one, %one : index, index, index
    }
    builtin.module {
      func.func @step() {
        return
      }
    }
  }
}
```

```bash
iree-opt examples/ecosystem/count-blocks.mlir \
  --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(iree-codegen-create-dispatch-config)))'
```

The pass clones the export's count calculation into
`iree_codegen.dispatch_config @step` inside the nested module.
Compare the two terminators. The export returns counts via
`hal.return`; the clone uses `iree_codegen.yield`. Code
generation can now work with the same calculation inside its
own scope. The pipeline nesting makes the pass run on the
executable variant that owns both the export and the module.

For `n = 10` the unsigned ceiling division produces 3. The
logical responsibilities of workgroups 0, 1 and 2 are
`[0,4)`, `[4,8)` and `[8,10)`. Rounding down loses two values.
Rounding up fixes coverage but creates a different obligation:
a real kernel must mask or shorten the final tile so it doesn't
touch positions 10 and 11. The empty fixture tests neither
loads nor masks. It lets you inspect the count in isolation.

## Microkernel argument type

The dialect defines one type:

- `!iree_codegen.null_pointer` is a pseudo null-pointer type. It is meant only for microkernel arguments and lowers to a null pointer.

The corresponding operation is `iree_codegen.null_pointer`, which produces a value of this type.

## Configuration attributes

The dialect contains many attributes because most of its meaning is configuration.

- `#iree_codegen.workgroup_mapping<x>`, `#iree_codegen.workgroup_mapping<y>`, and `#iree_codegen.workgroup_mapping<z>` map distributed loop dimensions to HAL workgroup ids. The `z` mapping can be delinearized with a secondary dimension.
- `#iree_codegen.local_mapping<n>` maps an `scf.forall` dimension to sequential local execution.
- `#iree_codegen.workgroup_local` is a memory space for per-workgroup local memory. CPU lowering can pack these allocations and report the required local memory size.
- `#iree_codegen.simple_target` is a basic target-info attribute, including optional maximum workgroup count.
- `#iree_codegen.vmvx_pipeline`, `#iree_codegen.transform_dialect_codegen`, `#iree_codegen.no_pipeline`, and `#iree_codegen.pass_pipeline<"...">` are pipeline selectors. The last one carries an MLIR textual pass pipeline.
- `#iree_codegen.translation_info` is attached to executable exports and says which pipeline, optional transform dialect spec, workgroup size, subgroup size, and configuration should be used.
- `#iree_codegen.lowering_config_level` describes one tiling level. `#iree_codegen.lowering_config_levels` groups levels. `#iree_codegen.lowering_config` carries the tiling configuration for an operation.
- `#iree_codegen.compilation_info` combines a lowering config and translation info for frontend or root operations before the data is propagated to executable exports.
- `#iree_codegen.export_config` lets pre-formed dispatches request a workgroup size.
- `#iree_codegen.rotate_rows` and `#iree_codegen.xor_shuffle` describe memory access swizzles used by `iree_codegen.swizzle_hint`.
- `#iree_codegen.symbolic_ukernel_provider` resolves microkernel implementations from nearby symbols.
- `#iree_codegen.ukernel_descriptor` identifies a microkernel by name and says whether it integrates at tensor, memref, or bitcode level.
- `#iree_codegen.denormal_fp_math` records denormal floating-point behavior such as none, preserve-sign flush, or positive-zero flush.
- `#iree_codegen.workgroup_scope` represents parallel execution across workgroups and can request linearized workgroup ids.
- `#iree_codegen.root_op` groups root operations for tuning constraints.
- `#iree_codegen.smt.int_knob` and `#iree_codegen.smt.one_of_knob` are placeholders for tunable parameters used by SMT-based tuning flows.

The dialect also defines the discardable operation attribute `iree_codegen.specialization_ranges`, which lets a root operation describe workload ranges for specialized kernel variants.

## Operation reference

::: {.op-index dialect="iree_codegen"}
:::

### `iree_codegen.query_tile_sizes`

`iree_codegen.query_tile_sizes` yields runtime tile sizes for a tensor type. It exists for targets where tile sizes cannot be fully resolved at compile time. The source notes VMVX as the current motivating case.

### `iree_codegen.extract_strided_metadata`

`iree_codegen.extract_strided_metadata` extracts a base buffer, offset, sizes, and strides from a strided memref. It is similar to upstream `memref.extract_strided_metadata`, but it deliberately does not fold away static offset or stride information. IREE keeps that link intact because later buffer binding optimizations may still need to update metadata consistently.

### `iree_codegen.fusion_barrier`

`iree_codegen.fusion_barrier` is a pure identity operation on a ranked tensor. It prevents fusion through the value. If a producer and consumer should not be fused, this operation gives the compiler an explicit boundary.

### `iree_codegen.swizzle_hint`

`iree_codegen.swizzle_hint` attaches a swizzle attribute to a tensor or memref view. It is best effort and affects direct users such as immediate loads or stores. It is not correctness-critical; if the swizzle cannot be applied, the compiler may effectively leave accesses unchanged.

### `iree_codegen.null_pointer`

`iree_codegen.null_pointer` creates a `!iree_codegen.null_pointer` value. It is intended for microkernel calls that need a null pointer argument.

### `iree_codegen.load_from_buffer`

`iree_codegen.load_from_buffer` loads a ranked tensor from a compatible strided memref. It is used around bufferization and microkernel paths where the compiler needs an explicit bridge from buffer storage back to tensor semantics.

### `iree_codegen.store_to_buffer`

`iree_codegen.store_to_buffer` stores a ranked tensor into a compatible strided memref. It is the matching bridge in the other direction.

### `iree_codegen.inner_tiled`

`iree_codegen.inner_tiled` represents an operation whose operands are viewed as outer loop dimensions plus inner intrinsic tiles. It is destination-style and can model tensor or vector semantics. The `kind` attribute describes the intrinsic tile, while the `semantics` attribute describes how strict the tile shape rules are and whether the operation has been distributed.

This operation is central for intrinsic-first lowering. For example, CPU or GPU encoding models can turn a matmul-like operation into `iree_codegen.inner_tiled` so later passes know the exact per-intrinsic tile structure.

### `iree_codegen.workgroup_count_hint`

`iree_codegen.workgroup_count_hint` records values that should influence the dispatch workgroup count. If several hints reach the same entry point, IREE uses the elementwise maximum across the hints. If fewer than three sizes are provided, the remaining dimensions default to one.

### `iree_codegen.index_hint`

`iree_codegen.index_hint` is a pure pass-through operation for index values. The hint attribute describes semantic behavior, such as an index being constant across a group of GPU lanes or incrementing across lanes. Optimization passes can use this information and then erase the operation.

### `iree_codegen.smt.constraints`

`iree_codegen.smt.constraints` holds SMT constraints for codegen configuration tuning. It targets a set of root operations, names a pipeline, carries a knobs dictionary, and has a region over problem dimensions represented as `!smt.int` block arguments. It has no runtime semantics and should be erased before normal lowering.

### `iree_codegen.smt.assert`

`iree_codegen.smt.assert` appears inside `iree_codegen.smt.constraints`. It asserts that an SMT boolean condition holds and carries a human-readable diagnostic string with optional integer arguments.

### `iree_codegen.dispatch_config`

`iree_codegen.dispatch_config` is a module-level operation that stores dispatch metadata and the workgroup-count computation for a function. It references the corresponding `func.func`, may record workgroup size, subgroup size, and workgroup local memory, and contains a region that yields exactly three index values for x, y, and z workgroup counts.

### `iree_codegen.smt.knob`

`iree_codegen.smt.knob` declares a named SMT integer constant inside a constraints region. Its name must match a knob attribute in the enclosing constraints dictionary.

### `iree_codegen.smt.lookup`

`iree_codegen.smt.lookup` performs an integer lookup from a sparse key-value table in SMT constraint IR. It is useful for deriving numeric values from enumerated choices, such as selecting dimensions from an MMA-shape index.

### `iree_codegen.yield`

`iree_codegen.yield` is the terminator used in regions owned by `iree_codegen` operations. In `iree_codegen.dispatch_config`, it yields the three workgroup-count values.

### `iree_codegen.ukernel.generic`

`iree_codegen.ukernel.generic` wraps computation that should be forwarded to a microkernel. It has input operands, output operands, optional additional operands, optional function definition attributes, and optional stride-dimension controls. After bufferization, memref operands lower to microkernel ABI arguments such as base pointer, offset, and strides.

## Interfaces

Several interfaces make the dialect extensible.

`PipelineAttrInterface` lets a pipeline attribute build an MLIR pass pipeline. This is how `#iree_codegen.pass_pipeline<"...">` and marker pipeline attributes participate in lowering.

`LoweringConfigAttrInterface` lets passes query tile sizes and tiling levels without depending on one concrete attribute implementation.

`TargetInfoAttrInterface` exposes target limits, such as maximum workgroup count.

`SwizzleAttrInterface` lets a swizzle attribute rewrite access offsets and report access element counts.

`UKernelProviderInterface` provides microkernel implementations. This can be symbolic through `#iree_codegen.symbolic_ukernel_provider` or backend-specific in other dialects.

`InnerTileDescAttrInterface` and `InnerTiledSemanticsAttrInterface` describe intrinsic tile layouts for `iree_codegen.inner_tiled`. They separate the invariant intrinsic description from lowering state such as opaque shape handling or distribution.

## Transformations and conversions

The following passes consume configuration at different stages. Check the dispatch before configuration, after selection, and again after translation to distinguish a missing decision from a decision the compiler has already used.

Configuration passes include `iree-codegen-materialize-user-configs`, `iree-codegen-lowering-config-interpreter`, `iree-codegen-reconcile-translation-info`, `iree-codegen-propagate-dispatch-config`, and `iree-codegen-strip-compilation-info`. These passes attach, interpret, propagate, reconcile, or remove configuration attributes such as `#iree_codegen.compilation_info`, `#iree_codegen.lowering_config`, and `#iree_codegen.translation_info`.

Dispatch configuration passes include `iree-codegen-create-dispatch-config`, `iree-codegen-resolve-workgroup-count-hints`, `iree-codegen-propagate-dispatch-size-bounds`, and `iree-codegen-specialize-exports`. These are the passes to inspect when `iree_codegen.dispatch_config` or `iree_codegen.workgroup_count_hint` affects the final executable export.

Tiling and vectorization passes include `iree-codegen-tile-and-distribute-to-workgroups-using-forall-op`, `iree-codegen-generic-vectorization`, `iree-codegen-materialize-vector-masking`, `iree-codegen-materialize-vector-tile-sizes`, `iree-codegen-vector-transfer-lowering`, and `iree-codegen-vectorize-memref-copy`. Backend-specific variants such as `iree-codegen-gpu-tile`, `iree-codegen-gpu-distribute`, `iree-llvmcpu-tile`, and `iree-llvmgpu-vector-distribute` consume the same style of configuration but lower toward different targets.

Bufferization and memref conversion passes include `iree-codegen-bufferize-dispatch-tensor-load-store`, `iree-codegen-iree-comprehensive-bufferize`, `iree-codegen-expand-strided-metadata`, `iree-codegen-fold-memref-alias-ops`, `iree-codegen-bufferize-copy-only-dispatches`, and `iree-codegen-convert-unsupported-float-to-int-buffers`. These are the passes where `iree_codegen.load_from_buffer`, `iree_codegen.store_to_buffer`, and `iree_codegen.extract_strided_metadata` become relevant.

Swizzle and hint passes include `iree-codegen-resolve-swizzle-hints`, `iree-codegen-absorb-swizzle-hint-to-alloc`, `iree-codegen-flatten-swizzle-hint-allocs`, `iree-codegen-reinsert-swizzle-hints`, and `iree-codegen-remove-index-hints`. They either apply hints to memory accesses or erase hints after the information has been consumed.

Microkernel passes include `iree-codegen-cpu-prepare-ukernels`, `iree-codegen-cpu-lower-to-ukernels`, `iree-codegen-lower-tensor-ukernels`, `iree-codegen-lower-memref-ukernels`, `iree-codegen-lower-bitcode-ukernels`, and `iree-codegen-lower-ukernel-ops-to-calls`. The path generally starts from a descriptor such as `#iree_codegen.ukernel_descriptor`, rewrites suitable operations into `iree_codegen.ukernel.generic`, then lowers that wrapper to calls or linked bitcode.

SMT and tuning passes include `iree-codegen-insert-smt-constraints`, `iree-codegen-convert-constraints-to-smt`, `iree-codegen-verify-smt-constraints`, `iree-codegen-link-tuning-specs`, and `iree-codegen-materialize-tuning-specs`. These passes use `iree_codegen.smt.constraints`, `iree_codegen.smt.knob`, `iree_codegen.smt.lookup`, and `iree_codegen.smt.assert` to describe and apply tunable codegen choices.

Target conversion passes include `iree-convert-to-llvm`, `iree-convert-to-nvvm`, `iree-convert-to-rocdl`, and `iree-convert-to-spirv`, along with target families such as `iree-llvmcpu-*`, `iree-llvmgpu-*`, and `iree-spirv-*`. Those are not all part of the Codegen dialect itself, but they are where Codegen's attributes and helper ops finally turn into target-specific IR.

## One matrix product, three policies

[product.mlir](../examples/ecosystem/product.mlir) multiplies
a `128x64` matrix by a `64x96` matrix. The result has 128 rows
and 96 columns, and every dot product has 64 terms. Use a
compiler with the corresponding targets enabled:

```bash
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host \
  --compile-to=executable-configurations -o cpu.mlir
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=cuda --iree-cuda-target=sm_80 \
  --compile-to=executable-configurations -o cuda.mlir
iree-compile examples/ecosystem/product.mlir \
  --iree-hal-target-backends=rocm --iree-rocm-target=gfx942 \
  --compile-to=executable-configurations -o rocm.mlir
```

At the entry point compare `translation_info`. In a 3.16.0rc20261225
compiler run here, the CPU used a double-tiling pipeline and
both GPUs used a tile-and-fuse pipeline. Now find the root
contraction, possibly written as `linalg.generic`, and compare
`lowering_config`. The same GPU pipeline made **different**
choices of workgroup, subgroup and reduction tiling. The
same pipeline name does not imply the same generated code.

Read the [CPU](iree-iree_cpu.md), [GPU](iree-iree_gpu.md)
and [ROCm](iree-rocm.md) chapters for the numbers behind
those choices. Exact strategies depend on the compiler and
target. Keep the original shapes, input element types, flags
and compiler revision alongside any tuning comparison. These
commands inspect compiler output; they do not benchmark a
device.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.td)
- [Additional operation definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.td)
- [Configuration attributes and interfaces](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.td)
- [Creating a configuration from an export](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/create_dispatch_config.mlir)
- [Returning the count calculation to the executable interface](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/propagate_dispatch_config.mlir)
- [How user configuration reaches the root operation](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/materialize_user_configs.mlir)
