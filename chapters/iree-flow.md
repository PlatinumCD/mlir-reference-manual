# IREE `flow` Dialect

How many times does the host need to ask a device to do work
for the [channel bias](../examples/ecosystem/channel-bias.mlir)?
The input has a broadcast and an addition. It is natural to count
two operations and predict two launches, with a temporary array
between them. IREE can do the job with **one** dispatch and no
separate broadcast result crossing the dispatch boundary.

The Flow dialect lets you see IREE's answer while the program
still has tensor types. It separates the code that **requests**
a piece of work from the code that **implements** it. Use this
stage to investigate fusion and the amount of data crossing
between pieces of work. Use [Stream](iree-stream.md) to ask
where the storage comes from and when it is safe to use.

## Compare two stops on the same compilation

These chapters use `iree-compile` with the portable
[VMVX](iree-vmvx.md) backend and a build with StableHLO input.
Each command starts from the same **original file**. The output
of one stop isn't the input to the next.

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=input -o input.mlir
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=flow -o flow.mlir
```

In `input.mlir` find the two `linalg.generic` bodies. The first
reads the length-three vector and yields each entry across two
rows. The second adds that expanded value to the matrix. In
`flow.mlir` search from the bottom up:

1. `util.func public @bias` imports the two arguments. The host
   side of the computation now has one `flow.dispatch` taking
   `tensor<2x3xf32>` and `tensor<3xf32>` and returning
   `tensor<2x3xf32>`. No second matrix is passed in for the bias.
2. Follow the nested symbol reference, written like
   `@container::@entry`. The first name identifies a
   `flow.executable`; the second selects an exported entry
   inside it. A similar name in a different container need not
   refer to the same code.
3. In the nested module find the implementation of that entry.
   It has two read-only [dispatch tensors](iree-iree_tensor_ext.md)
   and one write-only destination. The host sees a returned
   tensor, while the device code stores to its assigned output.
4. Inside the fused `linalg.generic`, the map for the bias is
   `(d0,d1) -> (d1)`. This missing row index accounts for the
   entire broadcast. The scalar body now needs just an add.

Take `[1,2]` as a check. The maps select matrix element `[1,2]`
and bias element `[2]`. With the [bridge inputs](external-ecosystem.md)
the store must make 36 visible in the last position. Fusion
changed the implementation but left this test unchanged.

## Don't count workgroups by counting dispatches

Find `flow.executable.export`. Its count region returns three
indices for the launch grid. The VMVX dump uses
`iree_tensor_ext.dispatch.workgroup_count_from_slice` as a
placeholder for a later decision. One dispatch site does not
mean one workgroup, six workgroups, or one physical core. Even
a single site inside a loop can run many times. To measure
launch overhead, first find the sites here, then check the
runtime execution count.

## Reading a dispatch signature

Flow is based on value semantics at the boundaries. A `flow.dispatch` consumes tensor values and produces tensor values. Inside a `flow.dispatch.workgroups` body, those tensors are represented as dispatch tensors that can be loaded and stored by workgroups. This split lets the outer program remain SSA-like and easy to analyze while the inner dispatch body can model tiled parallel execution.

Dynamic dimensions are explicit. Many Flow ops carry dynamic dimension operands next to tensor values. This is why you will often see syntax like `tensor<?xf32>{%d0}`. The tensor type says the rank and static parts; the dynamic dimension operands say the actual runtime sizes.

Workgroup count is also explicit but not always fully resolved in Flow. A dispatch has a workload list, and an executable export can have a workgroup-count region that computes the final X, Y, Z grid. Backends may later specialize or lower that computation according to device information.

Flow also represents memory and placement hints at a tensor level. Operations such as `flow.tensor.barrier`, `flow.tensor.transfer`, and `flow.tensor.encode` do not allocate buffers directly, but they communicate scheduling, affinity, and layout constraints that later stages must respect.

## Operation reference

::: {.op-index dialect="flow"}
:::

The 41 Flow operations are grouped by the roles they play before and after outlining.

### Dispatch and Executable Ops

- `flow.dispatch.region` groups operations before final dispatch outlining. It is a lightweight fusion container that can capture values from the surrounding scope.
- `flow.dispatch.workgroups` represents executable work over a three-dimensional workgroup grid. It is isolated from above, so its inputs and outputs are explicit.
- `flow.dispatch` calls one or more outlined executable entry points from the host-side Flow program.
- `flow.dispatch.workgroup.id` reads the current workgroup's X, Y, or Z index inside a dispatch body.
- `flow.dispatch.workgroup.count` reads the total number of workgroups in a grid dimension.
- `flow.dispatch.workgroup.size` reads the symbolic workgroup size for a grid dimension.
- `flow.dispatch.tie_shape` ties runtime dynamic dimensions to a dispatch tensor argument.
- `flow.return` terminates `flow.dispatch.region` and `flow.dispatch.workgroups` regions.
- `flow.executable` contains outlined dispatch code that can later be lowered to target-specific executable forms.
- `flow.executable.export` defines a callable entry point inside a `flow.executable`, including the workgroup-count calculation.
- `flow.executable_end` is the terminator for a `flow.executable` body.

These are the operations that make Flow recognizable. A program with only tensor utilities is not really in the dispatch-planning stage yet. A program with `flow.dispatch.region`, `flow.dispatch.workgroups`, or `flow.dispatch` is showing how IREE is partitioning work.

### Streamable Call Ops

- `flow.func` declares an external streamable function with tensor-shaped inputs and results.
- `flow.call` calls a `flow.func` while preserving shape and tied-result information.

These operations model host or external calls that fit into the asynchronous stream model. They are less common than dispatches in ordinary compute-heavy code, but they matter when the compiler must call an external implementation while keeping tensor dataflow explicit.

### Tensor Ops

- `flow.tensor.constant` creates a tensor constant.
- `flow.tensor.dynamic_constant` creates a constant-like tensor with a dynamic result shape, mainly for testing and benchmarking dynamic shape behavior.
- `flow.tensor.tie_shape` ties dynamic dimensions to a tensor value.
- `flow.tensor.reshape` changes tensor shape without changing contents.
- `flow.tensor.bitcast` reinterprets tensor contents with a different element type or shape, while preserving total serialized size.
- `flow.tensor.load` reads an element or vector from a tensor.
- `flow.tensor.store` returns a tensor with an element updated.
- `flow.tensor.alloca` creates a transient tensor allocation with undefined contents. The source notes that this disables many allocation optimizations and usually indicates an undesirable lowering.
- `flow.tensor.empty` creates a tensor with undefined contents but without forcing the same allocation behavior as `flow.tensor.alloca`.
- `flow.tensor.splat` fills a tensor with one scalar value.
- `flow.tensor.clone` clones a tensor.
- `flow.tensor.encode` changes a tensor to an encoded layout or representation.
- `flow.tensor.barrier` prevents fusion or scheduling across a target affinity boundary.
- `flow.tensor.transfer` transfers a tensor to a target, inserting copies later if required.
- `flow.tensor.slice` extracts a tensor subregion.
- `flow.tensor.update` updates a tensor subregion with another tensor.
- `flow.tensor.trace` emits runtime tracing for tensor values.

These ops are the value-semantic tensor vocabulary of Flow. They are close to MLIR's tensor dialect, but they carry the extra shape, affinity, and IREE lowering semantics needed by the dispatch pipeline.

### Parameter Ops

- `flow.parameter.load` loads a tensor from a parameter archive or parameter source.
- `flow.parameter.write` writes a tensor to a parameter archive or parameter target and returns the tensor to preserve dataflow dependencies.

These are important for model weights and other externally stored parameter data. They let IREE keep parameter movement in the IR instead of treating it as an invisible runtime side effect.

### Channel and Collective Ops

- `flow.channel.default` gets the default collective communication channel.
- `flow.channel.split` splits a channel into subgroups.
- `flow.channel.rank` returns the local rank in a channel.
- `flow.channel.count` returns the number of participants in a channel.
- `flow.collective.all_gather` gathers values from all ranks and concatenates them.
- `flow.collective.all_reduce` reduces values across ranks.
- `flow.collective.all_to_all` exchanges values across ranks.
- `flow.collective.reduce_scatter` reduces and scatters results back to ranks.
- `flow.collective.send_recv` models grouped send and receive communication.

These operations show that Flow is not only about single-device kernels. It can also represent distributed or multi-participant tensor communication before later lowering maps those operations to stream/runtime mechanisms.

## Transformations and conversions

Two groups of passes shape the dispatch boundary.

DispatchCreation groups tensor computations, then makes their inputs, outputs and workgroup structure explicit.

- `iree-dispatch-creation-fusion-preprocessing` prepares IR for fusion.
- `iree-dispatch-creation-bitcast-unsupported-element-types` inserts Flow bitcasts around dispatch boundaries for element types unsupported by HAL.
- `iree-dispatch-creation-bubble-up-expand-shapes` moves reshape operations to improve fusion opportunities.
- `iree-dispatch-creation-insert-tensor-barriers` inserts compute-region barriers.
- `iree-dispatch-creation-remove-tensor-barriers` removes those barriers after they have served their purpose.
- `iree-dispatch-creation-elementwise-op-fusion` fuses elementwise tensor computations.
- `iree-dispatch-creation-fold-reshapes-into-tensor-barriers` controls reshape propagation around barriers.
- `iree-dispatch-creation-fold-unit-extent-dims` folds unit dimensions at module scope.
- `iree-dispatch-creation-fold-unit-extent-dims-for-func` folds unit dimensions inside a function.
- `iree-dispatch-creation-fuse-horizontal-contractions` combines related contraction operations that share a compatible left-hand side.
- `iree-dispatch-creation-fuse-multi-use-elementwise-producer` fuses elementwise producers even when they have multiple uses.
- `iree-dispatch-creation-sink-reshapes` moves reshapes toward consumers to enable fusion.
- `iree-dispatch-creation-split-reduction-ops` splits reductions to increase parallelism.
- `iree-dispatch-creation-tensor-pad-to-tensor-insert-slice` rewrites `tensor.pad` into fill plus insert-slice form.
- `iree-dispatch-creation-transpose-generic-ops` transposes generic linalg loop structure.
- `iree-dispatch-creation-form-scalar-dispatches` forms dispatch regions for scalar computations.
- `iree-dispatch-creation-form-dispatch-regions` creates `flow.dispatch.region` around root tensor computations.
- `iree-dispatch-creation-clone-producers-into-dispatch-regions` clones producers into dispatch regions before isolation.
- `iree-dispatch-creation-collapse-dimensions` collapses dimensions inside dispatch regions and hoists reshape work.
- `iree-dispatch-creation-hoist-uniform-scalar-compute` hoists scalar computation out of dispatch regions when it is uniform.
- `iree-dispatch-creation-set-split-reduction-sizes` annotates split-reduction choices.
- `iree-dispatch-creation-form-split-reduction-dispatches` builds dispatches for split reductions.
- `iree-dispatch-creation-annotate-data-tiling-hints` adds data-tiling hints to eligible linalg operations.
- `iree-dispatch-creation-set-encoding` introduces tensor encodings for Flow dispatch regions.
- `iree-dispatch-creation-hoist-encoding-ops` hoists encoding operations out of Flow dispatch regions.
- `iree-dispatch-creation-fuse-encoding-ops-into-dispatch-regions-pass` fuses encoding operations into producer dispatch regions or forms new dispatches.
- `iree-dispatch-creation-propagate-encodings` propagates encodings through other tensor operations.
- `iree-dispatch-creation-convert-encoding-to-flow` converts top-level encoding operations to Flow operations.
- `iree-dispatch-creation-convert-dispatch-regions-to-workgroups` rewrites `flow.dispatch.region` into `flow.dispatch.workgroups`.
- `iree-dispatch-creation-convert-tensor-to-flow` converts tensor operations to `flow.tensor.*` operations.
- `iree-dispatch-creation-materialize-default-workgroup-count-region` creates default workgroup-count regions for dispatch workgroups.

The Flow transformation pipeline then cleans up, outlines, annotates, and prepares the IR for Stream lowering.

- `iree-verify-input-legality` checks that IR entering Flow is legal for the pipeline.
- `iree-top-level-scf-to-cfg` converts top-level SCF constructs to CFG form where needed.
- `iree-flow-initialize-empty-tensors` initializes empty tensors to either zero or uninitialized allocations.
- `iree-flow-capture-dynamic-dims` captures dynamic dimensions required by dispatch operands, results, and control flow.
- `iree-flow-canonicalize` applies Flow-specific canonicalization.
- `iree-flow-convert-to-flow` is a test-oriented conversion pass that applies tensor-to-Flow patterns.
- `iree-flow-outline-dispatch-externs` outlines external dispatches into executable structures.
- `iree-flow-outline-dispatch-regions` outlines `flow.dispatch.workgroups` into `flow.executable` and replaces them with `flow.dispatch`.
- `iree-flow-annotate-dispatches` annotates executable dispatches based on their contents.
- `iree-flow-insert-debug-target-at-ordinal` inserts debug or trace targets by dispatch ordinal.
- `iree-flow-insert-debug-target-at-symbol` inserts debug or trace targets by dispatch symbol.
- `iree-flow-deduplicate-executables` deduplicates equivalent executables.
- `iree-flow-export-benchmark-funcs-pass` exports benchmark functions for entry points and dispatch executables.
- `iree-flow-inject-dispatch-tracing` traces dispatch inputs and outputs.
- `iree-flow-inject-tensor-tracing` inserts tensor tracing for annotated operations.
- `iree-flow-cleanup-tensor-shapes` removes remaining Flow tensor shape metadata after lowering.
- `iree-flow-outline-constants` outlines tensor constants into module-level globals.
- `iree-flow-replicate-globals-per-affinity` specializes globals for different affinities.
- `iree-flow-dump-dispatch-graph-pass` dumps a Graphviz view of dispatch dataflow and control flow.

The downstream conversion is handled by the Stream phase. The pass `iree-stream-conversion` converts supported input dialects, including `flow`, into the `stream` dialect. The implementation populates Flow-to-Stream conversion patterns for Flow tensor operations, parameters, channels, collectives, dispatches, executable ops, calls, workgroup information ops, and returns.

Flow also provides two transform-dialect extension operations:

- `transform.iree.forall_to_flow` rewrites `scf.forall` to `flow.dispatch.workgroups`.
- `transform.iree.region_to_workgroups` rewrites `flow.dispatch.region` to `flow.dispatch.workgroups`.

These are not `flow.*` operations, but they are important if you are using MLIR's transform dialect to script or control IREE dispatch formation.

## Change the question without changing the inputs

Compile [row-totals.mlir](../examples/ecosystem/row-totals.mlir),
which consumes the bias sum in a reduction.

```bash
iree-compile examples/ecosystem/row-totals.mlir \
  --iree-hal-target-backends=vmvx --compile-to=flow -o row-flow.mlir
```

In the tested configuration, this also becomes one dispatch.
The interesting change is **inside** it. Look for one parallel
and one reduction iterator, an add that forms the biased value
and another that accumulates it. The host receives only two
numbers, not six. If an application also returns the biased
matrix, it must preserve all six elements for that additional
user. Reusing the same fusion plan is no longer an automatic
win. Recomputing a cheap expression and storing an intermediate
have different costs.

For a second comparison, compile
[dynamic-add.mlir](../examples/ecosystem/dynamic-add.mlir):

```bash
iree-compile examples/ecosystem/dynamic-add.mlir \
  --iree-hal-target-backends=vmvx --compile-to=flow -o dynamic-flow.mlir
```

The shape is now `tensor<?xf32>`. Find the braces next to each
tensor type on the dispatch line. They carry the runtime length.
Trace the result length back to an input rather than guessing
it from the symbol name. The two arrays must still have equal
lengths for the source addition. A pair of question marks in
the source type is not itself a proof of equality. Next, follow
how that dynamic length becomes a byte count in
[Stream](iree-stream.md).

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Flow/IR/FlowOps.td)
- [Elementwise fusion choices](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/DispatchCreation/ElementwiseOpFusion.cpp)
- [From captures to explicit workgroup operands](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/DispatchCreation/ConvertDispatchRegionsToWorkgroups.cpp)
- [Before and after executable outlining](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Flow/Transforms/test/outline_dispatch_regions.mlir)
- [How two dispatch sites can share code](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Flow/Transforms/test/deduplicate_executables.mlir)
