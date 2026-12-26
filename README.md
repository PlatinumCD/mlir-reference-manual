# MLIR Reference Manual

![MLIR Reference Manual banner](assets/images/mlir-reference-manual-banner.png)

[**Read the manual**](https://www.cameronfdurbin.com/mlir-reference-manual/)

A beginner's guide to reading MLIR, running passes and understanding why a
compiler changes representations. Start with a conditional counter, then
follow the same decisions into tensor programs, device kernels and circuits.

- **Reading your first dump?** Try the [counter](chapters/introduction.md)
  and the [annotated operation](chapters/terminology/operation.md).
- **Writing a pass?** Build the [signed maximum example](chapters/terminology/pass.md),
  then compare [two pipeline orders](chapters/terminology/pass-pipeline.md).
- **Defining an operation?** Build [`picture.clip`](chapters/terminology/dialect.md#build-the-picture-dialect)
  and follow a pixel through verification, folding and
  [conversion to arithmetic](chapters/terminology/dialect-conversion.md#remove-the-last-picture-operation).
- **Looking up an operation?** Open the dialect chapter in the HTML manual.
  Search by name, field, trait, interface, effect or hook. Try `addui overflow`
  in [Arith](chapters/arith.md) or `verifyRegions` in [SCF](chapters/scf.md).
  The operation name links to its definition at the
  [documented revision](chapters/terminology/source-map.md).

## Book structure

[About](index.qmd), [Introduction](chapters/introduction.md),
[What Is MLIR?](chapters/what-is-mlir.md)

<details>
<summary>Terminology and core concepts (35 pages)</summary>

**MLIR Terminology and Core Concepts**

[Guide](chapters/terminology/index.md), [Operation](chapters/terminology/operation.md), [Dialect](chapters/terminology/dialect.md), [Value](chapters/terminology/value.md),
[Type](chapters/terminology/type.md), [Attribute](chapters/terminology/attribute.md), [Block](chapters/terminology/block.md), [Region](chapters/terminology/region.md),
[Module](chapters/terminology/module.md), [Symbol](chapters/terminology/symbol.md), [Function](chapters/terminology/function.md), [Trait](chapters/terminology/trait.md),
[Interface](chapters/terminology/interface.md), [Verification](chapters/terminology/verification.md), [Parsing and Printing](chapters/terminology/parsing-and-printing.md), [Custom Assembly Syntax](chapters/terminology/custom-assembly-syntax.md),
[Pass](chapters/terminology/pass.md), [Analysis](chapters/terminology/analysis.md), [Transformation](chapters/terminology/transformation.md), [Canonicalization](chapters/terminology/canonicalization.md),
[Folding](chapters/terminology/folding.md), [Rewrite Pattern](chapters/terminology/rewrite-pattern.md), [Pattern Rewriter](chapters/terminology/pattern-rewriter.md), [Dialect Conversion](chapters/terminology/dialect-conversion.md),
[Type Conversion](chapters/terminology/type-conversion.md), [Legality](chapters/terminology/legality.md), [Lowering](chapters/terminology/lowering.md), [Bufferization](chapters/terminology/bufferization.md),
[Shape Inference](chapters/terminology/shape-inference.md), [Side Effects](chapters/terminology/side-effects.md), [Memory Effects](chapters/terminology/memory-effects.md), [Symbol Table](chapters/terminology/symbol-table.md),
[Pass Pipeline](chapters/terminology/pass-pipeline.md), [Tooling](chapters/terminology/tooling.md), [Source Location and Source Maps](chapters/terminology/source-map.md)

</details>

### Upstream MLIR

**Core IR Structure**

[`builtin`](chapters/builtin.md), [`func`](chapters/func.md), [`cf`](chapters/cf.md), [`scf`](chapters/scf.md),
[`index`](chapters/index-dialect.md)

**Basic Computation**

[`arith`](chapters/arith.md), [`math`](chapters/math.md), [`complex`](chapters/complex.md), [`ub`](chapters/ub.md)

**Tensor, Shape, and Memory**

[`tensor`](chapters/tensor.md), [`memref`](chapters/memref.md), [`bufferization`](chapters/bufferization.md), [`shape`](chapters/shape.md),
[`sparse_tensor`](chapters/sparse_tensor.md), [`quant`](chapters/quant.md), [`ptr`](chapters/ptr.md), [`dlti`](chapters/dlti.md)

**Structured Computation and Optimization**

[`affine`](chapters/affine.md), [`linalg`](chapters/linalg.md), [`vector`](chapters/vector.md)

**ML and Model-Level IR**

[`tosa`](chapters/tosa.md), [`ml_program`](chapters/ml_program.md)

**Parallelism, Accelerators, and Distributed Compute**

[`async`](chapters/async.md), [`gpu`](chapters/gpu.md), [`acc`](chapters/acc.md), [`omp`](chapters/omp.md),
[`mpi`](chapters/mpi.md), [`shard`](chapters/shard.md)

**Rewrite, Transform, and Metaprogramming**

[`transform`](chapters/transform.md), [`pdl`](chapters/pdl.md), [`pdl_interp`](chapters/pdl_interp.md), [`irdl`](chapters/irdl.md),
[`smt`](chapters/smt.md)

**Target and Lowering Dialects**

[`llvm`](chapters/llvm.md), [`spirv`](chapters/spirv.md), [`emitc`](chapters/emitc.md), [`wasmssa`](chapters/wasmssa.md)

**GPU Vendor and Hardware Dialects**

[`nvgpu`](chapters/nvgpu.md), [`nvvm`](chapters/nvvm.md), [`amdgpu`](chapters/amdgpu.md), [`rocdl`](chapters/rocdl.md),
[`xegpu`](chapters/xegpu.md), [`xevm`](chapters/xevm.md)

**CPU and Architecture-Specific Dialects**

[`x86`](chapters/x86.md), [`arm_neon`](chapters/arm_neon.md), [`arm_sve`](chapters/arm_sve.md), [`arm_sme`](chapters/arm_sme.md),
[`vcix`](chapters/vcix.md)

### External projects

[The External MLIR Ecosystem](chapters/external-ecosystem.md) connects
ONNX-MLIR, torch-mlir, StableHLO, IREE, CIRCT, Intel IMEX and MLIR-DaCe to
the upstream concepts. Each project uses its own tools.

**Frontend and Model Dialects**

[`onnx`](chapters/onnx-mlir-onnx.md), [`krnl`](chapters/onnx-mlir-krnl.md), [`zhigh`](chapters/onnx-mlir-zhigh.md), [`zlow`](chapters/onnx-mlir-zlow.md),
[`torch`](chapters/torch-mlir-torch.md), [`torch_c`](chapters/torch-mlir-torch_c.md), [`tm_tensor`](chapters/torch-mlir-tm_tensor.md), [`stablehlo`](chapters/stablehlo-stablehlo.md),
[`chlo`](chapters/stablehlo-chlo.md), [`vhlo`](chapters/stablehlo-vhlo.md), [`interpreter`](chapters/stablehlo-interpreter.md), [`check`](chapters/stablehlo-check.md)

**IREE Compiler and Runtime Dialects**

[`flow`](chapters/iree-flow.md), [`stream`](chapters/iree-stream.md), [`hal`](chapters/iree-hal.md), [`vm`](chapters/iree-vm.md),
[`util`](chapters/iree-util.md), [`iree_codegen`](chapters/iree-iree_codegen.md), [`iree_gpu`](chapters/iree-iree_gpu.md), [`iree_cpu`](chapters/iree-iree_cpu.md),
[`iree_encoding`](chapters/iree-iree_encoding.md), [`iree_linalg_ext`](chapters/iree-iree_linalg_ext.md), [`iree_tensor_ext`](chapters/iree-iree_tensor_ext.md), [`iree_vector_ext`](chapters/iree-iree_vector_ext.md),
[`iree_map`](chapters/iree-iree_map.md), [`rocm`](chapters/iree-rocm.md), [`iree_hexagon`](chapters/iree-iree_hexagon.md), [`vmvx`](chapters/iree-vmvx.md),
[`pcf`](chapters/iree-pcf.md), [`check`](chapters/iree-check.md), [`hal_inline`](chapters/iree-hal_inline.md), [`hal_loader`](chapters/iree-hal_loader.md),
[`io_parameters`](chapters/iree-io_parameters.md)

**Hardware and Circuit Dialects**

[The CIRCT Dialect Ecosystem](chapters/circt-ecosystem.qmd), [`hw`](chapters/circt-hw.md), [`comb`](chapters/circt-comb.md), [`seq`](chapters/circt-seq.md),
[`sv`](chapters/circt-sv.md), [`firrtl`](chapters/circt-firrtl.md), [`chirrtl`](chapters/circt-chirrtl.md), [`moore`](chapters/circt-moore.md),
[`llhd`](chapters/circt-llhd.md), [`calyx`](chapters/circt-calyx.md), [`handshake`](chapters/circt-handshake.md), [`pipeline`](chapters/circt-pipeline.md),
[`datapath`](chapters/circt-datapath.md), [`fsm`](chapters/circt-fsm.md), [`verif`](chapters/circt-verif.md), [`sim`](chapters/circt-sim.md),
[`interop`](chapters/circt-interop.md), [`systemc`](chapters/circt-systemc.md), [`esi`](chapters/circt-esi.md), [`axi4`](chapters/circt-axi4.md),
[`msft`](chapters/circt-msft.md), [`om`](chapters/circt-om.md), [`dc`](chapters/circt-dc.md), [`dbg`](chapters/circt-dbg.md),
[`probe`](chapters/circt-probe.md), [`arc`](chapters/circt-arc.md), [`ltl`](chapters/circt-ltl.md), [`pir`](chapters/circt-pir.md),
[`rtg`](chapters/circt-rtg.md), [`rtgtest`](chapters/circt-rtgtest.md), [`ssp`](chapters/circt-ssp.md), [`synth`](chapters/circt-synth.md),
[`emit`](chapters/circt-emit.md), [`hwarith`](chapters/circt-hwarith.md), [`kanagawa`](chapters/circt-kanagawa.md), [`loopschedule`](chapters/circt-loopschedule.md)

**Array, Data-Centric, and HPC Extensions**

[`ndarray`](chapters/imex-ndarray.md), [`region`](chapters/imex-region.md), [`distruntime`](chapters/imex-distruntime.md), [`gpux`](chapters/imex-gpux.md),
[`sdfg`](chapters/mlir-dace-sdfg.md)

## Preview and build

Install [Quarto](https://quarto.org/). The operation data is checked in;
reading or rendering the book does not require LLVM or the external projects.

```bash
quarto preview
```

To render into `_book/` and check pages, search entries, links, examples
and operation lookups, run:

```bash
quarto render
python3 reference/check.py
```

[The publishing workflow](.github/workflows/pages.yml) builds, checks and
publishes the site on pushes to `master`.

## Run the examples

With `mlir-opt` and `mlir-runner` from the same LLVM build on your path:

```bash
bash examples/check.sh
```

The script checks diagnostics, a dynamically defined operation, bytecode
and control flow before running three programs. Expect `42`, `1` and `17`.
Add `--all` to verify the other upstream inputs; this requires
`mlir-translate` and the dialects at the [source revision](chapters/terminology/source-map.md).
[Tooling](chapters/terminology/tooling.md) explains what each check tests.
The C++ labs in [maximum/](examples/maximum) and [picture/](examples/picture)
each include their own CMake project and test script.
Examples in [circt/](examples/circt) and [ecosystem/](examples/ecosystem)
need the tools named in their chapters.

## Maintain the reference

- [`_quarto.yml`](_quarto.yml) sets the chapter order. Edit the sources in
  [chapters/](chapters) and [index.qmd](index.qmd), not the generated HTML.
- [sources.json](reference/sources.json) pins each repository, revision
  and TableGen input. [operations.lua](reference/operations.lua) reads the
  snapshot at render time. The names and fields remain available without
  JavaScript.
- To regenerate [operations.json](reference/operations.json), use Node.js,
  Git and clean checkouts matching the configured directories and commits.
  The LLVM build needs `bin/llvm-tblgen` and the generated MLIR headers,
  including the named Linalg operation definitions.

```bash
MLIR_REPOS=/path/to/checkouts LLVM_BUILD=/path/to/llvm-build \
  node reference/generate.mjs
```

After changing revisions, check the operation diff, update the
[source guide](chapters/terminology/source-map.md) and rerun the affected
examples with the project's own driver. A successful render only checks
the manual, not the behavior of a different compiler version.
