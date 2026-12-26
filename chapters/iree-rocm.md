# IREE `rocm` Dialect

A GPU target can change how the compiler implements an operation without
changing the operation itself. Suppose you are comparing two builds of the
same matrix multiplication. One carries a reference to a tuning file you
never wrote. Why is it there? Does that mean the compiler used a special
matrix kernel?

IREE's `rocm` dialect lets the AMD GPU backend attach **available choices**
to the target. A tuning module contains rules for choosing configurations.
A microkernel provider knows how to supply a particular implementation of
a small computation. Seeing either on a target is different from seeing a
rule match a particular dispatch. Check the target first, then the dispatch,
then the generated code.

## One multiplication, two targets

Use [product.mlir](../examples/ecosystem/product.mlir), which multiplies
two `f32` matrices of shapes `128x64` and `64x96`. From the manual root,
stop the compiler just after it has configured the executable. This is
a **cross-compilation** experiment; you do not need either GPU to inspect
the output. You do need `rocm` in `iree-compile --iree-hal-list-target-backends`.

```bash
for arch in gfx942 gfx90a; do
  iree-compile examples/ecosystem/product.mlir \
    --iree-hal-target-backends=rocm --iree-rocm-target="$arch" \
    --compile-to=executable-configurations -o "$arch.mlir"
  grep -oE '#rocm\.builtin\.tuning_module<[^>]+>|workgroup_size = \[[^]]+\]' \
    "$arch.mlir" | sort -u
done
```

For this example the `gfx942` file contains a reference to
`iree_default_tuning_spec_gfx942.mlir`. The `gfx90a` file does not
contain a `rocm.builtin.tuning_module`. Yet the matmul dispatch in
**both** files uses a `[256, 1, 1]` workgroup and a subgroup size of
64. That is four subgroups per workgroup. The absence of this tuning
attribute does not mean the backend failed to pick a configuration.
Nor does an identical workgroup size establish that two targets will
execute the same instructions or take the same time.

The target, the chosen work distribution and the implementation each
answer a different debugging question:

| Evidence in a dump | What you can infer |
|---|---|
| `#hal.executable.target<"rocm", ...>` | Which backend must produce a device binary |
| `#rocm.builtin.tuning_module<...>` | Which embedded rules are available by default |
| `translation_info` on the function | Which lowering pipeline and workgroup settings were selected |
| An actual call or embedded kernel body | Which implementation is used along that path |

Use [IREE GPU](iree-iree_gpu.md) to understand the tile and subgroup
decisions. Later, [ROCDL](rocdl.md) describes target operations such as
intrinsics. Neither is a synonym for these backend attributes.

## Attribute reference

This dialect defines attributes but no operations. You will find these names after a `#`, often inside a HAL target dictionary.

`#rocm.builtin.tuning_module<"...">` references an embedded MLIR tuning module. The filename mirrors files under IREE's ROCM builtin tuning directory, such as `iree_default_tuning_spec_gfx942.mlir`. The attribute implements IREE's stored-module interface, so a later pass can ask for the referenced module and get a parsed `module` operation. The dialect caches parsed builtin modules so repeated access does not repeatedly parse the same text.

`#rocm.ukernel_provider` is the provider for bitcode-style ROCM microkernels. It implements IREE's ukernel provider interface and knows how to replace selected high-level ukernel descriptors with `iree_codegen.ukernel.generic` operations. In this revision, the implementation handles argmax ukernels and a multi-MMA MFMA integer ukernel. These become calls into embedded AMDGPU bitcode with `vm.import.module = "rocm"`.

`#rocm.tensor_ukernel_provider` is the provider for MLIR tensor-based ROCM microkernels. Instead of selecting an external bitcode symbol, it can look up a private MLIR function and use it as the implementation for a tensor ukernel. It also implements data-layout selection for ukernels by matching element types, iteration sizes, target architecture, and supported MMA intrinsics.

`#rocm.ukernel_info<...>` is metadata attached to built-in MLIR ukernel functions. Its `match` dictionary describes when a ukernel applies. Common keys include element `types`, target `archs`, and `iteration_sizes_constraints`. The attribute also has an optional MMA-like layout attribute, such as an IREE GPU data-tiled MMA layout, and a `benefit` used when multiple ukernels match.

`#rocm.ukernel_iteration_size_constraint<...>` is a helper attribute used inside `#rocm.ukernel_info`. It can constrain one iteration dimension by index, minimum size, maximum size, or divisibility. For example, a matmul ukernel can require that the M dimension be at least a certain size and divisible by 64. These constraints keep the tensor ukernel provider from selecting a microkernel whose shape assumptions do not fit the actual operation.

## Basic IR Shape

A typical place to see the dialect is on a HAL executable target:

```mlir
#executable_target = #hal.executable.target<"rocm", "rocm-hsaco-fb", {
  iree_codegen.default_tuning_spec =
    #rocm.builtin.tuning_module<"iree_default_tuning_spec_gfx942.mlir">,
  iree_codegen.ukernel_provider = #rocm.ukernel_provider,
  ukernels = "all"
}>
```

The `hal.executable.target` says that this executable variant targets the ROCM backend. The format string says how the compiled executable will be represented. The configuration dictionary carries codegen information. The `rocm` attributes are part of that dictionary, so they are visible to normal MLIR passes.

The dialect also has built-in dependencies on AMDGPU, bufferization, GPU, IREE TensorExt, IREE Util, ROCDL, and vector. Those dependencies are loaded because embedded ROCM builtin modules and ukernels may contain operations from those dialects.

## Builtin Modules

The ROCM dialect owns an embedded data directory for builtins. During dialect initialization, it registers several groups of embedded files:

```text
default tuning specs
specialization PDL patterns
MLIR ukernel PDL patterns
MLIR ukernel implementations
```

The builtin tuning spec path is used by `#rocm.builtin.tuning_module`. The specialization and ukernel pattern files are parsed by the ROCM PDL-pattern passes. The MLIR ukernel implementation files contain `util.func` operations with `#rocm.ukernel_info` metadata.

This design lets IREE ship target knowledge inside the compiler. The user does not need to manually write a transform module for every common AMD GPU target. If a matching embedded tuning spec or ukernel pattern exists, the ROCM target backend can attach and apply it automatically.

## Microkernel Selection

ROCM supports two related microkernel paths.

The first path is bitcode ukernels. A linalg or IREE codegen operation can carry an `iree_codegen.ukernel` descriptor whose implementation is bitcode. The `#rocm.ukernel_provider` can lower supported descriptors to `iree_codegen.ukernel.generic` operations. The concrete examples in this revision include AMDGPU argmax variants for `f16`, `bf16`, and `f32` inputs with `i32` or `i64` indices, plus a multi-MMA MFMA `i8` to `i32` ukernel.

The second path is tensor ukernels. These are MLIR functions embedded with the compiler. PDL patterns can annotate matching contractions with tensor ukernel descriptors, and the driver pass can then embed the required private `util.func` into the module. The tensor provider can select a data-tiled layout by scanning the built-in ukernel functions, reading their `#rocm.ukernel_info`, checking element types and shape constraints, and verifying that the target GPU supports the required MMA intrinsic.

The implication is that `rocm` is not just a naming layer. It participates in choosing whether a high-level operation stays generic, gets a specialized lowering configuration, becomes a bitcode ukernel call, or gets replaced by an embedded tensor-level ukernel implementation.

## Transformations and Passes

The dialect registers these ROCM-specific passes:

```text
iree-rocm-apply-builtin-pdl-patterns
iree-rocm-apply-builtin-pdl-patterns-driver
```

`iree-rocm-apply-builtin-pdl-patterns` is a function-like interface pass. It takes a list of target names and can enable specialization patterns, tensor ukernel patterns, or both. When specialization is enabled, it looks for builtin files named like `specialization_patterns_<target>.mlir`. When tensor ukernels are enabled, it filters embedded builtin names for files such as `ukernel_patterns_gfx942.mlir` and `ukernel_patterns_gfx950.mlir`.

Those builtins are PDL modules. The pass parses them, registers native constraints and rewrite hooks, and applies the resulting patterns greedily. The native helpers can check whether an operation has an attribute, match contraction-like linalg operations, test dimension bounds, test divisibility, test products of dimensions, and annotate operations in place. In practice, these patterns can add attributes such as `iree_codegen.specialization_ranges`, `iree_codegen.ukernel`, `compilation_info`, and an internal `rocm.builtin_name` marker.

`iree-rocm-apply-builtin-pdl-patterns-driver` is a module pass. It reads the GPU target attribute from the module, runs the function-level builtin PDL pass for that target architecture, then embeds any required MLIR ukernel implementations. It searches for operations annotated with `rocm.builtin_name` and an IREE ukernel descriptor, loads the referenced builtin module, finds the named ukernel function, moves that function into the current module, makes it private, and removes the temporary marker.

The driver is important because matching a tensor ukernel is not enough. The implementation function must also be present in the module before later lowering can replace the annotated operation with a call.

## Target Backend Flow

Most ROCM behavior is wired through IREE's HAL target backend rather than through operations owned by the `rocm` dialect. The backend registers a target backend named `rocm` and target devices named `hip` and `amdgpu`.

The main option is `--iree-rocm-target`, with values such as `gfx942` or product and architecture aliases normalized by IREE GPU target utilities. `--iree-rocm-target-features` accepts explicit `+sramecc`, `-sramecc`, `+xnack`, or `-xnack` feature choices. The backend builds AMDGPU target IDs by appending those feature suffixes to the architecture when it needs an AMDGPU container target string.

When the backend creates a default executable target, it usually produces a `#hal.executable.target<"rocm", ...>` attribute. For legacy HIP device IDs, the format is `rocm-hsaco-fb`. In AMDGPU container mode, the format can be the AMDGPU target ID. If the SPIR-V path is enabled, the format is `rocm-spirv-fb`.

The backend adds IREE GPU target information to the configuration dictionary, may attach an encoding layout resolver, may attach a default ROCM tuning module, records the `ukernels` option, and adds either `#rocm.ukernel_provider` or `#rocm.tensor_ukernel_provider` when the corresponding ukernel features are enabled.

During configuration, the backend can run builtin PDL patterns for runtime specialization and tensor ukernels. It then runs common IREE GPU codegen configuration, materializes tuning specs, materializes user configs, and selects the LLVM GPU lowering strategy. During translation, it runs the LLVM GPU codegen pipeline in ROCM mode.

## Conversion and Serialization

The `rocm` dialect itself does not define a standalone conversion pass such as `convert-rocm-to-llvm`. Instead, ROCM conversion happens through the IREE target backend pipeline.

The lowering path moves executable bodies through IREE's LLVM GPU codegen pipeline, then translates MLIR LLVM dialect to an `llvm::Module`. For native ROCM output, the backend creates an AMDGPU target machine for a triple like `amdgcn-amd-amdhsa`, sets AMDGPU features such as wavefront size, links user bitcode and HIP device libraries when needed, sets HIP platform globals, runs LLVM optimization, emits an object, and packages it as HSACO.

For SPIR-V mode, the backend uses a `spirv64-amd-amdhsa` target, emits SPIR-V binary data, then wraps it in a clang offload bundle expected by the HIP runtime. The final binary can be wrapped in a HIP flatbuffer container, an AMDGPU executable container, or a raw HSACO image, depending on the selected container type.

This means that by the time `rocm` attributes have done their job, most visible IR is no longer in the `rocm` dialect. The attributes have guided tuning, specialization, ukernel embedding, target feature selection, and executable serialization.

## Why a microkernel did not match

Here is a real selection problem you can solve without a profiler. In
the linked `pingpong_dt_large_f16` implementation, the match information
lists `gfx942`, types `[f16, f16, f32]` and three constraints on iteration
sizes. The minima in index order are 512, 32832 and 512. Each size has
to be divisible by 64.

* The product above uses `f32` inputs. Even if you chose the right GPU,
  that alone rules out this implementation.
* A candidate with the required types and iteration sizes
  `[512, 32800, 512]` fails both the second minimum and divisibility.
  Making that size 32833 satisfies the minimum but **still** fails
  divisibility.
* With `[512, 32832, 512]` the three size tests pass:
  `32832 = 513 * 64`. The implementation is now a candidate on these
  criteria. Layout compatibility, available instructions, enabled
  providers and other candidates can still affect selection.

Read the iteration order on the matched operation; do not assume the
second number is the second dimension of the left input. In a conventional
`(m, n, k)` matmul, that input is indexed by `(m, k)`. This distinction
alone can explain why a seemingly suitable shape misses a rule.
Enabling more kernels cannot make an incompatible operand type valid.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/target/ROCM/Dialect/ROCM/IR/ROCMDialect.td)
- [Five backend attributes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/target/ROCM/Dialect/ROCM/IR/ROCMAttrs.td)
- [Target configuration and serialization](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/target/ROCM/ROCMTarget.cpp)
- [The large half-precision kernel and its match constraints](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/target/ROCM/builtins/mlir_ukernel/iree_uk_amdgpu_dt_matmul_f16.mlir#L17)
- [From a pattern match to an embedded implementation](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/target/ROCM/Dialect/ROCM/Transforms/test/apply_builtin_ukernel_pdl_patterns_driver.mlir)
