# `spirv` Dialect

A compute shader should fill an eight-element buffer with the
numbers 1 through 8. The arithmetic takes one addition. Most of
the work of shipping the shader is answering other questions:
Which invocation am I? Where did the host put the buffer? How far
apart are consecutive elements? Which entry point should the driver
launch? A correct addition cannot rescue a disagreement on any one
of these points.

SPIR-V is an intermediate language consumed by environments such
as Vulkan and OpenCL. MLIR's `spirv` dialect represents its
instructions and module-level contracts in a form MLIR passes can
inspect. Compared with a [GPU kernel](gpu.md), many choices are
now explicit. Compared with a binary, the module is still easy
to transform and diagnose. Use this level when the choice of
execution environment and supported features is part of the
problem.

## Read a complete compute shader from the outside in

Here is [step.mlir](../examples/step.mlir). Its host must bind a
writable buffer of at least 32 bytes at descriptor set 0, binding
0, and dispatch **one** workgroup in each dimension. The shader
has no bounds check. These conditions are part of this example,
not facts inferred by a validator.

```mlir
!Output = !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>
spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @gid built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @out bind(0, 0) : !Output
  spirv.func @step() -> () "None" {
    %id = spirv.mlir.addressof @gid : !spirv.ptr<vector<3xi32>, Input>
    %vec = spirv.Load "Input" %id : vector<3xi32>
    %x = spirv.CompositeExtract %vec[0 : i32] : vector<3xi32>
    %one = spirv.Constant 1 : i32
    %next = spirv.IAdd %x, %one : i32
    %out = spirv.mlir.addressof @out : !Output
    %zero = spirv.Constant 0 : i32
    %slot = spirv.AccessChain %out[%zero, %x] :
        !Output, i32, i32 -> !spirv.ptr<i32, StorageBuffer>
    spirv.Store "StorageBuffer" %slot, %next : i32
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @step, @gid
  spirv.ExecutionMode @step "LocalSize", 8, 1, 1
}
```

Start at the bottom. `EntryPoint` exposes `@step` as a compute
entry point. `LocalSize` fixes eight invocations across x and one
each across y and z **per workgroup**. The host supplies a
workgroup count, not an invocation count. Dispatching eight
workgroups along x would start 64 invocations, most of them
outside this array.

Now read the globals. `@gid` is supplied by the execution
environment. Its storage class is `Input`, and its three coordinates
are loaded as a vector. `@out` is storage made accessible through a
resource binding. It is a pointer to a structure whose first member
starts at byte offset zero and contains eight 32-bit elements with a
four-byte stride. The type alias `!Output` saves typing; it doesn't
allocate that buffer.

### Follow invocation five

| Intermediate | What it refers to | Value for this invocation |
|---|---|---|
| `%id` | Address of the built-in input | A pointer, not the number 5 |
| `%vec` | Loaded coordinates | `(5, 0, 0)` |
| `%x` | Component zero | 5 |
| `%next` | Value to write | 6 |
| `%slot` | Member 0, array element 5 | Byte offset 20 from the buffer base |

`CompositeExtract` looks inside a value. `AccessChain` walks
through the type of an object and returns an **address**. Only
`Store` changes the buffer. Because the eight invocations write
distinct slots, they can run in any order without coordinating
with each other. The host still needs the appropriate execution
and memory synchronization before consuming the result.

This is why the host's launch geometry matters to correctness.
Changing the workgroup count in y to two would leave x in range,
but two invocations would now write each slot. Equal data is not
a synchronization mechanism.

## Core concepts

### Modules, Addressing Model, and Memory Model

A full SPIR-V program is represented with `spirv.module`.

The module carries the addressing model and memory model, for example:

```mlir
spirv.module Logical GLSL450 {
  // SPIR-V functions, globals, entry points, and execution modes live here.
}
```

These choices are not decoration. They affect what pointers, storage classes,
memory operations, and capabilities are legal.

### Target Environment and Availability

SPIR-V has versions, capabilities, extensions, and client API limits. MLIR
models this through target environment attributes such as `spirv.target_env`.

Many operations and enum cases carry availability rules. An operation may be
valid for one SPIR-V version or capability set and invalid for another. The
`spirv-update-vce` pass deduces minimal version, capability, and extension
requirements for a `spirv.module` under a target environment.

### Storage Classes

SPIR-V pointers include a storage class:

```text
!spirv.ptr<f32, Function>
!spirv.ptr<!spirv.struct<(f32, i32)>, StorageBuffer>
```

Storage classes describe where an object lives and how it is accessed. They are
central to `spirv.Load`, `spirv.Store`, `spirv.AccessChain`,
`spirv.GlobalVariable`, and ABI lowering.

The `map-memref-spirv-storage-class` pass maps numeric MLIR memref spaces to
SPIR-V storage classes for a client API such as Vulkan.

### Types

The `spirv` dialect uses MLIR builtin scalar and vector types where possible,
plus SPIR-V-specific types:

- `!spirv.ptr<type, StorageClass>` for typed SPIR-V pointers.
- `!spirv.array<N x T>` for fixed-size arrays, optionally with layout stride.
- `!spirv.rtarray<T>` for runtime arrays.
- `!spirv.struct<(...)>` for literal structs and identified structs.
- `!spirv.image<...>` for images.
- `!spirv.sampled_image<...>` and `!spirv.sampler` for sampled image flows.
- `!spirv.named_barrier` for named barriers.
- `!spirv.matrix<...>` for SPIR-V matrix values.
- `!spirv.coopmatrix<...>` for cooperative matrix extension values.
- `!spirv.tensorArm<...>` for ARM graph/tensor extension flows.

Types are constrained by SPIR-V rules. For example, vectors have allowed
lengths, integer and floating-point bitwidths depend on capabilities, and some
types are only legal in specific storage classes or extensions.

### Structured Control Flow

SPIR-V has structured control-flow requirements. MLIR represents some SPIR-V
structure directly with operations such as `spirv.mlir.selection`,
`spirv.mlir.loop`, `spirv.mlir.merge`, and `spirv.mlir.yield`.

Lowering from `scf` or `cf` to `spirv` must respect these rules. `scf` ops that
yield values may need SPIR-V variables plus loads and stores because SPIR-V
structured control flow does not yield values the same way MLIR `scf` does.

### ABI and Interface Variables

SPIR-V entry functions cannot use ordinary function parameters in the same way
as high-level MLIR functions. For GPU lowering, resource arguments often become
global variables with descriptor sets and bindings.

MLIR uses attributes such as `spirv.interface_var_abi` and
`spirv.entry_point_abi` during lowering. The `spirv-lower-abi-attrs` pass turns
those attributes into `spirv.GlobalVariable`, `spirv.EntryPoint`, and
`spirv.ExecutionMode` operations.

## Operations

::: {.op-index dialect="spirv"}
:::

The index contains 455 operations, including core instructions,
extended instruction sets and vendor-specific extensions.
To identify what a module requires, first separate the following groups:

- Structure and module operations: `spirv.module`, `spirv.func`,
  `spirv.EntryPoint`, `spirv.ExecutionMode`, `spirv.ExecutionModeId`,
  `spirv.FunctionCall`, `spirv.Return`, `spirv.ReturnValue`, and
  `spirv.Unreachable`.
- Constants and composites: `spirv.Constant`, `spirv.SpecConstant`,
  `spirv.SpecConstantComposite`, `spirv.SpecConstantOperation`,
  `spirv.CompositeConstruct`, `spirv.CompositeExtract`, and
  `spirv.CompositeInsert`.
- Arithmetic, bit, logical, and conversion operations: integer, floating-point,
  comparison, bitfield, cast, dot-product, and select operations.
- Memory and pointer operations: `spirv.Variable`, `spirv.GlobalVariable`,
  `spirv.Load`, `spirv.Store`, `spirv.CopyMemory`, `spirv.AccessChain`,
  `spirv.PtrAccessChain`, `spirv.InBoundsPtrAccessChain`,
  `spirv.mlir.addressof`, and `spirv.mlir.referenceof`.
- Atomics and synchronization: `spirv.Atomic*`, `spirv.ControlBarrier`,
  `spirv.MemoryBarrier`, named-barrier ops, and Intel split barrier ops.
- Group and subgroup operations: `spirv.Group*` and
  `spirv.GroupNonUniform*`.
- Image and sampling operations: `spirv.Image`, `spirv.SampledImage`,
  `spirv.ImageRead`, `spirv.ImageWrite`, `spirv.ImageFetch`, image sampling,
  gathering, and query operations.
- Vector and matrix operations: vector dynamic extract/insert/shuffle, matrix
  multiply variants, transposition, outer product, cooperative matrix KHR ops,
  and integer dot-product ops.
- Extended instruction set operations: `spirv.GL.*` for GLSL extended
  instructions and `spirv.CL.*` for OpenCL extended instructions.
- ML and graph extension operations: `spirv.Tosa.*`, `spirv.ARM.*`, and
  `spirv.ExperimentalML.Call`.
- Vendor and extension operations: `spirv.EXT.*`, `spirv.KHR.*`, and
  `spirv.INTEL.*`.

### A stronger name can mean a stronger promise

Suppose a storage buffer ends with a runtime-sized array.
`spirv.ArrayLength` can obtain its length. Computing the address
of element `i` is a separate operation. `spirv.InBoundsAccessChain`
uses the same shape of operands as `spirv.AccessChain` but
promises that the resulting pointer is within the base object.
The word *in bounds* is not a runtime range check. You need
a proof, for example from a dominating branch on the index,
before making that stronger claim.

Likewise, `spirv.SatConvertSToU` is not a reinterpretation of
the sign bit. Converting -1 to an unsigned value with saturation
gives zero. Look for its counterpart `spirv.SatConvertUToS`
when the destination is signed. Availability also matters:
an operation listed here may be unavailable under the target
environment selected for a particular shader.

Use the lookup to isolate an instruction set. For example,
`spirv.CL.` includes OpenCL math operations such as
`spirv.CL.hypot`, while `spirv.GL.NMin` belongs to the GLSL
family and has a specific rule for NaNs. Do not silently swap
one instruction set for another because the last part of an
operation name sounds familiar.

## Transformations

SPIR-V-specific transformation passes:

- `spirv-canonicalize-gl`: runs canonicalization patterns involving GLSL
  extended instruction ops.
- `decorate-spirv-composite-type-layout`: attaches layout information to
  composite types used by storage classes such as `StorageBuffer`,
  `PhysicalStorageBuffer`, `Uniform`, and `PushConstant`. The current pass is
  aimed at Vulkan layout rules.
- `spirv-lower-abi-attrs`: lowers SPIR-V ABI attributes into global variables,
  entry points, and execution modes.
- `spirv-rewrite-inserts`: rewrites sequential `spirv.CompositeInsert` chains
  into `spirv.CompositeConstruct` operations.
- `spirv-unify-aliased-resource`: rewrites access to multiple aliased resources
  so they access one unified resource.
- `spirv-update-vce`: deduces and attaches minimal version, capability, and
  extension requirements to `spirv.module` ops.
- `spirv-webgpu-prepare`: prepares SPIR-V for WebGPU by expanding unsupported
  operations and replacing them with supported forms.
- `spirv-promote-to-replicated-constants`: converts splat composite constants
  and spec constants to replicated composite extension ops.

These passes are usually used after conversion into `spirv`, before binary
serialization or target-specific handoff.

## Conversions and lowering

Common paths into `spirv`:

- `convert-arith-to-spirv`: lowers arithmetic operations, with options to
  emulate narrow scalar and unsupported floating-point types.
- `convert-complex-to-spirv`: lowers supported complex operations.
- `convert-cf-to-spirv`: lowers ControlFlow dialect branch operations.
- `convert-func-to-spirv`: lowers Func dialect functions and calls.
- `convert-gpu-to-spirv`: lowers supported GPU device ops to SPIR-V. It does
  not lower GPU host ops. Resource arguments can become SPIR-V global variables
  with descriptor set and binding assignments.
- `convert-index-to-spirv`: lowers Index dialect ops using 32-bit or 64-bit
  integer representation.
- `convert-math-to-spirv`: lowers supported Math dialect ops to core SPIR-V,
  GLSL, or OpenCL extended instructions depending on patterns and target
  support.
- `map-memref-spirv-storage-class`: maps numeric memref memory spaces to
  SPIR-V storage classes for a client API.
- `convert-memref-to-spirv`: lowers MemRef dialect memory operations to SPIR-V
  pointer, load, store, variable, and access-chain forms.
- `convert-scf-to-spirv`: lowers structured control flow to SPIR-V structured
  control flow.
- `convert-tensor-to-spirv`: lowers supported tensor constants and tensor
  operations.
- `convert-ub-to-spirv`: lowers supported UB dialect operations.
- `convert-vector-to-spirv`: lowers supported vector operations, including
  vector reductions and dot-product-related patterns when legal.
- `tosa-to-spirv-tosa-mark-graph-constants`: marks large TOSA constants for
  SPIR-V Graph/TOSA lowering.
- `tosa-to-spirv-tosa`: lowers TOSA programs to SPIR-V Graph/TOSA operations
  such as `spirv.ARM.Graph` and `spirv.Tosa.*`.

Common paths out of `spirv`:

- SPIR-V binary serialization from `spirv.module`.
- `convert-spirv-to-llvm`: lowers supported SPIR-V dialect operations to LLVM
  dialect. It has a `client-api` option for deriving storage-class-to-address
  space mappings for APIs such as Vulkan, OpenCL, Metal, and WebGPU.

The main implication is that `spirv` is both a lowering target and a validation
surface. If a conversion fails, the reason is often not just "the pattern is
missing"; it may be that the target environment does not allow the operation,
type, storage class, extension, or capability.

## More examples

### Arithmetic

```mlir
func.func @spirv_arithmetic(%x: i32, %y: i32) -> i32 {
  %sum = spirv.IAdd %x, %y : i32
  %square = spirv.IMul %sum, %sum : i32
  return %square : i32
}
```

With inputs 2 and 3 this returns 25, the square of the sum. This and
the following `func.func` snippets isolate individual instructions for
`mlir-opt`. They are **not** complete modules for the serializer.

### Composite Construction

```mlir
func.func @spirv_composite(%x: f32, %y: f32, %z: f32) -> vector<3xf32> {
  %v = spirv.CompositeConstruct %x, %y, %z : (f32, f32, f32) -> vector<3xf32>
  return %v : vector<3xf32>
}
```

Composite operations build, extract, and update vectors, arrays, structs,
matrices, and other aggregate values.

### Function Memory

```mlir
func.func @spirv_memory(%value: f32) -> f32 {
  %ptr = spirv.Variable : !spirv.ptr<f32, Function>
  spirv.Store "Function" %ptr, %value : f32
  %loaded = spirv.Load "Function" %ptr : f32
  return %loaded : f32
}
```

The pointer type includes the `Function` storage class, and the load/store ops
spell out the storage class too.

### Branching

```mlir
func.func @spirv_branch() -> () {
  %true = spirv.Constant true
  spirv.BranchConditional %true, ^then, ^else
^then:
  spirv.Return
^else:
  spirv.Return
}
```

SPIR-V control flow has its own terminators and structured-control-flow rules.

### Module, Global Variable, and Access Chain

```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Input>
  spirv.func @access_chain() -> () "None" {
    %c1 = spirv.Constant 1 : i32
    %addr = spirv.mlir.addressof @var : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Input>
    %field = spirv.AccessChain %addr[%c1, %c1] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Input>, i32, i32 -> !spirv.ptr<f32, Input>
    spirv.Return
  }
}
```

`spirv.AccessChain` computes a pointer into a composite object. This is common
when lowering structured memory references into SPIR-V pointer operations.

## Separate serialization, validation and execution

From the examples directory's parent, use the MLIR translator and
the separate SPIRV-Tools utilities:

```bash
mlir-translate --no-implicit-module --serialize-spirv examples/step.mlir -o step.spv
spirv-val --target-env vulkan1.1 step.spv
spirv-dis step.spv
mlir-translate --deserialize-spirv step.spv
```

The serializer wants a `spirv.module` at the top level. If it
reports that it got a `builtin.module`, check the implicit wrapper
before changing the shader. Define the globals before taking their
addresses. A symbol reference that MLIR can resolve is not by
itself a promise that the serializer can assign a forward reference
an ID in every position.

For this module `spirv-val` succeeds without printing anything.
In the disassembly look for `OpExecutionMode ... LocalSize 8 1 1`,
`ArrayStride 4`, the binding and descriptor set decorations, and
an `OpStore`. The deserializer can expand the alias and show the
`Block` decoration explicitly. Compare the layout and the
instruction dependencies, not the spelling of numeric IDs.

Validation checks rules for the selected environment. It did
not look at your host program, bind a resource or observe eight
numbers. A hardware test would also initialize a buffer with a
sentinel, dispatch once, synchronize, and check for exactly
`[1, 2, 3, 4, 5, 6, 7, 8]`. A buffer left at its initial value
points to a different investigation than a consistent stride
error.

## Common mistakes

- `spirv` is target-facing. It is not a general-purpose high-level GPU dialect.
- Target environment matters. The same op may be legal under one version,
  capability, extension, or client API and illegal under another.
- Storage classes are part of pointer types. Ignoring them leads to incorrect
  memory lowering.
- SPIR-V entry points do not behave like ordinary MLIR functions with arbitrary
  arguments. ABI lowering often creates global interface variables.
- Some high-level MLIR types need emulation or rewriting because a target does
  not support narrow integers, unsupported float types, or certain vector forms.
- `convert-gpu-to-spirv` handles GPU device code, not host-side launch logic.
- Structured control flow has different constraints than `scf` or `cf`.
- Extensions such as GLSL, OpenCL, KHR, EXT, INTEL, ARM, and TOSA/Graph are not
  universally available.
- Layout decoration matters for Vulkan interfaces. A program can be structurally
  valid MLIR but still need layout decoration before it is acceptable SPIR-V for
  a client API.
- `convert-spirv-to-llvm` is useful for supported lowering paths, but SPIR-V is
  often intended to serialize to SPIR-V binary rather than pass through LLVM.

## Source references

- [`mlir/include/mlir/Dialect/SPIRV/IR/SPIRVBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVBase.td)
- [`mlir/include/mlir/Dialect/SPIRV/IR/SPIRVOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVOps.td)
- [`mlir/include/mlir/Dialect/SPIRV/IR/SPIRVAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVAttributes.td)
- [`mlir/include/mlir/Dialect/SPIRV/IR/SPIRVTypes.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVTypes.h)
- [`mlir/include/mlir/Dialect/SPIRV/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SPIRV/Transforms/Passes.td)
- [`mlir/lib/Dialect/SPIRV/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SPIRV/IR)
- [`mlir/lib/Dialect/SPIRV/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SPIRV/Transforms)
- [`mlir/lib/Dialect/SPIRV/Linking/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SPIRV/Linking)
- `mlir/lib/Conversion/*ToSPIRV/`
- [`mlir/lib/Conversion/SPIRVToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/SPIRVToLLVM)

Useful tests:

- [`mlir/test/Dialect/SPIRV/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SPIRV/IR)
- [`mlir/test/Dialect/SPIRV/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SPIRV/Transforms)
- `mlir/test/Conversion/*ToSPIRV/`
- [`mlir/test/Conversion/SPIRVToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/SPIRVToLLVM)
