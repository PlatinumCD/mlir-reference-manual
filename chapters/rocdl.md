# `rocdl` Dialect

A thread can be number 5 in its wave, number 69 in its workgroup
and number 197 in the grid. All three numbers can be right. Using
one in place of another can cause multiple threads to write the
same address.

ROCDL is the AMD device-facing companion to the [LLVM dialect](llvm.md).
A portable [GPU](gpu.md) operation like `gpu.thread_id` can turn
into a work-item ID intrinsic. An [AMDGPU](amdgpu.md) operation
like a raw buffer load can turn into several resource and access
intrinsics. ROCDL is where you can check which mechanism was
selected, the address spaces it uses and the assumptions attached
to the kernel. Its presence doesn't mean that host code has set
up a launch.

## One kernel, two ways to compute the same address

Start with [sequence.mlir](../examples/sequence.mlir), the same
device module as in [NVVM](nvvm.md). It stores each invocation's
global x coordinate in the corresponding slot of a 128-element
buffer. We assume four workgroups of 32 work-items along x and
one along the other dimensions.

```bash
mlir-opt examples/sequence.mlir \
  --pass-pipeline='builtin.module(gpu.module(convert-gpu-to-rocdl{chipset=gfx90a},canonicalize,cse))'
```

The central expression in this revision looks like this, with
names chosen to expose the calculation:

```mlir
%width = llvm.mlir.constant(32 : i64) : i64
%wg = rocdl.workgroup.id.x : i32
%g = llvm.sext %wg : i32 to i64
%base = llvm.mul %g, %width : i64
%wi = rocdl.workitem.id.x range <i32, 0, 32> : i32
%local = llvm.sext %wi : i32 to i64
%global = llvm.add %local, %base : i64
```

For group 2 and work-item 5 the address is slot 69. The AMD
lowering uses a constant 32 because the source specifies a known
block size. The NVIDIA version in this book uses a register read
with a single-value range. These are different ways of carrying
the **same information**. Don't test that two targets produce
identical instructions. Test that they agree on how an invocation
finds its data.

Check the attributes on the function too. The result has
`rocdl.kernel`, a required group shape of `[32, 1, 1]` and flat
workgroup size `"32,32"`. The latter describes bounds on a
product. A group of `8 by 4` has the same product but not the
same shape: using only x would repeat addresses across y. The
required shape is a stronger condition than the total count.

### Read the AMD instructions

If your LLVM build includes AMDGPU, you can generate assembly for
this device without having an AMD GPU attached:

```bash
mlir-opt examples/sequence.mlir \
  --gpu-lower-to-rocdl-pipeline='arch=gfx90a binary-format=isa'
```

In the `assembly` field look between `sequence:` and `s_endpgm`.
Register numbers can change. Follow the two shifts and the store:

| Instruction in this build | Question it answers |
|---|---|
| `s_lshl_b64` by 5 | Where does the workgroup start? The base, shared by its work-items, is the group number times 32. |
| `v_or_b32_e32` | Which element belongs to this work-item? The local ID occupies the low five bits of the index. |
| `v_lshlrev_b64` by 2 | How many bytes from the start of the buffer? Each element occupies four bytes. |
| `global_store_dword` | What goes to memory? The unscaled 32-bit index goes to the scaled address. |

The `s_` instructions operate on scalar registers shared across a
wave. The `v_` instructions can produce different values in
different lanes. In our example every active lane in group 2
starts with the same base, 64. Lane 5 adds its own contribution,
giving element 69 at byte offset 276. The [PTX walkthrough](nvvm.md#find-the-index-in-ptx)
explains why OR is valid here and gives a width for which it
would give a wrong answer.

## Why a lane ID cannot replace a work-item ID

Now consider a *different* one-dimensional launch, with workgroups
of 128 and waves of 64. Assume consecutive local IDs occupy
consecutive lanes. In group 1 the second wave begins at local ID
64. Its lane 5 has local ID 69 and global ID `128 + 69 = 197`.
The first wave also has a lane 5. A wave-local exchange wants the
lane number. Indexing one shared slot per member of the workgroup
needs the local ID. Indexing one output per invocation in the
whole grid needs the global ID.

A workgroup of 32 on a wave64 target doesn't imply a wave size of
32. Some lanes can simply be inactive. A pass that treats the
declared workgroup size as the hardware wave size can fail on
both small groups and groups containing multiple waves.

## Core concepts

### ROCDL is an LLVM Intrinsic Dialect

Most `rocdl` operations map to LLVM intrinsic names beginning with
`llvm.amdgcn.*`. For example, `rocdl.workitem.id.x` maps to an AMDGPU intrinsic
that reads the hardware workitem ID register, and `rocdl.mbcnt.lo` /
`rocdl.mbcnt.hi` map to masked bit-count intrinsics used to compute lane IDs.

This is different from a dialect such as `gpu`, where operations describe a
portable GPU program. `rocdl` is closer to assembly-level intent.

### ROCDL Depends on LLVM Types

The dialect depends on the `llvm` dialect. You will see LLVM pointer address
spaces and LLVM-style function operations around `rocdl` operations. Common AMD
GPU address spaces include:

| Address space | Meaning in this chapter |
| --- | --- |
| `1` | Global memory |
| `3` | Shared/workgroup memory, also called LDS |
| `7` | AMDGPU fat raw buffer pointer |
| `8` | AMDGPU buffer resource pointer |
| `9` | AMDGPU fat strided buffer pointer |

### `#rocdl.target`

`#rocdl.target` is a GPU target attribute used by MLIR's GPU offloading
infrastructure. It records how to compile a `gpu.module` for AMDGPU:

```mlir
gpu.module @kernels [#rocdl.target<chip = "gfx90a", flags = {wave64}>] {
  // GPU functions lower here.
}
```

Important parameters are:

| Parameter | Meaning |
| --- | --- |
| `O` | Optimization level, default `2`. |
| `triple` | Target triple, default `amdgcn-amd-amdhsa`. |
| `chip` | AMDGPU processor name, default `gfx900`. |
| `features` | Target feature string. |
| `abi` | AMDGPU ABI version, default `600`. |
| `flags` | Target flags such as `wave64`, `no_wave64`, `fast`, `daz`, `finite_only`, `unsafe_math`, and `unsafe_sqrt`. |
| `link` | Extra bitcode files to link. |

### Kernel Attributes

ROCDL also owns AMD-specific function and module attributes. Common examples:

| Attribute | Meaning |
| --- | --- |
| `rocdl.kernel` | Marks an LLVM function as an AMD GPU kernel. |
| `rocdl.flat_work_group_size` | Encodes the flat workgroup size metadata. |
| `rocdl.reqd_work_group_size` | Encodes required x/y/z workgroup size metadata. |
| `rocdl.uniform_work_group_size` | Overrides the default uniform-workgroup assumption. |
| `rocdl.max_flat_work_group_size` | Encodes maximum flat workgroup size metadata. |
| `rocdl.waves_per_eu` | Requests a wave-per-execution-unit constraint. |
| `rocdl.unsafe_fp_atomics` | Enables AMD metadata for unsafe floating-point atomics. |

## Operations

::: {.op-index dialect="rocdl"}
:::

The lookup covers 400 registered `rocdl` operations.
The dialect also declares support for unknown operations because not every
possible ROCDL operation is registered.

For a beginner, the essential groups are:

| Group | Representative ops | What they mean |
| --- | --- | --- |
| Hardware IDs | `rocdl.workitem.id.x`, `rocdl.workgroup.id.x`, `rocdl.wave.id`, `rocdl.wavefrontsize` | Read AMDGPU execution identifiers. |
| Wave operations | `rocdl.ballot`, `rocdl.mbcnt.lo`, `rocdl.mbcnt.hi`, `rocdl.readlane`, `rocdl.ds_bpermute` | Communicate or compute within a wavefront. |
| Barriers and waits | `rocdl.s.barrier`, `rocdl.s.barrier.signal`, `rocdl.s.waitcnt`, `rocdl.wave.barrier` | Coordinate lanes, waves, or memory counters. |
| Memory movement | `rocdl.load.to.lds`, `rocdl.global.load.async.to.lds.b128`, `rocdl.tensor.load.to.lds` | Move data between global memory, LDS, and tensor/LDS forms. |
| Buffers and atomics | `rocdl.make.buffer.rsrc`, `rocdl.raw.ptr.buffer.load`, `rocdl.raw.buffer.atomic.fadd` | Use AMD raw-buffer memory operations. |
| Matrix instructions | `rocdl.mfma.*`, `rocdl.wmma.*`, `rocdl.smfmac.*`, `rocdl.swmmac.*` | Target AMD matrix/tensor-core-like instructions. |
| Low-precision conversion | `rocdl.cvt.*` | Convert and pack fp8, bf8, fp6, bf6, fp4, fp16, bf16, f32 forms. |
| Math intrinsics | `rocdl.sin`, `rocdl.exp2`, `rocdl.sqrt`, `rocdl.fmed3` | AMDGPU math intrinsics and chipset-specific math lowering results. |

### Hardware IDs

These operations read special hardware registers:

```text
rocdl.workitem.id.x, rocdl.workitem.id.y, rocdl.workitem.id.z
rocdl.workgroup.id.x, rocdl.workgroup.id.y, rocdl.workgroup.id.z
rocdl.cluster.id.x, rocdl.cluster.id.y, rocdl.cluster.id.z
rocdl.cluster.workgroup.id.x, rocdl.cluster.workgroup.id.y, rocdl.cluster.workgroup.id.z
rocdl.wave.id, rocdl.wavefrontsize, rocdl.dispatch.index
```

These can carry optional `range` information:

```mlir
%tid = rocdl.workitem.id.x range <i32, 0, 256> : i32
```

Range information is useful because later LLVM optimization can prove bounds on
thread IDs and workgroup IDs.

### Wave-Level Operations

Wave operations communicate between lanes or describe lane masks:

```text
rocdl.ballot
rocdl.mbcnt.lo, rocdl.mbcnt.hi
rocdl.readfirstlane, rocdl.readlane
rocdl.ds_swizzle, rocdl.ds_bpermute, rocdl.ds_permute
rocdl.update.dpp
rocdl.permlanex16, rocdl.permlanex16.var
rocdl.permlane16.swap, rocdl.permlane16.var
rocdl.permlane32.swap
```

`rocdl.mbcnt.lo` and `rocdl.mbcnt.hi` are often used together to compute a
lane index within a wave64. `rocdl.ballot` creates a mask from a lane predicate.
`rocdl.readfirstlane` broadcasts the first active lane's value. `rocdl.readlane`
reads from a selected lane.

### Synchronization, Waits, and Scheduling

A workgroup rendezvous and a wait for outstanding operations
answer different questions. The `rocdl.s.wait.*` family can
distinguish a pending load, store or other kind of work. A
wait on one counter does not itself make every other lane
arrive at a common point. Look for a barrier when checking
coordination between producers and consumers.

Other scalar operations include `rocdl.s.getreg`,
`rocdl.s.setreg`, `rocdl.s.memrealtime` and
`rocdl.s.sendmsg.rtn`. Separate these from lane data movement
such as `rocdl.ds_permute` and byte selection with `rocdl.perm`.

`rocdl.barrier` has the same expansion as HIP's `__syncthreads()` but is
deprecated in favor of using `gpu.barrier` and letting lowering produce the
right target sequence. `rocdl.s.barrier` is a lower-level barrier intrinsic.
On newer gfx12+ targets, lowering may use `rocdl.s.barrier.signal` plus
`rocdl.s.barrier.wait` instead.

### Memory Movement and LDS

Start with the destination. A `rocdl.cluster.load.b128`
returns data, while `rocdl.cluster.load.async.to.lds.b128`
names a transfer into local data share (LDS). The width is
128 **bits**, or 16 bytes. For the narrower cluster loads
look up `rocdl.cluster.load.b32` and `rocdl.cluster.load.b64`.
Before replacing a transfer into LDS with an ordinary load,
account for the missing write and its completion protocol.

### Raw Buffers, Resources, and Atomics

Raw-buffer operations build and use AMD buffer resources:

```text
rocdl.make.buffer.rsrc
rocdl.raw.buffer.load
rocdl.raw.buffer.store
rocdl.raw.buffer.atomic.cmpswap
rocdl.raw.buffer.atomic.fadd
rocdl.raw.buffer.atomic.fmax
rocdl.raw.buffer.atomic.smax
rocdl.raw.buffer.atomic.umin
rocdl.raw.ptr.buffer.load
rocdl.raw.ptr.buffer.load.lds
rocdl.raw.ptr.buffer.load.async.lds
rocdl.raw.ptr.buffer.store
rocdl.raw.ptr.buffer.atomic.cmpswap
rocdl.raw.ptr.buffer.atomic.fadd
rocdl.raw.ptr.buffer.atomic.fmax
rocdl.raw.ptr.buffer.atomic.smax
rocdl.raw.ptr.buffer.atomic.umin
```

For a pointer-based resource, compare `rocdl.ptr.s.buffer.load`
and `rocdl.raw.ptr.atomic.buffer.load` with a read-modify-write
such as `rocdl.raw.ptr.buffer.atomic.add`. A load observes a
value; an atomic addition also updates it. Search for
`raw.ptr.buffer.atomic.` to compare signed, unsigned,
floating-point and bitwise variants.

`amdgpu` dialect buffer operations often lower into these operations. This is
where higher-level AMD buffer concepts become LLVM-intrinsic-shaped.

### Dot Product Operations

Dot-product operations target small vector dot instructions:

```text
rocdl.fdot2
rocdl.fdot2.f16.f16
rocdl.fdot2.bf16.bf16
rocdl.fdot2.f32.bf16
rocdl.sdot2, rocdl.sdot4, rocdl.sdot8
rocdl.udot2, rocdl.udot4, rocdl.udot8
rocdl.sudot4, rocdl.sudot8
rocdl.dot4.f32.fp8.fp8
rocdl.dot4.f32.fp8.bf8
rocdl.dot4.f32.bf8.fp8
rocdl.dot4.f32.bf8.bf8
```

### Matrix operations

Search `mfma.` for matrix fused multiply-add and `smfmac.`
for sparse variants. Read a name such as
`rocdl.mfma.f32.16x16x16f16` in pieces: an `f32` accumulation,
a particular tile shape and `f16` inputs. The tile describes
a cooperative operation, not the number of results in one
thread's registers.

The `wmma.` and `swmmac.` families include wave-level matrix
operations. The `.tied` in `rocdl.wmma.f16.16x16x16.f16.tied`
or `rocdl.wmma.bf16.16x16x16.bf16.tied` matters: the result
is tied to the accumulator. Check which halves are updated
before treating the other bits as disposable.

### Low-precision conversions

For `rocdl.cvt.*`, read the source and destination formats
before the packing factor. The number of logical elements
can differ from the number of registers. Search `scalef32`
to find forms with a scale and `.sr.` for stochastic rounding.
Two conversions with the same storage width can produce
different values if one uses a scale or a different rounding
rule. Use the lookup to inspect the extra operands.

### Math Operations

The scalar/vector math operations are:

```text
rocdl.sin
rocdl.cos
rocdl.tanh
rocdl.exp
rocdl.exp2
rocdl.log
rocdl.sqrt
rocdl.rsq
rocdl.rcp
rocdl.fmed3
```

These are AMDGPU math intrinsics or AMD-specific math lowering results. Use
portable `math` operations until the target-specific lowering point.

## Attributes and Enums

ROCDL defines attributes that model target options, cache policies, buffer
out-of-bounds modes, and matrix-instruction modifiers.

Important attributes:

| Attribute | Meaning |
| --- | --- |
| `ROCDLTargetAttr` / `#rocdl.target` | AMDGPU compilation target for `gpu.module`. |
| `BufferOOBModeAttr` | Buffer out-of-bounds mode attribute. |
| `BufferOOBModeModuleFlagAttr` | Module flag form for AMDGPU buffer OOB mode. |
| `TBufferOOBModeModuleFlagAttr` | Module flag form for tbuffer OOB mode. |
| `PreGfx12CachePolicyAttr` | Cache policy for pre-gfx12 operations. |
| `Gfx942CachePolicyAttr` | Cache policy for gfx942 operations. |
| `Gfx12CachePolicyAttr` | Cache policy for gfx12 operations. |
| `Gfx12AtomicCachePolicyAttr` | Cache policy for gfx12 atomic operations. |
| `MFMAPermBAttr` | MFMA B operand permutation modifier. |
| `MFMANegModifierAttr` | MFMA negation modifier. |
| `MatrixFormatAttr` | Matrix layout/format modifier. |
| `WMMAMatrixScaleAttr` | WMMA matrix scaling modifier. |
| `WMMAMatrixScaleFormatAttr` | WMMA scaling format modifier. |
| `WMMACModifierAttr` | WMMA C modifier attribute. |
| `SchedGroupMaskAttr` | Scheduling barrier mask. |

Important enum families:

```text
BufferOOBMode
PreGfx12CachePolicy
Gfx942CachePolicy
Gfx12CachePolicy
Gfx12AtomicCachePolicy
MFMAPermB
MFMANegModifier
MatrixFormat
WMMAMatrixScale
WMMAMatrixScaleFormat
WMMACModifier
SchedGroupMask
```

## Transformations

`rocdl` itself is not a high-level optimization dialect. The important
transformations are the passes that create `rocdl`, attach targets, or serialize
GPU modules.

| Pass or pipeline | Role |
| --- | --- |
| `convert-gpu-to-rocdl` | Converts `gpu` operations inside a `gpu.module` to ROCDL, LLVM, AMDGPU, CF, and memref support operations. |
| `convert-amdgpu-to-rocdl` | Converts supported `amdgpu` operations to ROCDL intrinsics. |
| `convert-math-to-rocdl` | Converts supported `math` operations to ROCDL operations or AMD device-library calls. |
| `convert-complex-to-rocdl-library-calls` | Converts supported `complex` operations to AMD device-library calls. |
| `rocdl-attach-target` | Attaches `#rocdl.target` to matching `gpu.module` operations. |
| `gpu-module-to-binary` | Uses `#rocdl.target` and target interfaces to serialize GPU modules to binary objects. |
| `gpu-lower-to-rocdl-pipeline` | Default pipeline that lowers common MLIR GPU code to ROCDL and then lowers host code. |

Common options:

| Pass | Notable options |
| --- | --- |
| `convert-gpu-to-rocdl` | `chipset`, `index-bitwidth`, `use-bare-ptr-memref-call-conv`, `runtime`, `allowed-dialects`. |
| `convert-amdgpu-to-rocdl` | `chipset`. |
| `convert-math-to-rocdl` | `chipset`. Empty chipset disables chipset-dependent patterns. |
| `rocdl-attach-target` | `module`, `arch`, `triple`, `chip`, `features`, `abi`, `O`, `wavesize`, `fast`, `daz`, `finite-only`, `unsafe-math`, `correct-sqrt`, `-l`. |

Example target attachment:

```shell
mlir-opt examples/sequence.mlir --rocdl-attach-target='module=counters arch=gfx90a'
```

The module is named `@counters`. A different filter can complete
without attaching anything. Check for `#rocdl.target` and
`gfx90a` on the module, not merely a zero exit status.

For the full pipeline use an LLVM build with **AMDGPU** enabled.
This variant requests the LLVM form of the device image so you
can inspect it without launching a kernel:

```shell
mlir-opt examples/sequence.mlir --gpu-lower-to-rocdl-pipeline='arch=gfx90a binary-format=llvm'
```

## Conversions and lowering

The typical lowering path is:

```text
linalg / vector / scf / memref / arith / math
  -> gpu and amdgpu
  -> rocdl plus llvm
  -> LLVM IR with AMDGPU intrinsics
  -> AMDGPU ISA/object code through ROCm tooling
```

Important incoming conversions:

- `gpu.thread_id` and `gpu.block_id` lower to `rocdl.workitem.id.*` and
  `rocdl.workgroup.id.*`.
- `gpu.subgroup_id`, lane-ID computations, shuffles, ballots, and subgroup
  broadcasts lower to wave-level `rocdl` operations.
- `gpu.barrier` lowers to the right AMD barrier sequence for the target
  chipset.
- `amdgpu.raw_buffer_*` operations lower to `rocdl.raw.*buffer.*` operations.
- `amdgpu.mfma`, `amdgpu.wmma`, and related matrix operations lower to ROCDL
  matrix intrinsics.
- Some `math` operations lower to AMDGPU math intrinsics or device-library
  calls.
- Some `complex` operations lower to AMD device-library calls.

Important outgoing conversions:

- There is no normal "convert ROCDL to LLVM dialect" pass in the way that
  higher-level dialects convert to `llvm`. `rocdl` is already in the LLVMIR
  dialect family.
- `mlir-translate` lowers ROCDL operations to LLVM IR by registering the ROCDL
  LLVM IR translation.
- The GPU binary pipeline uses the `#rocdl.target` target interface to compile
  translated LLVM IR to AMDGPU object code.

## More examples

This example shows a GPU module already committed to an AMDGPU target:

```mlir
gpu.module @kernels [#rocdl.target<chip = "gfx90a", flags = {wave64}>] {
  llvm.func @kernel(%out: !llvm.ptr) attributes {
    rocdl.kernel,
    rocdl.reqd_work_group_size = array<i32: 256, 1, 1>
  } {
    %tid = rocdl.workitem.id.x range <i32, 0, 256> : i32
    %wave = rocdl.wavefrontsize : i32
    rocdl.s.barrier
    llvm.return
  }
}
```

This fragment illustrates metadata, not a useful kernel: neither read is
consumed. In a full kernel make sure every required work-item reaches
the barrier. A barrier after a divergent early exit needs careful review.

## Decode a wave64 lane calculation

The [complete function](../examples/lane.mlir) below has no
arguments. It derives a lane number from two masked counts.

```mlir
llvm.func @lane64() -> i32 {
  %all = llvm.mlir.constant(-1 : i32) : i32
  %zero = llvm.mlir.constant(0 : i32) : i32
  %lo = rocdl.mbcnt.lo %all, %zero : (i32, i32) -> i32
  %lane = rocdl.mbcnt.hi %all, %lo : (i32, i32) -> i32
  llvm.return %lane : i32
}
```

`-1` supplies 32 set bits. The low operation counts set bits
belonging to lower-numbered lanes in the low half and starts its
count at zero. The high operation continues from that result for
the high half. With both masks full, the result equals the lane
index:

| Lane | Contribution from low half | Contribution from high half | Result |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 31 | 31 | 0 | 31 |
| 32 | 32 | 0 | 32 |
| 45 | 32 | 13 | 45 |
| 63 | 32 | 31 | 63 |

A test of only lanes 0 through 31 would never catch an omitted
high count. With a predicate mask instead of all ones, the same
idea can count selected predecessors rather than physical lanes.
Don't silently carry the wave64 recipe to a wave32 configuration.

```bash
mlir-translate --mlir-to-llvmir examples/lane.mlir
```

Find `llvm.amdgcn.mbcnt.lo` and `llvm.amdgcn.mbcnt.hi`. The
second call consumes the first call's result. No host computation
can supply the missing wave context merely by linking this
function. The command checks translation, not execution.

## Common mistakes

- `rocdl` is low level. Prefer `gpu`, `vector`, `math`, and `amdgpu` until the
  final AMDGPU lowering stage.
- Many operations are only valid or profitable on certain chipsets. Always
  check the `chipset` or `#rocdl.target<chip = "...">` being used.
- `rocdl.barrier` is deprecated for direct use; prefer `gpu.barrier` and let
  lowering choose the right AMD sequence.
- Some barrier and matrix operations are gfx12 or gfx1250 specific.
- Cache policy attributes differ by architecture family. A policy that makes
  sense for gfx12 may not be valid for pre-gfx12.
- `rocdl` supports unknown operations, so seeing a `rocdl.*` operation that is
  not in the generated registered list does not necessarily mean the parser
  rejected it.
- The semantics of many operations are the semantics of the corresponding LLVM
  AMDGPU intrinsic. The MLIR op documentation is not always the full hardware
  manual.
- AMDGPU lowering often combines dialects. You may see `rocdl`, `llvm`,
  `amdgpu`, `cf`, and `memref` together during staged conversion.

## Source references

Use these files in the LLVM repo when you need exact behavior:

| Topic | Files |
| --- | --- |
| Dialect definition | [`mlir/include/mlir/Dialect/LLVMIR/ROCDLDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/ROCDLDialect.td) |
| Operation definitions | [`mlir/include/mlir/Dialect/LLVMIR/ROCDLOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/ROCDLOps.td) |
| Attributes | [`mlir/include/mlir/Dialect/LLVMIR/ROCDLAttrs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/ROCDLAttrs.td) |
| Enums | [`mlir/include/mlir/Dialect/LLVMIR/ROCDLEnums.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/LLVMIR/ROCDLEnums.td) |
| Dialect implementation | [`mlir/lib/Dialect/LLVMIR/IR/ROCDLDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/LLVMIR/IR/ROCDLDialect.cpp) |
| LLVM IR translation | [`mlir/lib/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.cpp) |
| ROCDL target interface | [`mlir/include/mlir/Target/LLVM/ROCDL/Target.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVM/ROCDL/Target.h), [`mlir/lib/Target/LLVM/ROCDL/Target.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVM/ROCDL/Target.cpp) |
| ROCDL target utilities | [`mlir/include/mlir/Target/LLVM/ROCDL/Utils.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVM/ROCDL/Utils.h), [`mlir/lib/Target/LLVM/ROCDL/Utils.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVM/ROCDL/Utils.cpp) |
| GPU to ROCDL conversion | [`mlir/include/mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h), [`mlir/lib/Conversion/GPUToROCDL/LowerGpuOpsToROCDLOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/GPUToROCDL/LowerGpuOpsToROCDLOps.cpp) |
| AMDGPU to ROCDL conversion | [`mlir/include/mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h), [`mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp) |
| Math and complex conversions | [`mlir/lib/Conversion/MathToROCDL/MathToROCDL.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToROCDL/MathToROCDL.cpp), [`mlir/lib/Conversion/ComplexToROCDLLibraryCalls/ComplexToROCDLLibraryCalls.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ComplexToROCDLLibraryCalls/ComplexToROCDLLibraryCalls.cpp) |
| GPU target attachment | [`mlir/lib/Dialect/GPU/Transforms/ROCDL/ROCDLAttachTarget.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/GPU/Transforms/ROCDL/ROCDLAttachTarget.cpp) |
| Full pipeline | [`mlir/lib/Dialect/GPU/Pipelines/GPUToROCDLPipeline.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/GPU/Pipelines/GPUToROCDLPipeline.cpp) |
| Parser/printer tests | [`mlir/test/Dialect/LLVMIR/rocdl.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/LLVMIR/rocdl.mlir) |
| LLVM IR translation tests | [`mlir/test/Target/LLVMIR/rocdl.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/LLVMIR/rocdl.mlir) |
| Conversion tests | [`mlir/test/Conversion/GPUToROCDL`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/GPUToROCDL), [`mlir/test/Conversion/AMDGPUToROCDL`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/AMDGPUToROCDL), [`mlir/test/Conversion/MathToROCDL`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/MathToROCDL), [`mlir/test/Conversion/ComplexToROCDLLibraryCalls`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ComplexToROCDLLibraryCalls) |
