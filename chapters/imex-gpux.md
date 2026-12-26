# Intel IMEX `gpux` Dialect

A program copies input into a scratch buffer and immediately
copies the scratch buffer back out. If you submit the second
copy to another queue, what ensures the first one has finished?

An upstream [GPU](gpu.md) operation can express dependencies
with async tokens. IMEX's `gpux` makes another choice visible:
**which runtime stream receives the command**. A stream is a
handle to a place to submit work. A dependency identifies work
that must finish first. Neither a device number nor a pair of
equal buffer shapes answers both questions.

Use this dialect when inspecting host code that allocates
buffers, moves data or launches a kernel. To change the
arithmetic each thread executes, look inside the kernel
instead. Changing the stream does not rewrite that arithmetic.

## Two copies and a single lifetime

[copy-back.mlir](../examples/ecosystem/copy-back.mlir) has
three ordinary contiguous buffers. Their pointers come from
the caller. No allocation or particular device is implied by
their names. The function attribute requests a C entry point
for the experiment below.

```mlir
func.func @roundtrip(%in: memref<3x7xf32>, %scratch: memref<3x7xf32>,
                      %out: memref<3x7xf32>) attributes {llvm.emit_c_interface} {
  gpu.memcpy %scratch, %in : memref<3x7xf32>, memref<3x7xf32>
  gpu.memcpy %out, %scratch : memref<3x7xf32>, memref<3x7xf32>
  return
}
```

Read `gpu.memcpy` as **destination first**, then source.
For input values 1 through 21, the last element has coordinate
`[2,6]`. Its linear index is `2 * 7 + 6 = 20`. The first copy
puts 21 in the last slot of scratch; the second must read that
slot before the caller can expect to find 21 in the output.

```bash
imex-opt examples/ecosystem/copy-back.mlir --convert-gpu-to-gpux \
  -o streams.mlir
```

In `streams.mlir` the two copies share one SSA value. The
compiler prints these operations in generic syntax. With the
arguments numbered in input order, the body contains:

```mlir
%0 = "gpux.create_stream"() : () -> !gpux.StreamType
"gpux.memcpy"(%0, %arg1, %arg0)
    : (!gpux.StreamType, memref<3x7xf32>, memref<3x7xf32>) -> ()
"gpux.memcpy"(%0, %arg2, %arg1)
    : (!gpux.StreamType, memref<3x7xf32>, memref<3x7xf32>) -> ()
"gpux.destroy_stream"(%0) : (!gpux.StreamType) -> ()
```

Follow two different values through this listing. `%0` enters
each command and is destroyed once. `%arg1` switches from
destination to source. If the output is stale, the first
trace tells you where to investigate queue semantics; the
second tells you whether the compiler actually connected the
buffers in the intended order.

A stream operand alone is not proof of asynchronous overlap.
For example, the pinned IMEX SYCL wrapper calls `.wait()` on
the result of its memory copy. Check the runtime behind the
call before inferring concurrency from printed IR.

## Operation reference

::: {.op-index dialect="gpux"}
:::

The dialect defines these runtime-handle types:

```text
!gpux.OpaqueType
!gpux.DeviceType
!gpux.ContextType
!gpux.StreamType
```

During lowering to LLVM, these GPUX handle types are converted to opaque LLVM pointers.

## Device, Context, and Stream Ops

`gpux.create_device` creates a GPU device handle from an input device value and returns `!gpux.DeviceType`. The RFC describes this as creating a SYCL or Level Zero device handle.

`gpux.create_context` creates a context from a `!gpux.DeviceType` and returns `!gpux.ContextType`. Contexts are the runtime scope in which resources and commands are associated with a device.

`gpux.create_stream` creates a stream or queue. It takes optional device and context operands and returns `!gpux.StreamType`. In the conversion implementation, if a function does not already contain a `gpux.create_stream`, the `convert-gpu-to-gpux` pass inserts one at the start of the single-block function and inserts `gpux.destroy_stream` before the terminator.

`gpux.destroy_device`, `gpux.destroy_context`, and `gpux.destroy_stream` release the corresponding runtime handles. In the current GPU-to-GPUX conversion, only stream creation and destruction are automatically inserted. Device and context operations are part of the dialect surface but are not the main path used by the conversion patterns in this revision.

## Stream-Aware GPU Ops

`gpux.alloc` is the GPUX version of `gpu.alloc`. It allocates a memref on a GPU stream. It keeps upstream GPU allocation concepts such as async dependencies, dynamic sizes, symbol operands, and `hostShared`, but adds the `!gpux.StreamType` operand. Its result is the allocated memref, with an optional async token.

`gpux.dealloc` is the stream-aware version of `gpu.dealloc`. It takes async dependencies, a stream, and the memref to free. The stream says where the deallocation is queued.

`gpux.launch_func` is the stream-aware version of `gpu.launch_func`. It has async dependencies, a stream, a kernel symbol reference, grid sizes, block sizes, optional dynamic shared memory size, and kernel operands. The op exposes helpers to retrieve the kernel module name and kernel function name. Its result is an optional async token.

`gpux.wait` waits for operations associated with a stream. It extends `gpu.wait` by adding the stream operand.

`gpux.memcpy` copies between two memrefs on a stream. It keeps the memory effects of reading the source and writing the destination. `gpux.memset` writes a scalar value into a destination memref on a stream.

These six stream-aware operations are the core reason GPUX exists. They preserve the upstream GPU programming model while making stream scheduling explicit.

## Conversion into GPUX

The pass `convert-gpu-to-gpux` converts selected upstream GPU operations into GPUX operations. It is implemented as greedy rewrite patterns, not a full dialect conversion target.

The helper `getGpuStream` looks for an existing `gpux.create_stream` in the single block of the surrounding `func.func`. If it finds one, all converted operations use that stream. If it does not find one, it inserts `gpux.create_stream` at the start of the block and inserts `gpux.destroy_stream` before the terminator.

The pass rewrites:

```text
gpu.alloc       -> gpux.alloc
gpu.dealloc     -> gpux.dealloc
gpu.launch_func -> gpux.launch_func
gpu.wait        -> gpux.wait
gpu.memcpy      -> gpux.memcpy
gpu.memset      -> gpux.memset
```

For `gpu.launch_func`, the converter looks up the referenced `gpu.module` and `gpu.func`, preserves grid and block sizes, preserves dynamic shared memory, passes through kernel operands, and adds the stream operand. Async tokens and async dependencies are preserved where present.

This conversion implies that all converted host-side GPU activity in the function is queued on one visible stream unless the IR already introduced a stream.

## Conversion Out of GPUX

The pass `convert-gpux-to-llvm` lowers GPUX operations to LLVM dialect plus GPU runtime wrapper calls. It also calls MLIR's existing `populateGpuToLLVMConversionPatterns`, then adds GPUX-specific type conversions and patterns through `populateGpuxToLLVMPatternsAndLegality`.

The runtime wrapper calls used by the lowering include:

```text
gpuCreateStream
gpuStreamDestroy
gpuMemAlloc
gpuMemFree
gpuMemCopy
gpuModuleLoad
gpuModuleUnload
gpuKernelGet
gpuLaunchKernel
gpuWait
```

The type converter maps `!gpux.OpaqueType`, `!gpux.StreamType`, `!gpux.DeviceType`, and `!gpux.ContextType` to LLVM pointer type.

`gpux.create_stream` lowers to `gpuCreateStream`. In the current implementation, the conversion passes null device and context pointers for the workflow where no explicit device and context are provided.

`gpux.destroy_stream` lowers to `gpuStreamDestroy`.

`gpux.alloc` lowers to `gpuMemAlloc`, computes the memref byte size, uses a fixed 64-byte alignment, passes the `hostShared` flag, and constructs an LLVM memref descriptor with the allocated pointer, aligned pointer, offset, sizes, and strides.

`gpux.dealloc` extracts the allocated pointer from the converted memref descriptor and lowers to `gpuMemFree`.

`gpux.memcpy` computes the total byte size from the source memref shape and element size, computes source and destination element pointers from their memref descriptors, and lowers to `gpuMemCopy`.

`gpux.launch_func` lowers to a sequence of runtime calls. It extracts the serialized GPU binary from an attribute on the `gpu.module`, materializes it as an LLVM global string, calls `gpuModuleLoad`, creates a global C string for the kernel name, calls `gpuKernelGet`, builds the kernel parameter array and event dependency array on the stack, and calls `gpuLaunchKernel`. If the launch is not async, it emits `gpuWait` on the stream and erases the launch. If the launch is async, it returns the event as the async token.

The conversion also removes `gpu.module` operations after their binary contents have been consumed.

## Coverage Notes

The declared GPUX dialect surface is larger than the lowering patterns visible in this revision. The LLVM lowering explicitly adds patterns for stream create and destroy, allocation, deallocation, memcpy, launch, and GPU module removal. It uses `gpuWait` internally for non-async launches. The registered list has no standalone patterns for `gpux.wait`, `gpux.memset`, `gpux.create_device`, `gpux.create_context`, `gpux.destroy_device`, or `gpux.destroy_context`. Since the conversion target marks the GPUX dialect illegal, those operations would need patterns or be absent for a successful full pipeline.

For example, a pass can successfully produce `gpux.memset` without this particular LLVM conversion being able to consume it. Check both conversion boundaries.

## Check the generated calls without a GPU

Lower the host function before converting GPUX. This gives
the conversion the LLVM representation of its buffer arguments.

```bash
imex-opt streams.mlir --convert-func-to-llvm --convert-gpux-to-llvm \
  --reconcile-unrealized-casts -o calls.mlir
```

Find both `llvm.call @gpuMemCopy` instructions. The order is
stream, destination pointer, source pointer, **number of bytes**.
Each copy moves `3 * 7 * 4 = 84` bytes. Do not expect to find
a literal 84: the wrapper can multiply dimensions extracted
from memref descriptors by the size of an `f32`.

The [C harness](../examples/ecosystem/check-copy.c) provides
three stand-in runtime functions. It requires a native 64-bit
build with 64-bit descriptor indices. Use matching LLVM tools
and a C compiler on Linux, keeping assertions enabled.

```bash
mlir-translate --mlir-to-llvmir calls.mlir |
  llc -filetype=obj -relocation-model=pic -o copies.o
cc -std=c11 examples/ecosystem/check-copy.c copies.o -o check-copy
./check-copy
```

Expected: `1 stream, 2 copies of 84 bytes, 21 matching values`.
The harness checks the identity of the stream, the direction
of each transfer, the size and destruction order before
comparing all 21 elements. It performs the copies with host
`memcpy`. This tests the **calling convention** and generated
arguments, not device accessibility, queue scheduling or GPU
performance.

For a negative test, change the scratch type in all three
places to `memref<3x7xf32, 1>`. The first conversion can still
thread a stream through both copies. In this build the second
conversion produces an operand type mismatch: `!llvm.ptr<1>`
does not match the wrapper's `!llvm.ptr`. The problem is now
the address-space agreement between compiler and runtime.
Removing a real device's address space to silence that error
would not establish that the host can dereference its pointer.

## Sources and tests

- [Dialect definitions](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/include/imex/Dialect/GPUX/IR/GPUXOps.td)
- [Where the conversion finds or creates the stream](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Conversion/GPUToGPUX/GPUToGPUX.cpp#L36)
- [Memory-space example at the first boundary](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Conversion/GPUToGPUX/gpux-memcpy.mlir)
- [Byte calculation and call generation](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Conversion/GPUXToLLVM/GPUXToLLVMPass.cpp#L212)
- [The SYCL implementation of the copy](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/ExecutionEngine/SYCLRUNTIME/SyclRuntimeWrappers.cpp#L206)
- [Stream lifetime in LLVM IR](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Conversion/GPUXToLLVM/create-destroy-stream.mlir)
