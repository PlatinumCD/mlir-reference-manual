# Intel IMEX `region` Dialect

Imagine two identical loops. One fills a buffer on the host;
the other should run on a GPU. Both contain the same index
arithmetic and the same store. What will tell a later pass
which one to turn into a kernel?

IMEX can carry this decision on an enclosing operation.
`region.env_region` marks **where a piece of work belongs**.
A rewrite may replace the arithmetic inside without having
to copy a device label onto every new instruction.

There are two uses of the word *region* here. A
[region in MLIR](terminology/region.md) is a structural part
of an operation that contains blocks. The IMEX `region`
**dialect** defines a particular operation with such a body,
an environment attribute and a way to return values.
An `scf.if` also contains regions, but it has no obligation to
understand an IMEX device label.

## Follow a value through two environments

[placement.mlir](../examples/ecosystem/placement.mlir) computes
`x * scale + bias`. Use 5, 8 and 2. At which point does 40
become visible outside the first set of braces?

```mlir
func.func @tag(%x: i32, %scale: i32, %bias: i32) -> i32 {
  %product = region.env_region #region.gpu_env<device = "XeGPU"> -> i32 {
    %p = arith.muli %x, %scale : i32
    region.env_region_yield %p : i32
  }
  %result = region.env_region #region.gpu_env<device = "XeGPU"> -> i32 {
    %y = arith.addi %product, %bias : i32
    region.env_region_yield %y : i32
  }
  return %result : i32
}
```

1. The first body reads `%x` and `%scale` directly. Both
   definitions dominate the wrapper. This operation does not
   isolate its body from the surrounding scope.
2. The multiply defines `%p` **inside**. It cannot be named
   outside the braces. Yielding it makes 40 available through
   the wrapper result `%product`. The yield does not return
   from the function.
3. The second body uses `%product` and `%bias`. It yields
   42 to `%result`; `func.return` passes that to the caller.

The wrapper runs its body once. Nothing here describes block
counts, transfers, a stream or a launch. With or without these
annotations, the arithmetic still has one multiply and one add.

## Watch a boundary disappear

```bash
imex-opt examples/ecosystem/placement.mlir --canonicalize
imex-opt examples/ecosystem/placement.mlir --drop-regions
```

The first command keeps **one** wrapper. The two environments
are equal, the operations are adjacent and their explicit
argument lists are both empty. The add now uses the result of
the multiply directly. The intermediate product no longer
needs to cross a boundary, so only 42 has to leave the body.

The second command starts again from the original file. It
leaves **zero** wrappers and returns the add directly. The
mathematical result is the same. The information available to
a subsequent placement pass is quite different.

As a control, change only the first environment from
`#region.gpu_env<device = "XeGPU">` to `"XeGPU"`. The file
still parses, but canonicalization now leaves **two** wrappers.
A string and a GPU attribute containing that string are distinct
objects. This also explains why the `"protect_copy_op"` marker
used by [NDArray](imex-ndarray.md) is not a device request.

## Recognizing GPU placement

The dialect defines one concrete attribute:

```text
#region.gpu_env<device = "...">
```

`#region.gpu_env` is represented by `GPUEnvAttr`. Its current parameter is a
string attribute named `device`. The string identifies the target device or
runtime filter. Examples in the IMEX sources use values such as `"XeGPU"`,
`"gpu"`, `"test"`, and `"opencl:gpu:0"`.

The attribute is important because helper predicates such as `isGpuRegion`
recognize GPU regions by checking whether the `environment` attribute is a
`GPUEnvAttr`. That means a region with a plain string environment may still be a
valid `region.env_region`, but GPU-specific passes will not treat it as a GPU
placement marker unless the environment is a `#region.gpu_env`.

## Operation reference

::: {.op-index dialect="region"}
:::

`region.env_region` groups operations under an environment. It has:

- an `environment` attribute;
- optional SSA operands called `args`;
- optional variadic results;
- one single-block body region;
- an implicit `region.env_region_yield` terminator.

Its assembly shape is:

```text
%result = region.env_region #region.gpu_env<device = "XeGPU">
    %arg0 : index -> tensor<16xf32> {
  ...
  region.env_region_yield %value : tensor<16xf32>
}
```

`region.env_region_yield` terminates the body of `region.env_region`. Its
operands become the parent region operation's results. If the parent has no
results, the yield may have no operands and the custom printer can omit it in
simple cases.

## Bufferization behavior

IMEX registers external bufferization interfaces for both region operations.
This lets the region wrapper survive tensor-to-buffer lowering.

For `region.env_region`, tensor operands are converted to buffers before being
passed into the new region operation. Result types are inferred by converting
the operands of the terminator to buffers. The operation is recreated with
bufferized operands and result types, then the original region body is moved
into the new operation.

For `region.env_region_yield`, yielded tensor values are converted to buffers.
Yield operands are treated as equivalent to the corresponding parent operation
results and must bufferize in place. In beginner terms, bufferization keeps the
environment wrapper but changes the values crossing its boundary from tensors
to memrefs when needed.

## Transformations and conversions

`drop-regions` removes `region.env_region` operations. It inlines the body into
the parent block, erases the `region.env_region_yield`, and replaces the region
operation's results with the yielded values. Use this when later lowering no
longer needs the environment annotation.

`convert-region-parallel-loops-to-gpu` applies MLIR's SCF parallel-loop-to-GPU
conversion only inside GPU regions. It walks the IR, collects
`region.env_region` operations whose environment is `#region.gpu_env`, and runs
the conversion on those collected regions. This means a mapped `scf.parallel`
outside a GPU region can remain an `scf.parallel`, while the same shape inside a
GPU environment can become `gpu.launch`.

`add-gpu-regions` is an NDArray transformation, but it is one of the most
important producers of `region` IR. When an NDArray operation works on types
with a `GPUEnvAttr`, the pass creates a `region.env_region` with that GPU
environment, moves the operation inside, and yields the result.

`insert-gpu-allocs` and `insert-gpu-copy` are general IMEX transformations that
use region placement. `insert-gpu-allocs` can restrict GPU allocation rewriting
to allocations inside GPU regions through its `in-regions` option.
`insert-gpu-copy` converts `memref.copy` to `gpu.memcpy` when the copy appears
inside an environment region.

`convert-ndarray-to-linalg` depends on the Region dialect because NDArray
lowering may need to preserve environment placement while replacing high-level
array operations with Linalg, Tensor, MemRef, and bufferization constructs.

## Does the order of passes matter?

[placed-loop.mlir](../examples/ecosystem/placed-loop.mlir)
contains the four-element fill. The mapping assigns the single
loop dimension to the GPU's x block index. The GPU environment
selects *which loop* is eligible; the mapping specifies *which
index* should execute one iteration.

```mlir
func.func @fill(%dst: memref<4xi32>, %value: i32) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  region.env_region #region.gpu_env<device = "XeGPU"> {
    scf.parallel (%i) = (%zero) to (%four) step (%one) {
      memref.store %value, %dst[%i] : memref<4xi32>
    } {mapping = [#gpu.loop_dim_map<processor = block_x,
         map = (d0) -> (d0), bound = (d0) -> (d0)>]}
    region.env_region_yield
  }
  return
}
```

Compare these pipelines. In each case the wrapper itself will
be gone by the time you read the output.

```bash
imex-opt examples/ecosystem/placed-loop.mlir \
  --convert-region-parallel-loops-to-gpu --drop-regions --canonicalize
imex-opt examples/ecosystem/placed-loop.mlir \
  --drop-regions --convert-region-parallel-loops-to-gpu --canonicalize
```

| Order | What remains | How to read the index |
|:--|:--|:--|
| Convert, then drop | `gpu.launch` | Four blocks of one thread each. Block 2 writes slot 2. |
| Drop, then convert | `scf.parallel` | Iteration 2 still writes slot 2, with no GPU launch specified. |

The specialized conversion searches for GPU environments.
Removing the wrapper first removes its selection criterion.
A surviving loop can therefore be a consequence of **pass
order**, even with a perfectly good mapping.

What has the first pipeline *not* proved? It says nothing
about whether the host's buffer is accessible on that device.
Look for allocation and transfer decisions separately, then
follow [GPU](gpu.md) or [GPUX](imex-gpux.md) lowering. Printing
a launch is not a device execution test.

## Sources and tests

- [Dialect definitions](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/include/imex/Dialect/Region/IR/RegionOps.td)
- [Checks that guard adjacent-region merging](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Dialect/Region/IR/RegionOps.cpp#L102)
- [Yield cleanup and merge tests](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Dialect/Region/Transforms/RegionCanonicalize.mlir)
- [Bufferizing the boundary](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Dialect/Region/Transforms/BufferizableOpInterfaceImpl.cpp)
- [Mapped loops with and without placement](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Conversion/SCFToGPU/RegionParallelLoopToGpu.mlir)
- [Replacing results while removing a wrapper](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Conversion/DropRegions/DropRegions.cpp)
