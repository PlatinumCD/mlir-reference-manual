# `mpi` Dialect

Two processes collect a sample each. Rank 0 has 1 and rank 1 has 2.
Both processes need the ordered pair `[1, 2]`. What should the
receive buffer hold on *each* process: one integer because it sent
one, or two because everyone contributed?

The **Message Passing Interface** (MPI) connects processes that
cannot assume ordinary loads from each other's memory. The `mpi`
dialect makes the communicator, buffer types, message matching and
collective operation visible to the compiler. It still takes a
distributed algorithm to decide who participates and how much
storage is required.

## Trace a two-process collective

The complete [gather.mlir](../examples/gather.mlir) initializes MPI,
checks that the world contains exactly two processes, gathers
the pair, reduces the sum, checks the answers on each process and
finalizes MPI. Here is the central fragment. The surrounding
function supplies the world communicator, constants and rank.

```mlir
%value = arith.addi %r, %one : i32
%send = memref.alloca() : memref<1xi32>
%recv = memref.alloca() : memref<2xi32>
memref.store %value, %send[%zero] : memref<1xi32>
mpi.allgather(%send, %recv, %world)
    : memref<1xi32>, memref<2xi32>
```

Each process has its own allocations. Rank 0 writes 1 in its
send buffer and rank 1 writes 2. After the collective, each receive
buffer holds both contributions in rank order. For this equal-count
gather the number of elements received **from each rank** is one.
The total capacity needed is two. With four ranks contributing
three elements each, each receive buffer needs twelve elements.
See the [MPI_Allgather interface](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Allgather.3.html)
for the distinction between count per sender and total storage.

Why check the process count before the collective? The example
uses fixed-size buffers. Every participant obtains the same world
size, so they either all enter the gather or all take the rejection
path. If only rank zero entered the collective, it could wait for
participants that never arrive. A valid MLIR type does not prove
global agreement on communication order.

## Compile and run both ranks

The example selects Open MPI with the module's `dlti` property.
Use a Bash shell, an LLVM build with `mlir-opt`, `mlir-translate` and `llc`, and an Open MPI
installation with matching `mpicc` and `mpiexec`. These commands
produce a native executable in a local build directory.

```bash
set -eo pipefail
mkdir -p build/mpi
mlir-opt examples/gather.mlir --convert-to-llvm --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir -o build/mpi/gather.ll
grep -q '@ompi_mpi_comm_world' build/mpi/gather.ll
grep -q '@ompi_mpi_op_sum' build/mpi/gather.ll
llc -filetype=obj -relocation-model=pic build/mpi/gather.ll -o build/mpi/gather.o
mpicc build/mpi/gather.o -o build/mpi/gather
mpiexec -n 2 build/mpi/gather
```

The program prints nothing on success. Each process checks
that its pair is `[1, 2]` and its sum is 3, then returns status
zero. A wrong pair or sum produces status one. With a single process,
the example skips communication, finalizes MPI and returns status
two. The launcher may report a nonzero process exit as a job error.
These are intentional checks in the example, not standard MPI
error codes.

The two `grep` checks stop the script **before linking** if the
generated LLVM IR lacks the expected Open MPI communicator or
sum operator. Inspect `build/mpi/gather.ll`. This revision passes
`ptr @ompi_mpi_comm_world` to `MPI_Comm_size` and
`ptr @ompi_mpi_op_sum` to `MPI_Allreduce`.

Why check the IR if the linker can find `MPI_Comm_size`?
MPICH and Open MPI can expose the **same function name** with
different handle representations. An older spelling such as
`module attributes {dlti.map = ...}` can parse but fail to set
the property this lowering queries. The default integer handle
is not an Open MPI communicator pointer. A program can link
successfully and fail on its first communicator query. Compare
the [DLTI example](dlti.md) and the
[implementation selector](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp#L420)
when changing toolchains.

## Choose the communication from the answer you need

Compare the second collective in the same file:

```mlir
%sum = memref.alloca() : memref<1xi32>
mpi.allreduce(%send, %sum, MPI_SUM, %world)
    : memref<1xi32>, memref<1xi32>
```

Both ranks get the sum **3**. One integer per rank suffices for
the result, but neither rank can recover the ordered pair from
the sum alone. If each needs only
one partition of a reduced array, a reduce-scatter can avoid
replicating the whole result. If only one neighbor needs a boundary
row, a point-to-point exchange may be sufficient.

For a distributed tensor computation, [`shard`](shard.md) can
describe which logical axis is distributed before choosing an
MPI operation. Use `mpi` when the implementation needs an explicit
communicator, buffer layout and participation protocol.

## Core concepts

### Processes, Rank, and Size

MPI programs run as multiple processes.

Each process has:

- A rank: its integer identity within a communicator.
- A communicator size: the number of processes in that communicator.

In the `mpi` dialect:

```mlir
%comm = mpi.comm_world : !mpi.comm
%rank = mpi.comm_rank(%comm) : i32
%size = mpi.comm_size(%comm) : i32
```

`%rank` and `%size` are ordinary `i32` values. The communicator itself has type
`!mpi.comm`.

### Communicators

A communicator identifies a group of processes that can communicate.

`mpi.comm_world` returns the predefined world communicator:

```mlir
%comm = mpi.comm_world : !mpi.comm
```

`mpi.comm_split` partitions a communicator into sub-communicators:

```mlir
%new = mpi.comm_split(%comm, %color, %key) : !mpi.comm
```

The color chooses the subgroup. The key chooses ordering within the new
communicator.

### Memrefs as MPI Buffers

MPI sends and collectives operate on buffers.

The MLIR dialect uses memrefs rather than raw pointers:

```mlir
mpi.send(%buf, %tag, %dest, %comm) : memref<16xf32>, i32, i32
```

During LLVM lowering, the memref descriptor is converted into:

- A data pointer.
- An element count.
- An MPI datatype derived from the element type.

This is why the dialect is easier to use from MLIR than raw C calls. It keeps
buffer shape and element type visible until lowering.

### Optional Return Values

Most MPI dialect operations can optionally return `!mpi.retval`.

With no return value:

```mlir
mpi.send(%buf, %tag, %dest, %comm) : memref<16xf32>, i32, i32
```

With a return value:

```mlir
%err = mpi.send(%buf, %tag, %dest, %comm)
  : memref<16xf32>, i32, i32 -> !mpi.retval
```

The return value represents the integer status returned by the underlying MPI
call. It can be checked with `mpi.retval_check` or mapped to an error class
with `mpi.error_class`.

In this revision, the MPI-to-LLVM patterns for `mpi.init` and `mpi.finalize`
replace the op with an MPI call returning `i32`, so the best-tested lowering
form captures their optional return value.

### Blocking and Nonblocking Communication

Blocking point-to-point operations, shown as separate sender and
receiver fragments:

```mlir
mpi.send(%buf, %tag, %dest, %comm) : memref<16xf32>, i32, i32
mpi.recv(%buf, %tag, %source, %comm) : memref<16xf32>, i32, i32
```

Nonblocking point-to-point communication:

```mlir
%req = mpi.isend(%buf, %tag, %dest, %comm)
  : memref<16xf32>, i32, i32 -> !mpi.request
mpi.wait(%req) : !mpi.request
```

The request handle has type `!mpi.request`.

The nonblocking operations are present in the dialect. The current MPI-to-LLVM
pattern registration in this revision does not include lowering patterns for
`mpi.isend`, `mpi.irecv`, or `mpi.wait`.

### Collectives

Collectives involve all processes in a communicator.

The dialect currently includes:

- `mpi.allgather`
- `mpi.allreduce`
- `mpi.reduce_scatter_block`
- `mpi.barrier`

These are useful targets for lowering higher-level distributed operations such
as all-reduce or shard gather/scatter operations.

### Implementation Choice through DLTI

The MPI-to-LLVM lowering has implementation traits for MPICH-compatible MPI and
Open MPI.

Try compiling a function that expects its caller to have initialized
MPI. Which part of the generated function signature depends on the
MPI library?

```mlir
module <{dlti = #dlti.map<"MPI:Implementation" = "OpenMPI">}> {
  func.func @size() -> i32 {
    %world = mpi.comm_world : !mpi.comm
    %n = mpi.comm_size(%world) : i32
    return %n : i32
  }
}
```

Run `mlir-opt --convert-to-llvm` on the module. The declaration
of `MPI_Comm_size` has two pointer arguments. Change only
`"OpenMPI"` to `"MPICH"`. Now the first argument is `i32`; the
second is still a pointer to storage for the answer. The operation
returned a size in both inputs. What changed is how a library
routine identifies the communicator.

Recognized values include:

- `"MPICH"`
- `"OpenMPI"`

If no implementation is specified, or an unknown value is used, the lowering
defaults to MPICH behavior.

The same `dlti` property can carry a rank and world size for
canonicalization and Shard-to-MPI:

```mlir
module <{dlti = #dlti.map<"MPI:comm_world_rank" = 5,
                         "MPI:comm_world_size" = 12>}> {
  func.func @who() -> (i32, i32) {
    %world = mpi.comm_world : !mpi.comm
    %rank = mpi.comm_rank(%world) : i32
    %size = mpi.comm_size(%world) : i32
    return %rank, %size : i32, i32
  }
}
```

With `mlir-opt --canonicalize`, `@who` returns constants 5 and 12.
That answer is baked into **this** program. Launching another copy
on rank 7 does not change the 5 back into a runtime query. A single
binary meant for every rank should not assume it is always rank 5.

## Operations

::: {.op-index dialect="mpi"}
:::

### Lifecycle Operations

`mpi.init`
: Initializes the MPI library, equivalent to `MPI_Init(NULL, NULL)`. Passing
  `argc` and `argv` is not currently supported. It may return `!mpi.retval`.

`mpi.finalize`
: Finalizes the MPI library, equivalent to `MPI_Finalize()`. After finalization
  most MPI calls must not be made. It may return `!mpi.retval`.

### Communicator Operations

`mpi.comm_world`
: Returns the predefined world communicator as `!mpi.comm`.

`mpi.comm_rank`
: Returns the rank of the current process in a communicator as `i32`. It may
  also return `!mpi.retval`.

`mpi.comm_size`
: Returns the communicator size as `i32`. It may also return `!mpi.retval`.

`mpi.comm_split`
: Splits a communicator into sub-communicators using `color` and `key` `i32`
  values. It returns a new `!mpi.comm` and may also return `!mpi.retval`.

### Point-to-Point Operations

`mpi.send`
: Blocking send of a memref buffer to a destination rank with a tag and
  communicator. It may return `!mpi.retval`.

`mpi.recv`
: Blocking receive into a memref buffer from a source rank with a tag and
  communicator. The current operation ignores MPI status. It may return
  `!mpi.retval`.

`mpi.isend`
: Begins a nonblocking send and returns an `!mpi.request`. It may also return
  `!mpi.retval`.

`mpi.irecv`
: Begins a nonblocking receive and returns an `!mpi.request`. It may also
  return `!mpi.retval`.

`mpi.wait`
: Waits for an `!mpi.request` to complete. The current operation ignores MPI
  status. It may return `!mpi.retval`.

### Collective Operations

`mpi.barrier`
: Blocks until all processes in the communicator reach the barrier. It may
  return `!mpi.retval`.

`mpi.allgather`
: Collects a contribution from every process and stores the gathered result in
  each process's receive buffer. It may return `!mpi.retval`.

`mpi.allreduce`
: Reduces values across all processes and stores the result in the receive
  buffer of every process. The reduction operation is an MPI reduction enum
  such as `MPI_SUM`, `MPI_MAX`, or `MPI_MIN`.

`mpi.reduce_scatter_block`
: Reduces values across all processes, then scatters equal-sized result blocks
  to each process. The send and receive buffers must have the same element
  type.

### Error Operations

`mpi.retval_check`
: Compares an `!mpi.retval` against an MPI error class attribute such as
  `<MPI_SUCCESS>` and returns `i1`.

`mpi.error_class`
: Maps an MPI return value to a known MPI error class, equivalent to
  `MPI_Error_class`.

### MPI Types

The dialect defines:

- `!mpi.comm`: communicator handle.
- `!mpi.request`: asynchronous request handle.
- `!mpi.retval`: MPI function return value or error code.
- `!mpi.status`: receive status handle. The current receive and wait ops still
  use `MPI_STATUS_IGNORE` in their descriptions/lowerings rather than exposing
  full status handling.

### MPI Attributes

MPI error classes are represented by `#mpi.errclass` attributes and used by
`mpi.retval_check`.

MPI reduction operations are represented by `MPI_ReductionOpEnum` values used
by collectives. The defined reduction names include:

- `MPI_OP_NULL`
- `MPI_MAX`
- `MPI_MIN`
- `MPI_SUM`
- `MPI_PROD`
- `MPI_LAND`
- `MPI_BAND`
- `MPI_LOR`
- `MPI_BOR`
- `MPI_LXOR`
- `MPI_BXOR`
- `MPI_MINLOC`
- `MPI_MAXLOC`
- `MPI_REPLACE`

## Transformations

### Canonicalization

The MPI dialect has canonicalization patterns for:

- `mpi.comm_rank`
- `mpi.comm_size`
- `mpi.send`
- `mpi.recv`
- `mpi.isend`
- `mpi.irecv`

`mpi.comm_rank` and `mpi.comm_size` can fold to constants when:

- The communicator comes from `mpi.comm_world`.
- The module has entries in its `dlti` property for `MPI:comm_world_rank` or
  `MPI:comm_world_size`.

What if the same function asks for two sizes?

```mlir
module <{dlti = #dlti.map<"MPI:comm_world_size" = 12>}> {
  func.func @which_size(%team: !mpi.comm) -> (i32, i32) {
    %world = mpi.comm_world : !mpi.comm
    %a = mpi.comm_size(%world) : i32
    %b = mpi.comm_size(%team) : i32
    return %a, %b : i32, i32
  }
}
```

Run `mlir-opt --canonicalize`. The first result becomes the constant
12. The second still comes from `mpi.comm_size`: the argument may
be a team of just three processes. Even if one caller happens to
pass the world communicator, the function must work for the other
callers too.

The send and receive canonicalizers can fold certain `memref.cast` operations
away when a dynamic-shape memref cast has a static-shape source.

### Shard to MPI

The main producer-side conversion is:

```text
convert-shard-to-mpi
```

This pass lowers supported `shard` communication operations to MPI operations.

It can introduce:

- `mpi.comm_world`
- `mpi.comm_rank`
- `mpi.comm_size`
- `mpi.comm_split`
- `mpi.allreduce`
- `mpi.allgather`
- `mpi.reduce_scatter_block`
- `mpi.send`
- `mpi.recv`
- `affine.delinearize_index`
- `memref.alloc`
- `bufferization.to_buffer`
- `bufferization.to_tensor`
- `linalg.copy`
- `scf` and `cf` control flow

The pass uses `MPI:comm_world_rank` from the `dlti` property when available. That lets
the conversion materialize process coordinates as constants in cases where the
rank is known statically.

For some tensor and non-leading-axis cases, the pass creates intermediate
buffers or transposes/copies data so the MPI collective sees a contiguous
memref layout.

## Conversions and lowering

### MPI to LLVM through `convert-to-llvm`

There is no standalone `convert-mpi-to-llvm` pass name in this revision.

Instead, MPI registers a conversion interface used by `convert-to-llvm`.

The registered MPI-to-LLVM patterns lower these operations:

- `mpi.init`
- `mpi.finalize`
- `mpi.comm_world`
- `mpi.comm_rank`
- `mpi.comm_size`
- `mpi.comm_split`
- `mpi.send`
- `mpi.recv`
- `mpi.allgather`
- `mpi.allreduce`
- `mpi.reduce_scatter_block`

The lowering emits LLVM dialect calls such as:

- `MPI_Init`
- `MPI_Finalize`
- `MPI_Comm_rank`
- `MPI_Comm_size`
- `MPI_Comm_split`
- `MPI_Send`
- `MPI_Recv`
- `MPI_Allgather`
- `MPI_Allreduce`
- `MPI_Reduce_scatter_block`

### ABI Handling

The lowering has implementation traits for MPICH-compatible MPI and Open MPI.

MPICH-style lowering uses integer constants for predefined handles such as
communicators, datatypes, and reduction operations.

Open MPI-style lowering uses external global symbols such as:

- `ompi_mpi_comm_world`
- `ompi_mpi_float`
- `ompi_mpi_double`
- `ompi_mpi_op_sum`

The selected implementation changes the LLVM types and calls that are emitted.

### Current Lowering Gaps

The dialect contains more operations than the current MPI-to-LLVM pattern set
lowers.

In this revision, registered MPI-to-LLVM patterns do not include:

- `mpi.isend`
- `mpi.irecv`
- `mpi.wait`
- `mpi.barrier`
- `mpi.retval_check`
- `mpi.error_class`

Those operations are still valid dialect operations. They just need additional
lowering support before a complete LLVM conversion pipeline can consume them.

Also note that `mpi.init` and `mpi.finalize` are defined with optional return
values, but the local conversion pattern replaces them with LLVM calls that
return `i32`. Capturing their `!mpi.retval` form is the safer path for current
LLVM lowering.

## More examples

### One-way point-to-point exchange

Call this helper on both processes **after** MPI initialization
and before finalization in a two-rank world. Rank 0 supplies an
initialized buffer. Rank 1 supplies receive space.

```mlir
func.func @send_to_one(%buf: memref<16xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  %rank = mpi.comm_rank(%comm) : i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %tag = arith.constant 17 : i32
  %sending = arith.cmpi eq, %rank, %zero : i32
  scf.if %sending {
    mpi.send(%buf, %tag, %one, %comm) : memref<16xf32>, i32, i32
  } else {
    mpi.recv(%buf, %tag, %zero, %comm) : memref<16xf32>, i32, i32
  }
  return
}
```

Both peers agree on tag 17, the communicator and the element type.
The peer operand is 1 at the sender and 0 at the receiver. The
tag precedes the peer in the MLIR operation.

### Compare collective buffer sizes

This helper assumes two ranks. Each contributes sixteen elements.
Each rank receives 32 gathered elements, 16 reduced elements or
8 reduced elements in its partition, respectively. The buffers
are separate. This example illustrates the dialect; check target
support and the reduction ABI before trying to link it.

```mlir
func.func @collectives(%send: memref<16xf32>, %all: memref<32xf32>,
                       %sum: memref<16xf32>, %piece: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allgather(%send, %all, %comm) : memref<16xf32>, memref<32xf32>
  mpi.allreduce(%send, %sum, MPI_SUM, %comm)
    : memref<16xf32>, memref<16xf32>
  mpi.reduce_scatter_block(%send, %piece, MPI_MAX, %comm)
    : memref<16xf32>, memref<8xf32>
  return
}
```

### Nonblocking requests

Each of two ranks passes the other rank's number as `%peer`.
The receive and send buffers must not overlap.

```mlir
func.func @exchange(%out: memref<16xf32>, %in: memref<16xf32>, %peer: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 17 : i32
  %read = mpi.irecv(%in, %tag, %peer, %comm)
    : memref<16xf32>, i32, i32 -> !mpi.request
  %write = mpi.isend(%out, %tag, %peer, %comm)
    : memref<16xf32>, i32, i32 -> !mpi.request
  mpi.wait(%read) : !mpi.request
  mpi.wait(%write) : !mpi.request
  return
}
```

Both requests are posted before either wait. Do not modify the
[send buffer](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Isend.3.html)
before send completion or access the
[receive buffer](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Irecv.3.html)
before receive completion. The operations parse in this dialect but
still need backend support beyond the conversion described above.

### Known Rank and Size

```mlir
module <{dlti = #dlti.map<"MPI:comm_world_size" = 12,
                       "MPI:comm_world_rank" = 5>}> {
  func.func @known_world() -> (i32, i32) {
    %comm = mpi.comm_world : !mpi.comm
    %size = mpi.comm_size(%comm) : i32
    %rank = mpi.comm_rank(%comm) : i32
    return %size, %rank : i32, i32
  }
}
```

After canonicalization, `%size` can become `arith.constant 12 : i32` and
`%rank` can become `arith.constant 5 : i32`.

## Review the protocol, not just a single rank

For every send, write down the intended receiver, communicator and
tag. For every collective, place the operations from each rank in
order and check that they match. For every request, identify the
completion event and which buffer must remain valid until then.

A small blocking send may appear to work because a particular
runtime buffers it. A larger message can expose a deadlock in the
same program. The one-way example above arranges a corresponding
receive on the other process. It never requires a process to
complete a blocking send to itself before posting a receive.

## Common mistakes

- The dialect is under active development and does not cover all of MPI 4.0.
- `mpi.init` currently models `MPI_Init(NULL, NULL)` only; passing `argc` and
  `argv` is not supported.
- Most return values are optional in the IR, but current lowering is best
  exercised when `mpi.init` and `mpi.finalize` return `!mpi.retval`.
- `mpi.recv` and `mpi.wait` currently use `MPI_STATUS_IGNORE`; full status
  handling is not exposed in the tested operations.
- Nonblocking ops are in the dialect, but `mpi.isend`, `mpi.irecv`, and
  `mpi.wait` are not in the current registered MPI-to-LLVM lowering pattern
  set.
- `mpi.barrier`, `mpi.retval_check`, and `mpi.error_class` also do not appear
  in the current MPI-to-LLVM pattern set.
- MPI collectives operate on memrefs. Shape, contiguity, and element type
  matter when lowering to raw MPI calls.
- MPI-to-LLVM lowering supports a limited set of element types for MPI datatype
  mapping, including common floats and 8/16/32/64-bit integer types.
- MPICH and Open MPI use different ABI representations. Set
  `"MPI:Implementation"` in DLTI when the target implementation matters.
- `convert-shard-to-mpi` may allocate and copy buffers to satisfy MPI layout
  requirements.

## Source references

Primary definitions:

- [`mlir/include/mlir/Dialect/MPI/IR/MPI.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MPI/IR/MPI.td)
- [`mlir/include/mlir/Dialect/MPI/IR/MPIOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MPI/IR/MPIOps.td)
- [`mlir/include/mlir/Dialect/MPI/IR/MPITypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MPI/IR/MPITypes.td)
- [`mlir/include/mlir/Dialect/MPI/IR/Utils.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MPI/IR/Utils.h)
- [`mlir/lib/Dialect/MPI/IR/MPI.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MPI/IR/MPI.cpp)
- [`mlir/lib/Dialect/MPI/IR/MPIOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MPI/IR/MPIOps.cpp)
- [`mlir/include/mlir/Conversion/ShardToMPI/ShardToMPI.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/ShardToMPI/ShardToMPI.h)
- [`mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ShardToMPI/ShardToMPI.cpp)
- [`mlir/include/mlir/Conversion/MPIToLLVM/MPIToLLVM.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/MPIToLLVM/MPIToLLVM.h)
- [`mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/test/Dialect/MPI/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/MPI)
- [`mlir/test/Conversion/MPIToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/MPIToLLVM)
- [`mlir/test/Conversion/ShardToMPI/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ShardToMPI)

All MPI dialect operations covered in this chapter:

- `mpi.allgather`
- `mpi.allreduce`
- `mpi.barrier`
- `mpi.comm_rank`
- `mpi.comm_size`
- `mpi.comm_split`
- `mpi.comm_world`
- `mpi.error_class`
- `mpi.finalize`
- `mpi.init`
- `mpi.irecv`
- `mpi.isend`
- `mpi.recv`
- `mpi.reduce_scatter_block`
- `mpi.retval_check`
- `mpi.send`
- `mpi.wait`

MPI-related conversion paths covered:

- `convert-shard-to-mpi`
- `convert-to-llvm`
- Shard to MPI communication lowering.
- MPI to LLVM dialect calls.
- MPICH and Open MPI ABI selection through DLTI.
