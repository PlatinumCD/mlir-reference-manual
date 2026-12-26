# `omp` Dialect

Ten jobs are ready and three workers are available. Asking each
worker to execute a loop from 0 to 9 schedules thirty pieces of
work. Dividing those ten iterations among the workers schedules
ten. In OpenMP those two programs can differ by a single wrapper
around the loop.

The `omp` dialect represents the execution and data-sharing rules
of OpenMP. It distinguishes creating a team, distributing iterations,
sharing or privatizing storage, and synchronizing access. These
decisions matter even when the body contains just one store.

## Start with the work, before choosing the runtime

In [positions.mlir](../examples/positions.mlir), each iteration
writes its own index into the corresponding element.

```mlir
func.func @positions(%output: memref<10xindex>) {
  %lo = arith.constant 0 : index
  %hi = arith.constant 10 : index
  %step = arith.constant 1 : index
  scf.parallel (%i) = (%lo) to (%hi) step (%step) {
    memref.store %i, %output[%i] : memref<10xindex>
    scf.reduce
  }
  return
}
```

The loop is legal to distribute because positions 0 through 9
refer to disjoint elements and there is no loop-carried dependency.
The empty `scf.reduce` terminates the parallel body here; there is
no accumulated result.

```bash
mlir-opt examples/positions.mlir --convert-scf-to-openmp='num-threads=3'
```

Find three layers in the output.

- `omp.parallel` requests a team. The requested number of threads
  appears as an operand. A request is not evidence of the actual
  team size available in every execution environment.
- `omp.wsloop` says the associated loop is workshared among the
  team members. This is the layer that avoids assigning a full
  copy of the iteration space to each thread.
- `omp.loop_nest` contains the induction variable, lower bound,
  upper bound and step. Its body contains the store inside an
  allocation scope.

One possible distribution with three workers is 0 through 3,
4 through 6, and 7 through 9. The program should not rely on
that particular partition. Its result is the ten-element array
`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` regardless of which worker
handles position 7.

## Why a passing output test can hide a race

If every worker ran the entire ordinary loop on the shared output,
each would write 7 into position 7. A final check might see 7 every
time. Those unsynchronized concurrent writes would still be wrong.
The result alone would fail to test the worksharing contract.

Inspect both the wrapper and the address calculation. Replace the
store index with a constant zero and the original workshared loop
has a race too: distributing iterations does not distribute an
address that every iteration writes. If the goal is to add all
indices, express a reduction with a private partial sum and a
combiner rather than updating one shared scalar without protection.

## Find the boundary with the runtime

```bash
mlir-opt examples/positions.mlir --convert-scf-to-openmp='num-threads=3' \
  --convert-openmp-to-llvm --convert-to-llvm --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir
```

Inspect the MLIR before the pipe as well as the final LLVM IR.
OpenMP operations can survive the type conversion because the LLVM
translator knows how to implement them. In the translated output
on this build, `__kmpc_fork_call` launches the parallel work, a
static loop initialization call supplies work bounds, and a
barrier appears around work completion. The generated code depends
on a compatible OpenMP runtime. Translating it successfully is
different from linking and running it.

This distinction helps diagnose a missing pass. A surviving
`omp.parallel` does not imply a translation error in a driver with
the OpenMP translator. A surviving custom dialect operation with
no translation interface is a different situation.

## How long must shared data live?

Worksharing inside a synchronous parallel region is only one case.
A deferred task can outlive the code that created it. A mapping
to a target device also needs an answer to which copy is current
and how it will be returned. Clauses such as `private`, `map` and
`nowait` carry consequences for allocation, lifetime and ordering.
Dropping one because it has no obvious scalar result is not a
neutral transformation.

Use [`scf.parallel`](scf.md) when independence is the important
fact and the implementation is open. Choose `omp` when the next
stage must respect a particular team, worksharing, task or offload
contract.

## Core concepts

### OpenMP Directives as Operations

Most OpenMP directives become operations with regions and clauses.

For example:

```mlir
omp.parallel {
  omp.barrier
  omp.terminator
}
```

The operation is not just a generic region. It means OpenMP parallel execution,
with OpenMP rules for teams of threads, data sharing, reductions, and barriers.

### Clauses Become Operands and Attributes

OpenMP clauses such as `if`, `num_threads`, `private`, `reduction`, `schedule`,
`map`, and `nowait` are represented through operation operands and attributes.

This makes clauses visible to MLIR verification and transformation passes.

### Loop Wrappers and Loop Nests

The dialect separates wrapper directives from the rectangular loop nest:

- `omp.wsloop` models a worksharing loop directive.
- `omp.simd` models SIMD execution.
- `omp.distribute` models distribution across teams.
- `omp.loop_nest` holds the rectangular loop bounds, steps, and induction
  variables.

This separation lets one loop nest be wrapped by several OpenMP semantics.

### OpenMP Target Offload

OpenMP target offload uses operations such as:

- `omp.target`
- `omp.target_data`
- `omp.target_enter_data`
- `omp.target_exit_data`
- `omp.target_update`
- `omp.map.info`
- `omp.map.bounds`

These describe how host values are mapped to device execution.

### OpenMP Conversion to LLVM is Not Erasure

`convert-openmp-to-llvm` converts the IR around OpenMP to LLVM-compatible types
and operations, but OpenMP operations can remain as OpenMP operations. This is
different from a dialect that lowers completely to `llvm.*` ops in one step.

## Operations

::: {.op-index dialect="omp"}
:::

The OpenMP dialect defines 72 operations.

### Parallel, Teams, and Region Structure

Core region operations:

- `omp.parallel`
- `omp.teams`
- `omp.scope`
- `omp.terminator`
- `omp.yield`

Single-thread or selected-thread regions:

- `omp.single`
- `omp.master`
- `omp.masked`

Sections:

- `omp.sections`
- `omp.section`

Workshare wrappers:

- `omp.workshare`
- `omp.workshare.loop_wrapper`
- `omp.workdistribute`

### Loops, Worksharing, SIMD, and Loop Transform Handles

Loop representation and wrappers:

- `omp.loop_nest`
- `omp.loop`
- `omp.wsloop`
- `omp.simd`
- `omp.distribute`

Canonical-loop and transformation support:

- `omp.new_cli`
- `omp.canonical_loop`
- `omp.tile`
- `omp.fuse`
- `omp.unroll_heuristic`

These model OpenMP-compatible canonical loop information and transformations.

A request to unroll a loop is different from a request to
distribute it. `omp.unroll_full` asks for complete unrolling.
`omp.unroll_partial` can leave a loop containing several copies
of the body. In neither case does the request itself create
new worker threads.

### Tasks

Tasking operations include:

- `omp.task`
- `omp.taskgroup`
- `omp.taskwait`
- `omp.taskyield`
- `omp.taskloop.context`
- `omp.taskloop.wrapper`

Use these for OpenMP task semantics, including task loop lowering support.

### Synchronization and Atomics

Synchronization operations:

- `omp.barrier`
- `omp.flush`
- `omp.critical`
- `omp.critical.declare`
- `omp.ordered`
- `omp.ordered.region`
- `omp.cancel`
- `omp.cancellation_point`
- `omp.scan`

Atomic operations:

- `omp.atomic.read`
- `omp.atomic.write`
- `omp.atomic.update`
- `omp.atomic.capture`
- `omp.atomic.compare`

These carry OpenMP memory and synchronization semantics.

### Data Sharing, Reductions, and Declarations

Data sharing and reductions:

- `omp.private`
- `omp.declare_reduction`
- `omp.declare_simd`

Mapping and mapper declarations:

- `omp.declare_mapper`
- `omp.declare_mapper.info`

Allocation directives:

- `omp.allocate_dir`
- `omp.allocate_free`

Iterator and affinity helper operations:

- `omp.iterator`
- `omp.affinity_entry`

### Target Offload and Memory

Target and data movement operations:

- `omp.target`
- `omp.target_data`
- `omp.target_enter_data`
- `omp.target_exit_data`
- `omp.target_update`
- `omp.map.info`
- `omp.map.bounds`

Target/shared allocation operations:

- `omp.target_allocmem`
- `omp.target_freemem`
- `omp.alloc_shared_mem`
- `omp.free_shared_mem`

Thread and group storage:

- `omp.threadprivate`
- `omp.groupprivate`

### Interoperability and dispatch

An interoperability object has a lifetime: `omp.interop.init`,
`omp.interop.use` and `omp.interop.destroy` describe the three
actions. These let a program coordinate with a foreign runtime.
Look for `omp.dispatch` when the choice of a procedure variant
is relevant. `omp.error` represents an OpenMP error directive,
not an MLIR parser error.

## Transformations

The OpenMP dialect has a small set of native transformation passes focused on
offload metadata and device memory preparation.

### Native OpenMP Passes

`omp-mark-declare-target`
: Marks functions called by an OpenMP declare-target function or `omp.target`
  region as declare target.

`omp-offload-privatization-prepare`
: Prepares OpenMP maps for privatized variables used by deferred target tasks,
  especially `nowait` target regions where stack lifetime is not enough.

`omp-stack-to-shared`
: Replaces selected `llvm.alloca` operations on target devices with
  `omp.alloc_shared_mem` and `omp.free_shared_mem` so values intended to be
  shared across threads use target shared memory.

### Clause verification and rewrites

OpenMP operations have extensive verifier logic because clause combinations,
region bodies, wrapper nesting, reductions, and mapping operands must satisfy
OpenMP rules.

Important transformation-related concepts include:

- Privatizer recipes through `omp.private`.
- Reduction recipes through `omp.declare_reduction`.
- Mapper recipes through `omp.declare_mapper`.
- Loop wrapper composition around `omp.loop_nest`.
- Canonical loop information through `omp.new_cli` and `omp.canonical_loop`.
- Target mapping through `omp.map.info` and `omp.map.bounds`.

## Conversions and lowering

### From SCF

`convert-scf-to-openmp` converts `scf.parallel` to OpenMP parallel and
worksharing constructs.

The conversion builds:

- `omp.parallel`
- `omp.wsloop`
- `omp.loop_nest`
- `omp.yield`
- `omp.terminator`
- reduction declarations when needed

The pass has a `num-threads` option.

Use this when a structured parallel loop should become an OpenMP worksharing
loop.

### To LLVM-Compatible OpenMP

`convert-openmp-to-llvm` converts OpenMP operations so their operands, nested
operations, and related memory/function/control-flow pieces are compatible with
the LLVM dialect.

It populates conversion patterns for:

- OpenMP operations.
- `arith` operations used inside OpenMP regions.
- `cf` operations and assertions.
- MemRef operations.
- Func operations.

Some OpenMP operations such as `omp.barrier`, `omp.flush`, `omp.taskwait`,
`omp.taskyield`, and `omp.terminator` remain legal OpenMP operations after this
conversion. The generic `convert-to-llvm` driver can also use the OpenMP
conversion interface.

The final translation to LLVM IR is where OpenMP runtime and LLVM OpenMP
lowering support become relevant.

## More examples

### Parallel Region

```mlir
func.func @parallel_region() {
  omp.parallel {
    omp.barrier
    omp.terminator
  }
  func.return
}
```

This creates an OpenMP parallel region with an explicit barrier inside it.

### Worksharing Loop

```mlir
func.func @workshare_loop() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%i) : index = (%c0) to (%c10) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  func.return
}
```

`omp.wsloop` gives the loop OpenMP worksharing semantics. `omp.loop_nest`
contains the rectangular loop bounds and induction variable.

### SCF to OpenMP Input

```mlir
func.func @scf_parallel() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  scf.parallel (%i) = (%c0) to (%c10) step (%c1) {
    scf.reduce
  }
  func.return
}
```

Running `convert-scf-to-openmp` turns this into OpenMP parallel and worksharing
loop constructs.

## Reason about an implicit barrier

Imagine a second worksharing loop that reads the previous position
of the output filled by the first. Its first iteration on one worker
can depend on the *last* iteration assigned to another worker.
Completion of only the local chunk is insufficient. The usual
end-of-loop barrier can provide the needed ordering.

Before using `nowait`, identify a proof of independence or a
replacement synchronization point. A later barrier after both loops
does not repair a read that already happened too early. The
[asynchronous task chapter](async.md) examines the same issue with
explicit dependencies.

## Common mistakes

Many OpenMP regions end with `omp.terminator` or `omp.yield`, not `func.return`
or `scf.yield`.

`omp.wsloop`, `omp.simd`, and `omp.distribute` wrap loop semantics. The actual
rectangular loop information is commonly in `omp.loop_nest`.

The conversion prepares OpenMP operations for LLVM-compatible lowering. Some
OpenMP operations remain as OpenMP dialect operations until final translation.

Changing or dropping `map`, `private`, `reduction`, `nowait`, or `schedule`
information changes program meaning.

The `omp-offload-privatization-prepare` pass exists because deferred target
tasks can outlive stack allocations from the generating task.

## Source references

- [`mlir/include/mlir/Dialect/OpenMP/OpenMPDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPDialect.td)
- [`mlir/include/mlir/Dialect/OpenMP/OpenMPOpBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPOpBase.td)
- [`mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td)
- [`mlir/include/mlir/Dialect/OpenMP/OpenMPClauses.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPClauses.td)
- [`mlir/include/mlir/Dialect/OpenMP/OpenMPEnums.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPEnums.td)
- [`mlir/include/mlir/Dialect/OpenMP/OpenMPOpsInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/OpenMPOpsInterfaces.td)
- [`mlir/include/mlir/Dialect/OpenMP/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenMP/Transforms/Passes.td)
- [`mlir/lib/Dialect/OpenMP/IR/OpenMPDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenMP/IR/OpenMPDialect.cpp)
- [`mlir/lib/Dialect/OpenMP/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenMP/Transforms)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/OpenMPToLLVM/OpenMPToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/OpenMPToLLVM/OpenMPToLLVM.cpp)
- [`mlir/lib/Conversion/SCFToOpenMP/SCFToOpenMP.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/SCFToOpenMP/SCFToOpenMP.cpp)

To generate the operation reference from an LLVM source tree, set
`LLVM_BUILD` to its build directory and run this at the source root.

```bash
mlir-tblgen --gen-op-doc -dialect=omp -I mlir/include \
  -I "$LLVM_BUILD/tools/mlir/include" \
  mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td
```
