# Memory Effects

Memory effects describe how operations interact with memory-like resources. They
are a specific and very important class of side effects. MLIR uses memory-effect
interfaces so generic passes can reason about operations from many dialects
without knowing every operation by name.

The intuitive model is: **memory effects tell the compiler which operations
touch storage, how they touch it, and why order may matter**.

## Supporting Concepts

```text
Memory Effects
├── Read
├── Write
├── Allocate
├── Free
├── Resource
├── Effect Instance
├── Value-Based Effects
├── Recursive Effects
├── Alias Analysis
├── Dependence Analysis
├── Reordering
└── Optimization Safety
```

## Read

A read observes memory or another resource. A `memref.load` reads from a memref.
Some call operations may read memory. Some runtime operations may read state
from a device queue or handle.

A read does not necessarily modify the resource, but it can still constrain
optimization. Moving a read across a write may change what value is observed.

## Write

A write modifies memory or another resource. A `memref.store` writes to a
memref. A copy operation writes to its destination. A runtime enqueue operation
may write to a queue resource.

Writes are especially important because they create ordering constraints with
other reads and writes.

## Allocate

Allocation creates a new resource or storage object. `memref.alloc` is the
standard example in memory-oriented IR.

Allocation has an effect even though it also returns a value. The result value
is the handle to newly created storage, but the operation also changes the
resource state of the program.

## Free

Free releases a resource. `memref.dealloc` releases memory allocated earlier.
Freeing too early is incorrect. Not freeing at all may leak memory. Moving free
operations requires lifetime reasoning.

Memory management transformations rely on accurate allocate/free effects.

## Resource

Effects are attached to resources. The default memory resource represents
ordinary memory, but dialects can define custom resources.

Examples:

```text
Resource
├── Default memory
├── Device memory
├── Runtime handle table
├── Async token resource
├── Stream or queue
└── Dialect-specific state
```

This lets a dialect say that an operation affects a particular kind of state.

## Effect Instance

An effect instance combines an effect kind with a resource and sometimes a
specific value. For example, a store may be modeled as a write effect on memory
associated with a particular memref operand.

The more precise the effect instance, the more freedom analyses and
transformations may have.

## Value-Based Effects

Value-based effects attach effects to specific SSA values. A load from `%A` and
a store to `%B` may be independent if alias analysis proves `%A` and `%B` do not
overlap.

Without value-level information, the compiler may conservatively assume both
operations touch the same memory resource.

## Recursive Effects

Operations with regions may have effects through nested operations. A loop
operation may not itself read memory directly, but its body may contain loads
and stores.

Recursive memory effects summarize or expose the effects of nested IR. This is
important for moving, deleting, or transforming region-owning operations.

## Alias Analysis

Alias analysis asks whether two memory references may refer to overlapping
storage. Memory effects and alias analysis work together.

Example:

```text
load %A[i]
store %B[j]
```

If `%A` and `%B` cannot alias, the load and store may have fewer ordering
constraints. If they may alias, the compiler must preserve order unless another
analysis proves safety.

## Dependence Analysis

Dependence analysis studies whether one memory operation depends on another.
This matters for loop transformations, parallelization, vectorization, and
scheduling.

For example, two stores to different loop iterations may be parallelizable if
the compiler proves they write distinct memory locations.

## Reordering

Memory effects determine whether operations can be reordered.

```text
read A
write A
```

is generally not equivalent to:

```text
write A
read A
```

But:

```text
read A
write B
```

may be reorderable if `A` and `B` do not alias and no other ordering rule
applies.

## Optimization Safety

Many optimizations ask memory-effect questions:

```text
Optimization
├── Can this operation be deleted?
├── Can this operation be moved out of a loop?
├── Can these operations be reordered?
├── Can this allocation be promoted?
├── Can this copy be removed?
└── Can these loops run in parallel?
```

Wrong memory-effect modeling can make all of these answers wrong.

## Example

```mlir
%v = memref.load %A[%i] : memref<?xf32>
memref.store %v, %B[%i] : memref<?xf32>
```

The first operation reads from `%A`. The second writes to `%B`. If `%A` and
`%B` are known not to alias, the compiler has more scheduling freedom. If they
may alias, it must preserve behavior conservatively.

## Common Mistakes

Do not describe an operation as pure if it reads or writes memory.

Do not forget allocation and deallocation effects. They are not ordinary
computations.

Do not assume memory effects alone prove independence. Alias analysis is often
needed too.

## Related Concepts

Memory effects connect to [Side Effects](side-effects.md),
[Interface](interface.md), [Analysis](analysis.md),
[Bufferization](bufferization.md), [Transformation](transformation.md), and
[Pass](pass.md).
