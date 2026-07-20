# Side Effects

Side effects are observable behaviors of operations beyond producing SSA
results. An operation that only computes a result from operands is much easier
to move, delete, duplicate, or fold than an operation that reads memory, writes
memory, allocates storage, performs I/O, or interacts with a runtime.

The intuitive model is: **side effects are the reasons an operation cannot be
treated as just a mathematical expression**.

## Supporting Concepts

```text
Side Effects
├── Pure Operations
├── Memory Effects
├── Resource Effects
├── Reads
├── Writes
├── Allocation
├── Deallocation
├── Calls
├── Unknown Effects
├── Speculation
├── Reordering
└── Dead Code Elimination
```

## Pure Operations

A pure operation has no observable side effects. Its only meaning is the value
or values it produces.

```mlir
%0 = arith.addi %a, %b : i32
```

If `%0` is unused, the operation can often be deleted. If both operands are
constants, the operation can often be folded. If it appears inside a loop and
does not depend on loop-varying values, it may be moved.

Purity is a powerful optimization fact.

## Memory Effects

Memory effects describe reads, writes, allocation, and deallocation. A load
reads memory. A store writes memory. An allocation creates a memory resource. A
deallocation releases it.

Memory effects are covered in more detail in [Memory Effects](memory-effects.md),
but they are part of the broader side-effect story.

## Resource Effects

MLIR's effect system can describe effects on abstract resources, not only normal
memory. A dialect may model effects on a token stream, runtime handle, device
queue, file, communication channel, or other resource.

This is important for extension dialects. A hardware dialect, runtime dialect,
or accelerator dialect may have side effects that do not look like ordinary
loads and stores.

## Reads And Writes

Reads observe a resource. Writes modify a resource. The distinction affects
reordering.

Two reads from the same immutable resource can often be reordered. A write
followed by a read usually cannot be reordered if the read might observe the
write. Two writes may not be safely swapped if order matters.

The compiler needs these facts to transform IR without changing behavior.

## Allocation And Deallocation

Allocation and deallocation are side effects because they change resource
lifetime. Even if an allocation produces a result value, it also creates storage
that must be managed.

Moving an allocation can change memory usage or lifetime. Removing a
deallocation can leak memory. Moving a deallocation earlier can create a use
after free.

## Calls

Calls are often conservative. Unless the compiler knows the callee's behavior,
a call may read or write memory, throw, allocate, synchronize, or interact with
external state.

Some dialects provide interfaces or attributes that make calls more precise.
For example, a call-like operation may be known to be pure, read-only, or
isolated from certain resources.

## Unknown Effects

Unknown effects force conservative behavior. If a pass cannot prove an
operation is safe to move or remove, it should preserve it.

This is one reason dialect authors should model effects accurately. Missing
effect information can make optimizations unsafe. Overly conservative effect
information can prevent useful optimizations.

## Speculation

Speculation means moving an operation to execute earlier or on a path where it
may not have executed originally. Pure operations are often speculatable if they
cannot trap or depend on control-flow conditions.

An integer add may be safe to speculate. A division may not be safe if division
by zero is possible. A load may not be safe if the address may be invalid or if
the load has ordering requirements.

Side effects and speculation are tightly connected.

## Reordering

Reordering changes execution order. It is legal only when dependencies and
effects permit it.

Example:

```text
%a = load X
store Y, %v
```

These may be reorderable if `X` and `Y` cannot alias and there are no ordering
constraints. If they may refer to the same storage, reordering can change the
loaded value.

## Dead Code Elimination

Dead code elimination removes operations whose results are unused and whose
side effects are absent or irrelevant.

This is why a pure unused add can disappear, but an unused store cannot:

```mlir
%0 = arith.addi %a, %b : i32  // removable if %0 is unused
memref.store %v, %m[%i] : memref<?xi32>  // not removable just because no SSA result is used
```

The store's purpose is the side effect.

## Example

Compare:

```mlir
%0 = arith.muli %x, %x : i32
```

and:

```mlir
memref.store %x, %buffer[%i] : memref<?xi32>
```

The multiply produces a value. If the value is unused, the multiply is likely
dead. The store produces no SSA result, but it writes memory. Removing it can
change the program.

## Common Mistakes

Do not equate "has no result" with "does nothing." Many important operations
exist only for their side effects.

Do not assume all calls are pure. Calls usually need explicit information before
aggressive optimization is safe.

Do not under-model effects in a dialect. Incorrect effect information can make a
generic pass perform invalid rewrites.

## Related Concepts

Side effects connect to [Memory Effects](memory-effects.md),
[Interface](interface.md), [Canonicalization](canonicalization.md),
[Folding](folding.md), [Analysis](analysis.md), and [Transformation](transformation.md).
