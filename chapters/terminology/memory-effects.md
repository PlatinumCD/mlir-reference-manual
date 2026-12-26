# Memory Effects

Three reads have the same buffer operand, the same index and the
same type. How many machine loads do we really need? The answer
depends on what else can reach that memory between the reads.
Following only the SSA edges into the loads misses part of the
program.

## Read one program with two callers

Find `@observe` in [effects.mlir](../../examples/effects.mlir).

```mlir
func.func @observe(%a: memref<4xi32>, %b: memref<4xi32>, %v: i32)
    -> (i32, i32, i32) {
  %i = arith.constant 1 : index
  %first = memref.load %a[%i] : memref<4xi32>
  %second = memref.load %a[%i] : memref<4xi32>
  memref.store %v, %b[%i] : memref<4xi32>
  %third = memref.load %a[%i] : memref<4xi32>
  return %first, %second, %third : i32, i32, i32
}
```

For the first call, let `%a` refer to `[4, 7, 9, 2]`, let `%b`
refer to a separate buffer and pass 12 for `%v`. The first two
reads both see 7. The write changes the second buffer. The last
read of the first buffer still sees 7.

For the next call, supply the *same* buffer for both arguments and
start again with the original contents. What changes?

| Point in the function | Separate buffers | Same buffer |
|---|---|---|
| First two reads of `%a[1]` | 7, 7 | 7, 7 |
| Store through `%b[1]` | Changes only the other buffer | Changes `%a[1]` to 12 |
| Returned tuple | `(7, 7, 7)` | `(7, 7, 12)` |

The two arguments have different SSA names inside the function.
Their storage may still overlap. This is **aliasing**. Views of a
larger allocation can also overlap without having identical starting
addresses or shapes.

## Check what common subexpression elimination does

```bash
mlir-opt examples/effects.mlir --cse
```

In this build the function ends with the equivalent of these lines:

```mlir
%before = memref.load %a[%i] : memref<4xi32>
memref.store %v, %b[%i] : memref<4xi32>
%after = memref.load %a[%i] : memref<4xi32>
return %before, %before, %after : i32, i32, i32
```

The first read supplies two return positions. The intervening write
prevents the same reasoning for the third. Remove the store from
the input as a controlled experiment. Now one load supplies all
three positions. This experiment is about ordinary nonvolatile
memory in a sequential function. A device register whose reads
consume events needs a different effect model.

Change the store instead to write element 2 of `%a`. For this
identity-layout buffer, elements 1 and 2 are distinct. We can now
prove the read of element 1 is unaffected, yet this version of
`--cse` still leaves the later load. Its
[implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Transforms/Utils/CSE.cpp) uses a
limited check for interfering effects. A missed optimization need
not indicate that the program is ambiguous. It can indicate that a
particular pass does not perform the address reasoning you just did.

## Four questions about an operation

The C++ `MemoryEffectOpInterface` describes effects as instances.
One operation can report several. For each instance ask what happened,
to which resource, through which value if known, and at which stage
of the operation.

| Effect | Typical example | Why a transformation cares |
|---|---|---|
| Allocate | `memref.alloc` | Two allocations with equal sizes can still denote distinct storage. |
| Read | `memref.load` | A write before the read can change its answer. |
| Write | `memref.store` | A later read through an alias can observe the new contents. |
| Free | `memref.dealloc` | Moving a use after the free violates the lifetime of the storage. |

Consider `memref.copy`. Following its operand types tells you there
are two memrefs. Its effects tell you which is read and which is
written. Moving the copy before the last update to its source can
copy stale data. Moving it after the first use of its destination
can expose stale data there. Both movements keep all the same SSA
types.

Search the [MemRef lookup](../memref.md#operation-index) for
`copy read write`. The record says `Read on source, Write on target`.
In [the definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td#L596)
the two effects sit next to the individual arguments. Both say
`FullEffect` and both have stage 0. You can tell that the copy
covers each buffer. You **cannot** deduce that all reads finish
before any write from two equal stage numbers. Compare
[`memref.load`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td#L1315):
its `MemRead` belongs to the buffer, but the indices select a
single element. A missing effect entry in the lookup is not a
proof of purity: some operations compute effects in C++.

A **resource** identifies the kind of state involved. A dialect
could distinguish a log from addressable program memory. The
resource hierarchy lets analyses reason about disjoint classes
of effects. It is not a description of every byte offset in a
buffer. Use alias or dependence analysis for the finer question of
whether two slices overlap.

## Describe what happens inside an operation

Imagine an operation that reads a whole input array into temporary
state and then writes a whole destination array. If that ordering is
part of its contract, it can model a read at an earlier stage and
a write at a later stage. The order would matter for overlapping
views. An implementation that reads one element and immediately
writes one element must not claim the stronger all-reads-first
property without justification.

In operation definitions you may see `MemReadAt`, `MemWriteAt`
and `FullEffect`. The stage numbers order effects *inside* the
operation. Full coverage is a claim about how much is affected.
Setting it on a single-element store as if the whole array had been
overwritten could invalidate an optimization that reasons about
which old contents are still needed.

## How to review a proposed memory rewrite

Draw arrows for three hazards. A write followed by a read can
supply the reader's value. A read followed by a write can require
the old value to survive until the read. Two writes can compete to
determine the final value. For each arrow, ask whether the accesses
can reach the same storage and whether the proposed transformation
reverses their order. Then check allocation and release separately.

When an operation's effects are unknown, a missing report is not
evidence that the effect set is empty. Make an explicit choice to
be conservative. [Side Effects](side-effects.md) adds the separate
question of whether executing an operation on a new path is safe.
[Bufferization](bufferization.md) shows the price of resolving an
actual conflict by copying a tensor.

For the names used in C++ and TableGen see the
[effect interfaces](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/SideEffectInterfaces.h)
and [effect definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/SideEffectInterfaces.td).
