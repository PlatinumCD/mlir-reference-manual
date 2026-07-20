# Bufferization

Bufferization is the process of converting tensor-based IR into buffer-based
IR. Tensor IR usually has value semantics: an operation produces a new tensor
value. Buffer IR uses memory semantics: operations read from and write to memory
buffers such as `memref` values.

The intuitive model is: **bufferization turns mathematical tensor values into
concrete memory storage decisions**.

## Supporting Concepts

```text
Bufferization
├── Tensor Semantics
├── Buffer Semantics
├── Destination-Passing Style
├── In-Place Update
├── Aliasing
├── Allocation
├── Deallocation
├── Copies
├── BufferizableOpInterface
├── One-Shot Bufferization
├── Function Boundary Bufferization
├── Memory Spaces
└── Cleanup
```

## Tensor Semantics

Tensor operations describe values. A tensor result behaves like a new SSA value,
not like a mutable memory location. This makes high-level transformations easier
because the compiler can reason about tensor computations without immediately
committing to storage.

For example:

```mlir
%1 = tensor.extract_slice %0[0, 0] [4, 4] [1, 1]
```

This says a tensor slice value is produced. It does not directly say where the
slice lives in memory.

## Buffer Semantics

Buffer operations use memory references. A `memref` value represents a view of
memory. Loads read memory. Stores write memory. Allocation operations create
storage. Deallocation operations release storage.

After bufferization, the compiler must care about aliasing, lifetime, mutation,
and copies. These concerns are intentionally delayed until the pipeline is ready
for them.

## Destination-Passing Style

Destination-passing style means an operation receives the destination buffer or
tensor where its result should be placed. Many structured operations use an
`outs` operand to make this explicit.

Conceptually:

```text
result = compute(input)
```

becomes:

```text
compute_into(input, destination)
```

Destination-passing style gives bufferization a place to write results without
always allocating a new buffer.

## In-Place Update

In-place bufferization reuses an existing buffer for a result. This avoids
copies and allocations, but it is correct only when no later use requires the
old value.

The core question is:

```text
Can the result share storage with this operand without changing program meaning?
```

If yes, bufferization can be efficient. If no, it must allocate or copy.

## Aliasing

Aliasing means two values may refer to overlapping storage. Bufferization must
understand aliasing because writing through one buffer can affect reads through
another.

For example, a subview may alias its source buffer:

```mlir
%sub = memref.subview %buffer[0, 0] [4, 4] [1, 1]
```

Writing to `%sub` may write into `%buffer`. Tensor IR hides this detail;
bufferized IR must handle it explicitly.

## Allocation, Deallocation, And Copies

When no existing buffer can safely hold a result, bufferization may create an
allocation. That allocation eventually needs a matching deallocation or must be
managed by a surrounding ownership model.

Copies are inserted when values cannot safely share storage. Copies are often
correct but expensive, so bufferization tries to avoid unnecessary ones.

The practical tradeoff is:

```text
Fewer copies -> faster code, harder analysis
More copies  -> simpler correctness, slower code
```

## BufferizableOpInterface

`BufferizableOpInterface` lets operations describe how they bufferize. Instead
of hard-coding every operation in one pass, MLIR lets dialect operations provide
interface methods that answer questions about reads, writes, aliasing, and
bufferized rewrites.

This is a common MLIR design pattern: dialects provide local semantic knowledge,
and generic passes use interfaces to coordinate transformations.

## One-Shot Bufferization

One-shot bufferization is a framework that analyzes a tensor program and
bufferizes it with a global view of aliasing and in-place opportunities. It is
called "one-shot" because it aims to make bufferization decisions in one
coordinated analysis-and-rewrite step.

It is especially important for structured tensor programs where avoiding copies
can have a major performance impact.

## Function Boundary Bufferization

Function arguments and results require special handling. A tensor result may
become an output buffer argument. A tensor argument may become a memref argument.
Call sites must agree with callee signatures.

Before:

```mlir
func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32>
```

After:

```text
func @add(%a: memref<4xf32>, %b: memref<4xf32>, %out: memref<4xf32>)
```

The exact signature depends on the bufferization strategy and ABI.

## Memory Spaces

Buffers may live in different memory spaces: host memory, GPU global memory,
shared memory, private memory, or target-specific spaces. Bufferization may need
to preserve or introduce memory-space information.

Memory-space mistakes can make generated code invalid or slow, especially for
accelerator targets.

## Example

Tensor-style computation:

```text
%r = compute(%a, %b) : tensor<128xf32>
```

Bufferized computation:

```text
%out = memref.alloc() : memref<128xf32>
compute_into(%a_buffer, %b_buffer, %out)
```

The bufferized form exposes storage. It also creates new responsibilities:
where `%out` is allocated, who owns it, when it is freed, and whether a copy was
needed.

## Common Mistakes

Do not assume every tensor result needs a new allocation. In-place bufferization
can often reuse a destination.

Do not ignore aliasing. A rewrite that looks correct at the value level can be
wrong when two memrefs overlap.

Do not treat bufferization as purely mechanical. It is one of the most important
semantic transitions in tensor compiler pipelines.

## Related Concepts

Bufferization connects to [Type Conversion](type-conversion.md),
[Lowering](lowering.md), [Memory Effects](memory-effects.md),
[Side Effects](side-effects.md), [Function](function.md), and
[Pass Pipeline](pass-pipeline.md).
