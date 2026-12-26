# Bufferization

You have the four scores `[4, 7, 9, 2]`. A correction changes the
second score to 12. If the only thing anyone needs is the corrected
list, you might cross out the 7 and write 12. If an auditor asks for
the previous score a moment later, crossing it out was a mistake.
You could have written down the old score first.

This is a real compiler decision. A [tensor](../tensor.md)
represents a value. Making a new tensor leaves the meaning of the old
one intact. A [memref](../memref.md) describes a view of storage.
Writing through that view changes what a later read of the same
storage sees. **Bufferization** chooses storage and memory operations
that preserve the original tensor program's answers.

## One extra read changes the cost

Compare the functions in [versions.mlir](../../examples/versions.mlir).
The position is 1 because indexing starts at zero.

```mlir
func.func @replace(%old: tensor<4xi32>, %v: i32) -> tensor<4xi32> {
  %i = arith.constant 1 : index
  %new = tensor.insert %v into %old[%i] : tensor<4xi32>
  return %new : tensor<4xi32>
}

func.func @remember(%old: tensor<4xi32>, %v: i32) -> (tensor<4xi32>, i32) {
  %i = arith.constant 1 : index
  %new = tensor.insert %v into %old[%i] : tensor<4xi32>
  %saved = tensor.extract %old[%i] : tensor<4xi32>
  return %new, %saved : tensor<4xi32>, i32
}
```

Both functions produce `[4, 12, 9, 2]` for the corrected list.
`@remember` must also return 7. Its extract appears *after* the
insert, but its operand is `%old`. That single use is what matters.
Reading `%new` at that point would return 12 and describe a different
program.

Run One-Shot Bufferize. These options convert the function boundaries
too and request simple identity layouts so the storage decisions are
easier to read.

```bash
mlir-opt examples/versions.mlir \
  --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map'
```

In `@replace` the essential change is a store into the incoming
buffer. Its result refers to that same buffer.

```mlir
func.func @replace(%old: memref<4xi32>, %v: i32) -> memref<4xi32> {
  %i = arith.constant 1 : index
  memref.store %v, %old[%i] : memref<4xi32>
  return %old : memref<4xi32>
}
```

In `@remember` the pass chooses separate storage. Here is the
corresponding output with descriptive names.

```mlir
func.func @remember(%old: memref<4xi32>, %v: i32) -> (memref<4xi32>, i32) {
  %i = arith.constant 1 : index
  %buf = memref.alloc() alignment = 64 : memref<4xi32>
  memref.copy %old, %buf : memref<4xi32> to memref<4xi32>
  memref.store %v, %buf[%i] : memref<4xi32>
  %saved = memref.load %old[%i] : memref<4xi32>
  return %buf, %saved : memref<4xi32>, i32
}
```

Why copy anything if we are about to store a new score? The store
writes **one** element. The other three must come from the original
tensor. An allocation alone would leave them uninitialized. The
choice to allocate and the choice to copy answer two different
questions: where will the result live, and which old contents must
it inherit?

## Ask the analysis for its evidence

```bash
mlir-opt examples/versions.mlir \
  --one-shot-bufferize='bufferize-function-boundaries test-analysis-only print-conflicts'
```

This invocation leaves the tensor form visible. Look for a shared
conflict number on three annotations in `@remember`. The precise
numbers are diagnostic details.

- `DEF` identifies the original version of the data, here the block
  argument that supplied `%old`.
- `CONFL-WRITE` marks the destination operand of the insert. Reuse
  would write that storage.
- `READ` marks the extract that still needs the original version.

The proposed write followed by a read of the old data is a
**read-after-write conflict**. The in-place annotation is attached
to operand positions. The value being inserted, the destination
tensor and the index play different roles. Look at the destination
entry, which changes from true to false between our functions.

## Avoid the copy by changing the schedule

In `@remember` move the line defining `%saved` immediately before the
insert. Leave its operand as `%old`. Run the first command again.

In this version of the example the pass loads 7 from the original
buffer, stores 12 into that same buffer, and returns the buffer and
the saved scalar. The allocation and copy disappear. The scalar
already holds the value we promised the auditor. For a million
32-bit elements the difference could be copying four million bytes
to preserve a single integer.

This works because the extract has all its operands available, the
index is in bounds, and both operations in the original tensor
program use the same immutable input. It is not permission to move
an arbitrary load ahead of a store in a program already using mutable
memory.

## What the compiler needs from a dialect

**Destination-passing style** identifies an input that could supply
storage for a result. The insert's destination is `%old`. A
`linalg` operation often has an explicit `outs` operand. The
destination is a candidate, not a guarantee. The analysis must know
whether a write is permitted, what other views can alias that
storage, whether an operation reads its destination and which results
can reuse it.

`BufferizableOpInterface` lets an operation answer these questions
and provide a rewrite. One-Shot Bufferize analyzes tensor uses and
possible aliases, then applies its decisions. It is greedy. The
particular copies you see depend on the input, options and available
models. The two schedules above need not produce the same cost to
produce the same answer.

## Decide who owns the result

Converting a public function boundary changes what the caller must
supply. The first function now writes to its argument, while the
second returns a fresh allocation. A caller that needs the old
contents must respect the chosen calling convention. A caller that
frees both the input and an alias of the input will free the same
allocation twice.

One-Shot Bufferize does not by itself settle deallocation. A pipeline
can remove redundant results that are equivalent to arguments,
arrange caller-provided output buffers, or use an
[ownership-based deallocation pipeline](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/OwnershipBasedBufferDeallocation.md)
under its stated function-boundary rules. Inspect ownership before
treating a bufferized function as a finished external API.

The [bufferization dialect](../bufferization.md) explains operations
that cross between tensor and memory views. The
[One-Shot Bufferize guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Bufferization.md)
describes the analysis and how to interpret a larger conflict trace.
