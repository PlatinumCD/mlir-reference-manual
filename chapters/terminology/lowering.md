# Lowering

Lowering is the process of translating IR from a higher-level representation
into a lower-level representation. In MLIR, lowering usually happens through a
series of dialect transitions rather than one giant translation step.

The intuitive model is: **lowering gradually replaces abstract program meaning
with concrete implementation detail**.

## Supporting Concepts

```text
Lowering
├── Source Abstraction
├── Target Abstraction
├── Semantic Preservation
├── Progressive Lowering
├── Partial Lowering
├── Full Lowering
├── Information Loss
├── Runtime ABI
├── Target Constraints
├── Cleanup
└── Verification
```

## Source Abstraction

The source abstraction is the level of meaning the compiler starts from. A
`linalg.matmul` operation says "perform matrix multiplication." A `scf.for`
operation says "execute this structured loop." A `gpu.launch` operation says
"execute this region on a GPU grid."

Higher-level operations are useful because they preserve intent. Optimizations
can use that intent to tile, fuse, vectorize, distribute, or specialize the
program.

## Target Abstraction

The target abstraction is the representation needed by the next stage. It does
not have to be machine code. It may simply be a lower MLIR dialect.

Examples:

```text
linalg.matmul     -> scf.for + memref.load/store
tensor operations -> buffer operations
gpu.launch        -> target-specific GPU dialects
func + arith      -> LLVM dialect
LLVM dialect      -> LLVM IR
```

Each target abstraction exposes different details and hides different details.

## Semantic Preservation

Lowering must preserve the program's meaning. The resulting IR may look very
different, but it should compute the same result under the same assumptions.

This is harder than replacing operation names. Lowering must account for:

```text
Semantic Preservation
├── Value meanings
├── Type meanings
├── Control flow
├── Memory behavior
├── Side effects
├── Undefined behavior assumptions
├── Runtime calls
└── Target ABI rules
```

If a lowering changes when memory is read or written, drops an error condition,
or assumes a shape that was not guaranteed, it may be incorrect.

## Progressive Lowering

MLIR encourages progressive lowering. A pipeline may lower from tensor IR to
buffer IR, then to loops, then to vector operations, then to LLVM-compatible IR.

The benefit is that each stage has a manageable job:

```text
High-level tensor math
  -> structured loops and buffers
  -> scalar/vector operations
  -> target-specific operations
  -> low-level ABI and machine representation
```

This is one of the reasons MLIR has many dialects. Dialects represent useful
levels of abstraction between source language and final backend.

## Partial Lowering

Partial lowering converts only part of the IR. This is normal. A pass might
lower `linalg` operations to `scf` loops while leaving `arith`, `func`, and
`memref` operations untouched.

Partial lowering is useful when the pipeline wants mixed-dialect IR for a while.
Mixed IR is not a failure in MLIR. It is often the intended intermediate state.

## Full Lowering

Full lowering removes all operations that are illegal for a target stage. For
example, a final lowering to LLVM dialect should not leave high-level tensor or
linalg operations behind.

Full lowering is usually enforced by dialect conversion legality. If an illegal
operation remains, the pass fails instead of producing misleading output.

## Information Loss

Lowering often loses information. Once `linalg.matmul` becomes nested loops, the
compiler may no longer know directly that the loops represent matrix
multiplication. Once tensor operations become buffer operations, value semantics
may become memory semantics.

This does not mean lowering is bad. It means lowering should happen after the
compiler has used high-level information for the optimizations that need it.

## Runtime ABI

Some lowerings introduce calls to a runtime library or adapt IR to an ABI.
Buffers may need descriptors. Async operations may need runtime handles. GPU
launches may need runtime calls. Function signatures may need to match the
calling convention expected by generated code.

ABI lowering is where abstract compiler values become concrete runtime
interfaces.

## Target Constraints

Targets impose constraints. A GPU backend may require particular memory spaces.
A vector backend may require certain vector shapes. A C emitter may reject
operations that cannot be represented naturally in C.

Good lowering pipelines expose target constraints gradually and validate them
with verifiers and legality checks.

## Example

A high-level operation:

```mlir
linalg.matmul ins(%A, %B : tensor<4x4xf32>, tensor<4x4xf32>)
              outs(%C : tensor<4x4xf32>) -> tensor<4x4xf32>
```

may lower conceptually into loops:

```text
for i
  for j
    for k
      C[i, j] += A[i, k] * B[k, j]
```

Later, those loops may lower to scalar arithmetic, vector operations, GPU
operations, or LLVM dialect operations. Each step trades abstraction for
implementation detail.

## Common Mistakes

Do not lower too early if later optimizations need high-level structure.

Do not assume lower-level IR is automatically better. It is better only when the
next stage needs that representation.

Do not ignore cleanup. Lowering commonly leaves casts, dead operations, or
canonicalization opportunities.

## Related Concepts

Lowering connects to [Dialect Conversion](dialect-conversion.md),
[Type Conversion](type-conversion.md), [Legality](legality.md),
[Bufferization](bufferization.md), [Transformation](transformation.md), and
[Pass Pipeline](pass-pipeline.md).
