# Dialect

A dialect is an MLIR namespace and semantic package. It gives a compiler a
vocabulary for one domain: arithmetic, functions, tensors, memory, loops, GPU
execution, LLVM IR, hardware, runtime dispatch, model portability, or something
project-specific.

The intuitive model is: **a dialect is a small language inside MLIR**. It
defines words, grammar, rules, and often transformations into other languages.

## Supporting Concepts

```text
Dialect
├── Namespace
├── Summary
├── Description
├── Operations
├── Types
├── Attributes
├── Properties
├── Dialect Interfaces
├── Operation Interfaces
├── Type Interfaces
├── Attribute Interfaces
├── Registration
├── Dependent Dialects
├── Extensions
├── Parser Hooks
├── Printer Hooks
├── Bytecode Support
├── Canonicalization And Folders
├── Transformations
├── Conversions
└── Source Files
```

## Namespace

The namespace is the prefix before an operation name. In `arith.addi`, the
namespace is `arith`. In `scf.for`, the namespace is `scf`.

The namespace matters because operation names only make sense inside their
dialect. `gpu.launch`, `func.call`, and `llvm.call` are different operations
with different semantics even if they look related.

## Operations, Types, Attributes, And Properties

A dialect may define operations, custom types, custom attributes, and
operation properties. Some dialects define all of these. Some define only a few.

For example, `arith` mostly gives scalar arithmetic operations and related
attributes. `builtin` defines many shared types and attributes. Some target
dialects define operations that closely model hardware or runtime features.

## Interfaces

Dialect interfaces expose behavior at the dialect level. Operation interfaces
expose behavior on operations. Type and attribute interfaces expose behavior on
custom type or attribute objects.

Interfaces let generic infrastructure ask questions like:

- can this operation be inlined?
- what memory effects does this operation have?
- can this tensor operation be bufferized?
- how should this dialect participate in conversion?

This is how MLIR avoids turning every generic pass into a giant switch over
every operation in every dialect.

## Registration And Dependent Dialects

A dialect must be registered with an MLIR context before the parser or compiler
can create its operations. Passes that create operations from a dialect should
declare that dialect as a dependency.

Dependent dialects are dialects that must be available because this dialect's
implementation uses them. For example, a conversion pass might start from one
dialect and create operations from another.

## Parser And Printer Hooks

Dialects can define custom parsing and printing for their types and attributes.
Operations also have their own parser and printer behavior. Together, these
hooks make textual MLIR compact and readable.

## Transformations And Conversions

Many dialects are paired with transformations and conversions. A transformation
might simplify operations inside the same dialect. A conversion might lower the
dialect into another dialect.

For example:

```text
linalg -> loops and vector operations
scf -> cf or target structured control flow
gpu -> nvvm, rocdl, spirv, or runtime-specific code
```

The dialect defines the vocabulary. The passes define how that vocabulary
evolves through a pipeline.

## Example

```mlir
func.func @add(%a: i32, %b: i32) -> i32 {
  %sum = arith.addi %a, %b : i32
  return %sum : i32
}
```

This tiny example uses at least three dialects: `func` for function structure,
`arith` for integer addition, and `builtin` for the surrounding module and
common types.

## Common Mistakes

Do not treat a dialect as a compiler phase. A module can contain many dialects
at once. Do not assume a dialect is high-level or low-level just because of its
name. Dialects describe domains; pipelines decide how domains are ordered.

## Related Concepts

Dialects connect to [Operation](operation.md), [Type](type.md),
[Attribute](attribute.md), [Interface](interface.md), [Pass](pass.md),
[Dialect Conversion](dialect-conversion.md), and [Source Map](source-map.md).
