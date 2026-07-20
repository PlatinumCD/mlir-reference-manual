# Source Map

In this book, a source map is the habit of tracing an MLIR concept from the
files that define it to the files that implement, document, test, and register
it. MLIR projects are large, and dialect behavior is spread across TableGen,
C++, generated files, tests, and build configuration.

The intuitive model is: **a source map tells you where to look when you want to
understand a dialect from the repository itself**.

## Supporting Concepts

```text
Source Map
├── Dialect Directory
├── TableGen Definitions
├── Operation Definitions
├── Type And Attribute Definitions
├── Generated Include Files
├── C++ Headers
├── C++ Implementations
├── Pass Definitions
├── Conversion Definitions
├── Tests
├── Documentation
└── Build Files
```

## Dialect Directory

Most dialects have a directory that acts as their home. In LLVM MLIR, this is
often under paths such as:

```text
mlir/include/mlir/Dialect/<DialectName>/
mlir/lib/Dialect/<DialectName>/
mlir/test/Dialect/<DialectName>/
```

External projects use their own layouts, but the same pattern usually appears:
headers, implementation, tests, and documentation.

## TableGen Definitions

TableGen files define much of the declarative surface of MLIR dialects. They
often use `.td` filenames and describe operations, types, attributes, traits,
interfaces, assembly formats, and documentation text.

When studying an operation, the TableGen definition is usually the best starting
point. It tells you the operation name, operands, results, attributes, traits,
interfaces, summary, description, and assembly format.

## Operation Definitions

Operation definitions commonly live in files with names like:

```text
Ops.td
<Dialect>Ops.td
```

These files answer:

```text
Operation Definition Questions
├── What is the operation called?
├── What operands does it take?
├── What results does it produce?
├── What attributes or properties does it own?
├── Does it own regions?
├── Does it have successors?
├── What traits and interfaces does it declare?
└── What syntax does it print with?
```

## Type And Attribute Definitions

Dialect-specific types and attributes may live in files such as:

```text
<Dialect>Types.td
<Dialect>Attrs.td
<Dialect>Enums.td
```

These files explain the domain vocabulary the operations use. For example, a
hardware dialect may define hardware-specific types, while a tensor dialect may
define attributes that describe layouts or encodings.

## Generated Include Files

MLIR uses TableGen to generate C++ declarations and definitions. Source files
often include generated `.inc` files.

The generated files are not usually the first thing to read, but the include
names help you understand how TableGen connects to C++ implementation.

A typical pattern is:

```cpp
#define GET_OP_CLASSES
#include "mlir/Dialect/Example/IR/ExampleOps.h.inc"
```

This says the operation classes are generated from TableGen and included into
the C++ build.

## C++ Headers

C++ headers expose dialect classes, operation declarations, type declarations,
and helper APIs used by passes and other dialects. Headers are where you find
public C++ interfaces.

For a dialect, look for files such as:

```text
<Dialect>.h
<Dialect>Ops.h
<Dialect>Types.h
<Dialect>Attributes.h
```

Headers help answer what other code is allowed to call.

## C++ Implementations

C++ implementation files define custom behavior that TableGen cannot express
fully. This includes verifiers, folders, canonicalization patterns, parser and
printer hooks, interface implementations, builders, and helper methods.

Look for files such as:

```text
<Dialect>.cpp
<Dialect>Ops.cpp
<Dialect>Types.cpp
```

If the generated operation docs say an operation has custom verification or
canonicalization, the C++ implementation is where that behavior usually lives.

## Pass Definitions

Passes may be declared in TableGen and implemented in C++. TableGen pass files
often describe pass names, command-line options, summaries, dependent dialects,
and constructor declarations.

Common filenames include:

```text
Passes.td
<Dialect>Passes.td
```

The C++ implementation then defines what the pass actually does.

## Conversion Definitions

Conversions often live under directories named `Conversion`, `Transforms`, or a
target-specific lowering directory.

When mapping a dialect's role in a pipeline, conversion files are important
because they show where the dialect is consumed or produced.

Questions to ask:

```text
Conversion Questions
├── What source dialect is being lowered?
├── What target dialect is produced?
├── What legality rules are used?
├── What type converter is used?
├── What patterns are populated?
└── What cleanup passes are expected afterward?
```

## Tests

Tests are often the most concrete examples in the repository. MLIR tests usually
live under `test/` and use `mlir-opt`, project-specific tools, and `FileCheck`.

Tests show:

```text
Test Clues
├── Valid operation syntax
├── Invalid operation diagnostics
├── Expected canonicalization
├── Expected lowering output
├── Pass flags and pipelines
└── Edge cases maintainers care about
```

When documentation is sparse, tests are often the best teacher.

## Documentation

Documentation can be handwritten or generated. Generated dialect docs are useful
for operation lists and signatures. Handwritten docs are useful for design
motivation and examples.

In a source map, documentation tells you what the maintainers intended readers
to learn first.

## Build Files

CMake files tell you how dialect pieces are connected. They show which TableGen
files generate headers, which libraries implement the dialect, which passes are
compiled, and which tools link those libraries.

If a pass exists in source but is not available in a tool, build and registration
files are the right place to inspect.

## Example Source Walk

Suppose you want to understand `arith.addi`.

```text
1. Find the arith dialect directory.
2. Read the operation TableGen definition.
3. Check generated documentation for summary syntax.
4. Inspect C++ implementation for folding or canonicalization.
5. Read tests for parser, verifier, and transform behavior.
6. Search conversion directories to see where arith is produced or consumed.
```

This process turns a huge codebase into a sequence of answerable questions.

## Common Mistakes

Do not read only generated docs if you need semantics implemented in C++.

Do not read only C++ if the operation shape is declared in TableGen.

Do not skip tests. Tests often show real examples faster than prose
documentation.

## Related Concepts

Source maps connect to [Dialect](dialect.md), [Operation](operation.md),
[Pass](pass.md), [Dialect Conversion](dialect-conversion.md),
[Tooling](tooling.md), and [Verification](verification.md).
