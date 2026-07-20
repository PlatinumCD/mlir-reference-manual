# Module

A module is the usual top-level container for MLIR. Most `.mlir` files are
parsed as a `builtin.module`, even when the printed `module { ... }` wrapper is
implicit.

The intuitive model is: **a module is the file-level or program-level container
that holds symbols and top-level IR**.

## Supporting Concepts

```text
Module
├── `builtin.module`
├── Symbol Table
├── Top-Level Operations
├── Nested Modules
├── Visibility
├── Attributes
├── Location
├── Pass Anchor
├── Serialization Boundary
└── Whole-Program Context
```

## `builtin.module`

The standard module operation is `builtin.module`. It owns a region containing
top-level operations. Those operations are often functions, globals, nested
modules, hardware modules, executables, or dialect-specific declarations.

```mlir
module {
  func.func @main() {
    return
  }
}
```

## Symbol Table

Modules commonly own symbol tables. A symbol table maps symbol names to symbol
operations. Functions are typical symbols:

```mlir
func.func @callee()
func.func @caller() {
  func.call @callee() : () -> ()
  return
}
```

The call references the `@callee` symbol.

## Top-Level Operations

Top-level operations are operations directly inside the module body. Different
dialects allow different top-level constructs. In ordinary compiler IR, these
are often functions. In hardware IR, they may be modules and instances. In
runtime compiler IR, they may be executables, globals, or VM modules.

## Nested Modules

MLIR permits nested modules. Nested modules can create independent symbol
tables or represent nested compilation units. This is useful for target
artifacts, package-like grouping, and multi-stage compilation.

## Visibility

Symbol visibility controls whether top-level symbols are public, private, or
nested. Visibility matters when linking modules, stripping unused symbols, or
lowering to a target ABI.

## Attributes And Location

Modules can carry attributes. These may describe target information, data
layout, compilation options, symbol names, or project-specific metadata.
Modules also have locations for diagnostics.

## Pass Anchor

Many passes run on `builtin.module`. A module pass can see multiple functions
and top-level declarations. This makes it useful for whole-program
transformations, symbol cleanup, call graph changes, and executable formation.

## Serialization Boundary

A module is often the unit parsed from or printed to a file. It is also a
natural boundary for bytecode, portable artifacts, and test cases.

## Whole-Program Context

Some transformations need context beyond one function. A module provides that
context. For example, inlining, duplicate function elimination, symbol
visibility cleanup, and executable packaging often need module-level knowledge.

## Example

```mlir
module attributes {target = "example"} {
  func.func private @helper(%x: i32) -> i32 {
    return %x : i32
  }

  func.func @main(%arg0: i32) -> i32 {
    %0 = func.call @helper(%arg0) : (i32) -> i32
    return %0 : i32
  }
}
```

The module owns two function symbols and an attribute dictionary.

## Common Mistakes

Do not assume "module" means the same thing in every compiler. In MLIR it is a
specific operation, but dialects may also define their own module-like
operations. Do not ignore module attributes; they often carry target or layout
information that later passes require.

## Related Concepts

Modules connect to [Symbol](symbol.md), [Symbol Table](symbol-table.md),
[Function](function.md), [Pass](pass.md), [Pass Pipeline](pass-pipeline.md),
and [Source Map](source-map.md).
