# Symbol Table

A symbol table is a scoped collection of named operations that other operations
can reference symbolically. Symbols let MLIR represent things like functions,
globals, kernels, modules, hardware entities, and other named declarations
without directly embedding pointers in textual IR.

The intuitive model is: **a symbol table is MLIR's named-address book for IR
objects**.

## Supporting Concepts

```text
Symbol Table
├── Symbol Table Operation
├── Symbol Operation
├── Symbol Name
├── Symbol Reference Attribute
├── Lookup
├── Insertion
├── Erasure
├── Renaming
├── Nested Symbol Tables
├── Visibility
├── Symbol Uses
└── Verification
```

## Symbol Table Operation

A symbol table operation owns a namespace of symbols. `builtin.module` is the
most familiar example. It can contain symbol operations such as functions.

Conceptually:

```mlir
module {
  func.func @add(...) { ... }
  func.func @main(...) { ... }
}
```

The module provides the symbol table. The functions are named entries in that
table.

## Symbol Operation

A symbol operation is an operation with a symbol name. In textual MLIR, symbol
names commonly appear with `@`.

```mlir
func.func @kernel(%arg0: i32) -> i32
```

Here `@kernel` is the function's symbol name. Other operations can refer to it.

## Symbol Name

The symbol name is usually stored as an attribute, often `sym_name`. It must be
unique within the nearest relevant symbol table.

The printed `@name` syntax is convenient, but the underlying idea is an
operation-owned name that can be checked, renamed, and referenced.

## Symbol Reference Attribute

A symbol reference attribute refers to a symbol by name. Calls use symbol
references to name callees:

```mlir
func.call @kernel(%x) : (i32) -> i32
```

The call does not contain the function body. It contains a reference that can be
resolved through symbol lookup.

## Lookup

Lookup finds the operation named by a symbol reference. The lookup rules depend
on symbol table nesting and whether the reference is flat or nested.

For beginners, the key question is:

```text
When I see @foo, which operation does @foo refer to?
```

Symbol table utilities answer that question consistently.

## Insertion

When adding a new symbol operation, a pass must ensure the name is valid and
unique in the target symbol table. If a pass creates a helper function named
`@helper`, but that name already exists, it must choose a unique name or update
references carefully.

Symbol insertion is not just pushing an operation into a region.

## Erasure

Erasing a symbol operation is safe only when no required symbol uses remain.
Deleting a function that still has call sites leaves broken references.

Passes that erase symbols commonly need symbol-use analysis or a controlled
whole-module rewrite.

## Renaming

Renaming a symbol requires updating all symbol references that should continue
to point to it. Directly changing `sym_name` without updating uses can break
the IR.

MLIR provides symbol-table utilities because renaming correctly is easy to get
wrong by hand.

## Nested Symbol Tables

Symbol tables can nest. A module may contain another module-like operation, and
that nested operation may define its own symbols.

Nested references may need to specify a path through symbol tables. This is
common in systems with modules, hardware components, or nested program units.

The beginner rule is: symbol names are not necessarily global across the entire
IR; they are scoped.

## Visibility

Symbol visibility controls whether a symbol is public, private, or nested in a
way that restricts access. Visibility affects linking, optimization, dead symbol
elimination, and whether external users may refer to a symbol.

For example, a private helper function may be deleted if it has no uses inside
the module. A public function may need to remain because external code can call
it.

## Symbol Uses

A symbol use is an operation or attribute that references a symbol. Calls are
the obvious example, but symbol uses can appear in many dialect-specific
attributes.

Before transforming symbols, passes need to know where uses are and whether
they are nested inside regions that should be inspected.

## Verification

Symbol verification checks rules such as:

```text
Symbol Verification
├── Symbol names are unique in a table
├── References resolve to existing symbols
├── Visibility rules are respected
├── Nested references are well-formed
└── Symbol-bearing operations appear in valid places
```

These checks catch broken IR before later passes depend on symbol structure.

## Example

```mlir
module {
  func.func @square(%x: i32) -> i32 {
    %0 = arith.muli %x, %x : i32
    return %0 : i32
  }

  func.func @main(%arg0: i32) -> i32 {
    %1 = func.call @square(%arg0) : (i32) -> i32
    return %1 : i32
  }
}
```

The module is the symbol table. `@square` and `@main` are symbols. The
`func.call` operation uses a symbol reference to call `@square`.

## Common Mistakes

Do not treat symbol names as plain strings that can be edited casually. Symbol
references must remain consistent.

Do not assume all symbols are globally visible. Symbol tables are scoped and can
nest.

Do not delete private-looking symbols without checking uses. Dialect-specific
attributes may contain symbol references.

## Related Concepts

Symbol tables connect to [Symbol](symbol.md), [Module](module.md),
[Function](function.md), [Verification](verification.md),
[Pass](pass.md), and [Tooling](tooling.md).
