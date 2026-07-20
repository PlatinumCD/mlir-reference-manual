# Parsing And Printing

Parsing turns textual MLIR into in-memory IR. Printing turns in-memory IR back
into text. This is what makes MLIR practical to test, debug, review, and teach.

The intuitive model is: **parsing and printing are the bridge between human
readable IR and compiler data structures**.

## Supporting Concepts

```text
Parsing And Printing
├── Generic Operation Syntax
├── Custom Assembly Syntax
├── Dialect Parser
├── Dialect Printer
├── Type Parser
├── Type Printer
├── Attribute Parser
├── Attribute Printer
├── SSA Name Printing
├── Symbol Printing
├── Location Printing
└── Round-Trip Stability
```

## Generic Operation Syntax

Every operation can be represented in generic form. Generic form exposes the
operation name, operands, attributes, regions, successors, and types explicitly.
It is verbose but universal.

Generic syntax is useful when custom syntax is confusing or when debugging a
new operation.

## Custom Assembly Syntax

Custom assembly syntax is the readable form that most people use day to day:

```mlir
%0 = arith.constant 42 : i32
```

This is easier to read than a fully generic operation form. Custom syntax is
defined by declarative assembly formats or hand-written parser/printer methods.

## Dialect Parser And Printer

Dialects can define hooks for parsing and printing dialect-specific types and
attributes. Operation parsing and printing may also delegate to dialect-level
helpers.

This is why `#dialect.attribute<...>` and `!dialect.type<...>` forms can have
custom structure.

## Type And Attribute Parsing

Types and attributes need their own parsers and printers. A parser must
validate syntax enough to construct an object. The verifier then checks deeper
semantic rules.

Example:

```mlir
tensor<4x?xf32>
dense<[1, 2, 3]> : tensor<3xi32>
```

The parser must understand shaped types and dense element attributes.

## SSA Name Printing

Printed SSA names such as `%0`, `%arg0`, or `%sum` are for humans. They are not
the real identity of the value in memory. Printers choose stable names when
possible, but passes should not depend on printed names.

## Symbol Printing

Symbols are printed with `@` names:

```mlir
func.func @main()
```

Symbol names are semantically meaningful because symbol references use them.
Unlike SSA names, changing a symbol name requires updating references.

## Location Printing

Locations describe where IR came from. They may appear as file locations, name
locations, fused locations, or unknown locations. Locations matter for
diagnostics and debugging, but usually not for program semantics.

## Round-Trip Stability

Good parsing and printing should round-trip:

```text
text -> IR -> text -> IR
```

The exact whitespace may change, but the meaning should remain stable. This is
critical for tests and generated documentation.

## Example

```mlir
func.func @add(%a: i32, %b: i32) -> i32 {
  %sum = arith.addi %a, %b : i32
  return %sum : i32
}
```

The parser creates a module, function operation, block arguments, an `arith.addi`
operation, and a return operation. The printer reconstructs readable text from
those IR objects.

## Common Mistakes

Do not assume custom syntax shows every detail. Some types or attributes may be
elided because they can be inferred. Use generic printing when you need to see
the complete structure.

## Related Concepts

Parsing and printing connect to [Operation](operation.md),
[Custom Assembly Syntax](custom-assembly-syntax.md), [Type](type.md),
[Attribute](attribute.md), [Symbol](symbol.md), and [Tooling](tooling.md).
