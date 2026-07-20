# Attribute

An attribute is immutable compile-time data stored in MLIR. Attributes are used
on operations, types, functions, arguments, results, and symbol references.

The intuitive model is: **an attribute is metadata that the compiler knows now,
not a runtime SSA value computed later**.

## Supporting Concepts

```text
Attribute
├── Syntax
├── Storage And Uniquing
├── Parameters
├── Parser
├── Printer
├── Verifier
├── Builtin Attributes
├── Dialect Attributes
├── Dictionary Attributes
├── Array Attributes
├── Symbol References
├── Dense Elements
├── Attribute Interfaces
├── Constant Materialization
└── C++ AttrDef
```

## Syntax

Attributes appear in several places:

```mlir
%0 = arith.constant 42 : i32
func.func @main() attributes {sym_visibility = "public"} {
  return
}
```

The integer `42` is represented as an attribute on the constant operation. The
function visibility is a string attribute in the function's attribute
dictionary.

## Storage, Uniquing, And Parameters

Like types, attributes are uniqued in an MLIR context. Attribute parameters are
the data that define the attribute. A string attribute stores a string. An
integer attribute stores a value and type. A dense elements attribute stores a
shaped literal payload.

Dialect attributes can have custom parameters, parsers, printers, and
verification rules.

## Builtin And Dialect Attributes

Builtin attributes include integers, floats, strings, arrays, dictionaries,
symbols, affine maps, locations, and dense elements. Dialects add attributes
for domain-specific metadata such as fast-math flags, memory spaces, layouts,
hardware annotations, GPU target information, or runtime configuration.

## Dictionary And Array Attributes

A dictionary attribute maps names to attributes. Operation attribute lists are
often represented as dictionaries.

An array attribute stores an ordered list of attributes. Arrays are useful for
lists of dimensions, symbol references, flags, or nested metadata.

## Symbol References

Symbol reference attributes point to symbols by name:

```mlir
func.call @callee() : () -> ()
```

The callee name is represented as a symbol reference. Symbol references are not
SSA values. They are looked up through symbol tables.

## Dense Elements

Dense elements attributes store literal tensor or vector data:

```mlir
%c = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
```

The tensor value is not computed by a loop. It is embedded in the IR as
compile-time data.

## Attribute Interfaces

Attributes can implement interfaces. This lets generic code ask questions about
an attribute without knowing its concrete class. For example, a target
configuration attribute might expose methods for retrieving target properties.

## Constant Materialization

Attributes often become constants. A dialect can define how to materialize an
attribute as an operation. This is important when folding produces an attribute
result that must become an SSA value.

## Example

```mlir
%0 = arith.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi32>
```

The operation is `arith.constant`. The literal matrix is a dense elements
attribute. The result value has type `tensor<2x2xi32>`.

## Common Mistakes

Do not confuse attributes with operands. Operands are SSA values. Attributes
are compile-time data. Do not put runtime-changing data in attributes. If the
value changes during execution, it should usually be an SSA value or memory
state, not an attribute.

## Related Concepts

Attributes connect to [Operation](operation.md), [Type](type.md),
[Symbol](symbol.md), [Parsing And Printing](parsing-and-printing.md), and
[Folding](folding.md).
