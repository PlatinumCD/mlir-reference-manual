# Custom Assembly Syntax

Custom assembly syntax is the human-friendly textual form of an operation,
type, or attribute. It is why MLIR can be both generic enough for tooling and
readable enough for humans.

The intuitive model is: **custom assembly is a pretty but precise view of the
same underlying IR**.

## Supporting Concepts

```text
Custom Assembly Syntax
├── Declarative Assembly Format
├── Custom Parser
├── Custom Printer
├── Operands And Results
├── Attributes
├── Properties
├── Regions
├── Successors
├── Type Elision
├── Attribute Elision
└── Generic Form Fallback
```

## Declarative Assembly Format

Many operations define syntax with a declarative assembly format in TableGen.
This is a compact grammar that tells MLIR how to parse and print the operation.

Declarative formats work well when the syntax is regular. They reduce
hand-written C++ and make operation definitions easier to inspect.

## Custom Parser And Printer

Some operations are too complicated for declarative formats. They use
hand-written parser and printer methods.

This is common for operations with unusual region syntax, optional groups,
complex type elision, or syntax inherited from a source language.

## Operands, Results, Attributes, And Properties

Custom syntax must still account for the operation's real pieces. Operands and
results are SSA values. Attributes and properties store compile-time data.

The printed form may hide some attributes when they are inherent to the syntax,
but they still exist in the operation representation.

## Regions And Successors

Operations with nested regions often have custom syntax:

```mlir
scf.if %cond {
  ...
} else {
  ...
}
```

The syntax is easy to read, but underneath it is an operation with regions.
Branch operations may print successor blocks in a compact form.

## Type Elision

Custom assembly often omits types that can be inferred. This keeps IR readable.
For example, a result type may be inferred from operands or a function
signature.

Type elision is convenient but can be confusing. If you are unsure where a type
comes from, print generic form or inspect the operation definition.

## Attribute Elision

Some attributes are printed in special positions rather than inside the general
attribute dictionary. Others may be omitted when they have default values.

This means the absence of an attribute in the printed dictionary does not
always mean the operation has no inherent metadata.

## Generic Form Fallback

Generic form is always available and exposes the structure more explicitly. It
is useful for debugging:

```text
"dialect.operation"(%operand) {attr = ...} : (...) -> (...)
```

Generic form is not as friendly, but it is honest about the operation shape.

## Example

Readable custom form:

```mlir
%0 = arith.constant 1 : i32
```

Conceptually, this operation still has a name, result, attribute payload, and
result type. The syntax just presents those pieces compactly.

## Common Mistakes

Do not think custom syntax is a different IR. It is a different textual view of
the same IR. Do not assume elided types or attributes are unimportant. They may
be inferred or stored elsewhere.

## Related Concepts

Custom assembly connects to [Parsing And Printing](parsing-and-printing.md),
[Operation](operation.md), [Type](type.md), [Attribute](attribute.md), and
[Verification](verification.md).
