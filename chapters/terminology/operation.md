# Operation

An operation is the central unit of MLIR. If you are looking at textual MLIR,
almost every meaningful line is an operation or part of an operation. A module
is an operation. A function is an operation. A loop is an operation. A constant,
an add, a branch, a tensor reshape, a GPU launch, and an LLVM intrinsic are all
operations.

The intuitive model is: **an operation is a typed compiler statement with
structured metadata and optional nested IR**. Some operations behave like simple
instructions. Others behave like containers.

## Supporting Concepts

```text
Operation
├── Name
├── Summary
├── Description
├── Operands
├── Results
├── Attributes
├── Properties
├── Regions
├── Successors
├── Traits
├── Interfaces
├── Effects
├── Builders
├── Verifier
├── Folder
├── Canonicalization Patterns
├── Parser
├── Printer
├── Assembly Format
└── Extra C++ Methods
```

## Name, Summary, And Description

The name is the stable operation identifier, normally `dialect.operation`.
Examples include `arith.addi`, `func.call`, `scf.for`, and `memref.load`.
The dialect prefix tells you who owns the operation. The operation suffix tells
you what concept it represents inside that dialect.

The summary is a short phrase used by generated documentation. The description
is the longer explanation of semantics, operands, regions, examples, and
constraints. In many MLIR projects, both live in TableGen.

## Operands And Results

Operands are the input SSA values consumed by an operation. Results are the
output SSA values produced by an operation.

```mlir
%sum = arith.addi %lhs, %rhs : i32
```

Here `%lhs` and `%rhs` are operands. `%sum` is the result. The operation has
one result type, `i32`.

Some operations have no results, such as `func.return`. Some have multiple
results, such as operations that return a data value and a token. Some have
variadic operands or variadic results.

## Attributes And Properties

Attributes are compile-time data attached to the operation. They are not SSA
values. A dense constant payload, a string symbol name, an integer flag, or an
affine map can be an attribute.

Properties are a newer MLIR mechanism for operation-owned structured data. They
serve a similar broad purpose to attributes, but are stored separately from the
attribute dictionary and can be represented with generated C++ property
structures. When reading older dialects, you will mostly see attributes. When
reading newer operation definitions, you may see properties used for inherent
operation data.

The beginner rule is: operands are runtime SSA inputs, while attributes and
properties are compile-time operation data.

## Regions And Successors

A region is nested IR owned by an operation. `func.func` owns a region for the
function body. `scf.for` owns a region for the loop body. `scf.if` owns regions
for the then and else branches.

Successors are block targets used by branch-like operations. `cf.br` and
`cf.cond_br` have successors because they transfer control to blocks.

Operations can have neither, one, or both. A simple `arith.addi` has no regions
and no successors. A function has a region but no control-flow successor list.
A low-level branch has successors but no nested region.

## Traits, Interfaces, And Effects

Traits are reusable static facts, such as "this operation is a terminator" or
"all operands and results have the same type." Interfaces are queryable APIs,
such as memory effects, inlining behavior, bufferization behavior, or loop-like
behavior.

Effects describe behavior beyond producing SSA results. A pure add has no
effects. A memory store writes memory. An allocation allocates a resource. A
call may have unknown effects unless the compiler can prove more.

Generic passes rely heavily on traits, interfaces, and effects. They are why
MLIR can optimize across dialects without hard-coding every operation name.

## Builders, Verifier, Folder, And Canonicalization

Builders are C++ helpers for constructing the operation. A verifier checks that
an operation instance is valid. A folder performs local simplification, often
with constants. Canonicalization patterns rewrite the operation into simpler or
more standard forms.

For example, an operation might verify that two operands have the same type,
fold when both operands are constants, and canonicalize away an identity case.

## Parser, Printer, And Assembly Format

Every operation can be printed in generic MLIR form. Many operations define
custom assembly syntax so the IR is easier to read.

```mlir
%0 = arith.constant 42 : i32
```

That is a custom-friendly form. The generic form is more explicit but noisier.
Declarative assembly formats cover many operations. More complicated syntax
uses custom parser and printer C++ methods.

## Extra C++ Methods

Operations often expose helper methods. A loop operation may have methods to
get its lower bound, upper bound, step, body, or induction variable. A call
operation may expose the callee symbol. These methods make passes less brittle
than manually unpacking operands and attributes everywhere.

## Common Mistakes

Do not confuse an operation with a dialect. A dialect owns many operations.
Do not assume every operation is an instruction. Some operations are containers
or declarations. Do not assume operands are the only inputs; attributes,
properties, regions, and successors can be just as semantically important.

## Related Concepts

Operations connect directly to [Value](value.md), [Type](type.md),
[Attribute](attribute.md), [Region](region.md), [Trait](trait.md),
[Interface](interface.md), [Verification](verification.md), and
[Rewrite Pattern](rewrite-pattern.md).
