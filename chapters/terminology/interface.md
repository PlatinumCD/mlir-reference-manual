# Interface

An interface is a reusable API implemented by operations, dialects, types, or
attributes. Interfaces are one of the main mechanisms that let independent MLIR
dialects work with generic compiler infrastructure.

The intuitive model is: **an interface is a contract that says "you can ask me
these questions"**.

## Supporting Concepts

```text
Interface
├── Operation Interface
├── Dialect Interface
├── Type Interface
├── Attribute Interface
├── Query Methods
├── Default Methods
├── External Models
├── Promised Interfaces
├── Generic Transform Support
├── Analysis Support
└── Conversion And Lowering Hooks
```

## Operation Interfaces

Operation interfaces let passes ask operations about behavior. Examples include
memory effects, inlining behavior, loop-like structure, region branch behavior,
bufferization behavior, or shape inference.

An operation can implement an interface directly. Then generic code can work
with it without knowing the concrete operation class.

## Dialect Interfaces

Dialect interfaces expose behavior for an entire dialect. For example, a
dialect might provide inlining policy, conversion hooks, or materialization
logic.

Dialect interfaces are useful when behavior belongs to the dialect as a whole
rather than one operation.

## Type And Attribute Interfaces

Types and attributes can also implement interfaces. A type interface might
expose shape or layout information. An attribute interface might expose target
configuration or stored-module behavior.

This matters for dialects that put important semantics in types or attributes
instead of operations.

## Query Methods And Default Methods

Interfaces define methods. Some methods must be implemented. Others can have
defaults. A pass calls those methods through the interface, not through a
concrete operation type.

For example, a memory-effect interface may let a pass ask which resources an
operation reads or writes.

## External Models

External models allow an interface implementation to be attached outside the
operation's original definition. This is powerful for integrations: one project
can add interface behavior for operations defined by another project without
modifying the original dialect source.

## Promised Interfaces

Promised interfaces let a dialect declare that an interface model will be
provided later. This helps avoid loading all dialects or extensions eagerly.

## Generic Transform Support

Interfaces are essential for generic transforms. A bufferization pass can work
across many tensor dialects if those operations implement bufferization
interfaces. A shape inference pass can work across many operations if they
implement type inference interfaces.

## Example

Imagine two loop operations from different dialects. If both implement a
loop-like interface, a pass can ask for induction variables, bounds, and body
regions without knowing whether the operation is `scf.for`, an affine loop, or
a project-specific loop.

## Common Mistakes

Do not confuse interfaces with inheritance in a source language. Interfaces are
compiler-query contracts. Do not assume an operation without a familiar name is
unsupported by generic passes; it may implement the right interface.

## Related Concepts

Interfaces connect to [Operation](operation.md), [Dialect](dialect.md),
[Trait](trait.md), [Analysis](analysis.md), [Bufferization](bufferization.md),
[Shape Inference](shape-inference.md), and [Side Effects](side-effects.md).
