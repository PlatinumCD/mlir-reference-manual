# Function

A function is a callable symbol with a signature and usually a body region.
Most MLIR users first encounter functions through the `func` dialect, but other
dialects can define function-like operations too.

The intuitive model is: **a function is a named callable region with typed
inputs and outputs**.

## Supporting Concepts

```text
Function
├── Symbol Name
├── Function Type
├── Arguments
├── Results
├── Body Region
├── Calls
├── Returns
├── Visibility
├── Argument Attributes
├── Result Attributes
├── External Declaration
├── Inlining
├── Signature Conversion
└── ABI And Lowering Rules
```

## Symbol Name

Functions are usually symbols:

```mlir
func.func @add_one(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %0 = arith.addi %x, %c1 : i32
  return %0 : i32
}
```

The symbol name is `@add_one`.

## Function Type

The function type describes input and result types:

```text
(i32) -> i32
```

Function-like operations may store the type directly or derive it from the
argument and result lists.

## Arguments And Results

Function arguments are block arguments of the entry block. Function results are
the values returned by the terminator operation, such as `func.return`.

Arguments and results may also carry attributes. These are useful for ABI
metadata, lowering hints, memory layout information, or frontend annotations.

## Body Region

A function with a body owns a region. The body region contains the function's
IR. An external declaration has no body:

```mlir
func.func private @external(i32) -> i32
```

External declarations tell the compiler that the callable exists elsewhere.

## Calls And Returns

A direct call references a function symbol:

```mlir
%0 = func.call @add_one(%arg0) : (i32) -> i32
```

An indirect call uses a function value, usually produced by `func.constant` or
another mechanism. Not every target supports indirect calls equally.

## Visibility

Function visibility affects optimization and linkage. A private function can be
internalized and removed if unused. A public function may be an externally
visible entry point.

## Inlining

Inlining replaces a call with the callee body. This requires careful handling
of arguments, results, regions, symbol visibility, and side effects.

Inlining is controlled by dialect interfaces and inlining passes. Function-like
operations must participate correctly for generic inlining to work.

## Signature Conversion

Function signatures often change during lowering. For example, tensor
arguments may become memrefs, `index` may become a fixed-width integer, or
multiple results may become pointer arguments in an ABI-specific form.

Signature conversion rewrites the function type, entry block arguments, calls,
and returns consistently.

## ABI And Lowering Rules

An ABI describes how functions are called at a boundary. MLIR function IR may
be more abstract than the target ABI. Lowering to LLVM, SPIR-V, EmitC, or a VM
runtime often changes calling conventions and data representation.

## Example

```mlir
func.func @main(%x: i32) -> i32 {
  %result = func.call @helper(%x) : (i32) -> i32
  return %result : i32
}

func.func private @helper(%y: i32) -> i32 {
  return %y : i32
}
```

`@main` calls the private function `@helper`.

## Common Mistakes

Do not assume all functions are `func.func`. LLVM, SPIR-V, GPU, and project
dialects may have function-like operations. Do not change function signatures
without also fixing calls and returns.

## Related Concepts

Functions connect to [Symbol](symbol.md), [Module](module.md),
[Region](region.md), [Type Conversion](type-conversion.md),
[Dialect Conversion](dialect-conversion.md), and [Lowering](lowering.md).
