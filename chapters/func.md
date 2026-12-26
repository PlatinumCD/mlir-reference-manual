# `func` Dialect

A printer handles eight labels at a time. For 19 labels it needs two
full batches and a final batch of three. A shared helper computes
both numbers. One caller only cares how many places to fill on the
last sheet. Can the compiler avoid computing the number of full
batches?

The answer depends on what the compiler knows about the boundary
between these two functions. The `func` dialect describes that
boundary with names, signatures, calls and returns. Keeping the
boundary can save code space and preserve a public interface.
Removing it can expose an unused calculation.

## Read the contract at both ends

Open [batches.mlir](../examples/batches.mlir). The numbers represent
nonnegative counts, and the batch width must be nonzero.

```mlir
module {
  func.func private @split(%count: i32, %width: i32) -> (i32, i32) {
    %full = arith.divui %count, %width : i32
    %tail = arith.remui %count, %width : i32
    return %full, %tail : i32, i32
  }
  func.func @last_batch(%count: i32) -> i32 {
    %eight = arith.constant 8 : i32
    %full, %tail = func.call @split(%count, %eight) : (i32, i32) -> (i32, i32)
    return %tail : i32
  }
}
```

Follow the call for `%count = 19`. The first argument becomes the
helper's count, and the constant 8 becomes its width. Unsigned
division gives 2 and the remainder gives 3. The two operands of the
first return specify that order. The caller binds both results and
returns the second. When the count is 16, the result is zero: no
partial sheet is needed.

There are two subtle contracts here. The type `(i32, i32) -> (i32,
i32)` tells the verifier what crosses the boundary. It cannot tell
the verifier that the width must be positive, or that the second
result is the remainder. Swapping the results of the first return
still type-checks. A test for 19 labels catches that error because
the two answers differ.

## Compare two compilation choices

Run these commands independently on the original file.

```bash
mlir-opt examples/batches.mlir --inline --canonicalize
mlir-opt examples/batches.mlir --convert-to-llvm
```

With inlining, the private helper's only call disappears. Its returned
values become ordinary values inside the caller. The quotient has no
remaining use, and the divisor is the known nonzero constant 8.
After simplification the result is:

```mlir
func.func @last_batch(%count: i32) -> i32 {
  %eight = arith.constant 8 : i32
  %tail = arith.remui %count, %eight : i32
  return %tail : i32
}
```

The second command preserves the call and changes the representation
of the interface. Look for `!llvm.struct<(i32, i32)>`. The helper
inserts the quotient into field 0 and the remainder into field 1.
The caller extracts field 1 for its result. The two MLIR results
have become fields of a single LLVM result. This is why a pass that
changes a function signature must coordinate with its callers.
Looking only at the return inside the definition misses half of
the change.

## When should the boundary survive?

Suppose the printer vendor supplies `@split` in a library and your
compiler can see only a declaration. It knows how to pass the
arguments but cannot inspect the computation. It cannot simply delete
the call because a result is unused. The implementation may also
record statistics or access a device. Even if the body is visible,
copying a large helper into many callers can increase code size.

To keep the boundary for this experiment, add `attributes {no_inline}`
between the helper's result type and its opening brace. The first
command now leaves the call in place. Do not confuse this with
`private`. Visibility limits the scope of the name, while `no_inline`
instructs the inliner. A private helper can be an excellent candidate
for inlining precisely because the compiler can account for its uses.

For an indirect call, the callable itself becomes an SSA value.
[Symbol](terminology/symbol.md) walks through a runtime choice
between two functions. When comparing backends, read the
[function chapter](terminology/function.md) alongside the conversion
reference below, especially if the interface contains memrefs or
several results.

## Core concepts

### Functions are Symbols

A `func.func` is a symbol operation. It has a symbol name:

```mlir
func.func @add(%lhs: f32, %rhs: f32) -> f32 {
  %sum = arith.addf %lhs, %rhs : f32
  return %sum : f32
}
```

A direct call refers to that symbol:

```mlir
%0 = func.call @add(%x, %y) : (f32, f32) -> f32
```

This is different from an SSA value. The function definition is not passed
directly as a block argument. Calls use symbol references.

### Functions are Isolated from Above

`func.func` is `IsolatedFromAbove`.

That means operations inside a function cannot implicitly capture SSA values
defined outside the function. Pass external SSA data as arguments. A symbol reference can identify a
global or a callable, but an operation must still materialize any runtime
value that the body needs from it.

This property is important for:

- Parallel compiler passes.
- Function-level analyses.
- Cloning and outlining.
- Symbol-based call graph reasoning.

### External Declarations

A function without a body is an external declaration:

```mlir
func.func private @external_scale(f32) -> f32
```

Declarations are useful for runtime calls or functions that will be supplied
by another module or library.

### Function Type

The type of a `func.func` is a built-in function type:

```text
(input types) -> (result types)
```

For example:

```mlir
func.func @pair(%x: i32, %y: f32) -> (i32, f32) {
  func.return %x, %y : i32, f32
}
```

The operands of every `func.return` must match the function result types.

The operands and result types of every `func.call` must match the callee's
function type.

### Direct versus Indirect Calls

Direct call:

```mlir
%0 = func.call @add(%x, %y) : (f32, f32) -> f32
```

Indirect call:

```mlir
%fn = func.constant @add : (f32, f32) -> f32
%0 = func.call_indirect %fn(%x, %y) : (f32, f32) -> f32
```

Use direct calls when the callee is statically known. Use indirect calls when
the callee is represented as a value of function type.

### Attributes on Functions, Arguments, and Results

`func.func` can carry:

- Function attributes.
- Argument attributes.
- Result attributes.

Example:

```mlir
func.func private @with_attrs(
  %x: i32 {test.readonly}
) -> (i32 {test.result}) attributes {test.marker} {
  func.return %x : i32
}
```

Only dialect attribute names may be used in function, argument, and result
attribute dictionaries. This prevents generic, unowned attribute names from
becoming ambiguous at important ABI boundaries.

### Visibility

Functions can have symbol visibility such as:

- public/default visibility
- `private`
- nested visibility forms supported by MLIR symbols

Private functions are internal to the current symbol table. This matters for
inlining, symbol DCE, duplicate elimination, and target lowering.

### No-Inline

Both `func.func` and `func.call` can carry a `no_inline` marker.

The Func inliner extension checks this marker. A call is not legal to inline
when either the call operation or the callable function says no-inline.

## Operations

::: {.op-index dialect="func"}
:::

### `func.func`

`func.func` defines a named function or external declaration.

```mlir
func.func @identity(%x: i32) -> i32 {
  func.return %x : i32
}
```

Important properties:

- It is a symbol.
- It implements `FunctionOpInterface`.
- It has one SSACFG region when defined.
- It can be external when it has no body.
- It is isolated from above.
- It creates an automatic allocation scope.
- It is an affine scope.
- It can carry argument and result attributes.

### `func.call`

`func.call` directly calls a function symbol in the same symbol scope.

```mlir
%0 = func.call @identity(%x) : (i32) -> i32
```

The callee is stored as a symbol reference attribute. The call's operand and
result types must match the referenced function type.

The custom syntax often prints as:

```mlir
%0 = call @identity(%x) : (i32) -> i32
```

The operation is still `func.call`.

### `func.constant`

`func.constant` creates an SSA value that refers to a function symbol.

```mlir
%fn = func.constant @identity : (i32) -> i32
```

This is needed because MLIR does not use ordinary SSA values to directly
capture function objects. A function symbol can be materialized as a value and
then passed to `func.call_indirect`.

### `func.call_indirect`

`func.call_indirect` calls a value of function type.

```mlir
%fn = func.constant @add : (f32, f32) -> f32
%0 = func.call_indirect %fn(%x, %y) : (f32, f32) -> f32
```

The callee value must have a function type. The operand and result types are
checked against that function type.

### `func.return`

`func.return` terminates a `func.func` body.

```mlir
func.return %value : i32
```

It has no results. Its operands must match the enclosing function's result
types.

When a function returns nothing, the custom syntax can be:

```mlir
func.return
```

or printed as:

```mlir
return
```

## Transformations

### Inlining

The generic `inline` pass can inline `func.call` operations when the Func
inliner extension is registered.

The inliner consults the participating dialects and a cost policy.
A legal call is a candidate, not a guarantee of inlining.

- `func.return` is rewritten into the appropriate branch or value replacement.
- `no_inline` on the call or callee prevents inlining.

Inlining is one of the most important transformations involving the `func`
dialect because it changes call graph structure and exposes optimization
opportunities inside callers.

### Duplicate Function Elimination

`duplicate-function-elimination` deduplicates functions that are equivalent except for symbol name. It
keeps one representative, erases duplicate definitions, and updates call sites.

Use it after transformations that generate many helper functions or specialize
functions in ways that may create identical bodies.

### Symbol Cleanup

Generic symbol passes often matter around `func.func`:

- `symbol-dce`: removes dead symbols.
- `symbol-privatize`: marks symbols private, with an option to exclude names.

These are not Func-only passes, but they are especially useful because
functions are common symbol definitions.

### Function Boundary Utilities

Several broader MLIR passes work at function boundaries and commonly affect
`func.func` signatures:

- `buffer-results-to-out-params`: converts memref-typed function results to
  out-parameters.
- `scalarize-single-element-tensor-return`: scalarizes private functions that
  return single-element tensors.
- Bufferization passes can convert tensor function boundaries to memref
  function boundaries.

When debugging a changed signature, inspect these passes before assuming
that `convert-func-to-llvm` was responsible.

### Transform Dialect Controls

Func also has Transform dialect operations:

- `transform.apply_conversion_patterns.func.func_to_llvm`
- `transform.func.cast_and_call`
- `transform.func.replace_func_signature`
- `transform.func.deduplicate_func_args`

These are Transform dialect operations that target Func operations or Func
conversion patterns.

Use them when a transform script needs to collect Func-to-LLVM conversion
patterns, replace value uses with a call, reorder function signatures, or
deduplicate function arguments.

## Conversions and lowering

### Func to LLVM

`convert-func-to-llvm` rewrites the calling interface:

- `func.func` to `llvm.func`
- `func.call` to `llvm.call`
- `func.call_indirect` to LLVM-compatible indirect call form
- `func.constant` to LLVM address/function value materialization
- `func.return` to `llvm.return`

Important behavior:

- Function argument types are converted using the LLVM type converter.
- Multiple function results are packed into an LLVM struct.
- Calls and returns are updated to match converted signatures.
- `index` bitwidth can be derived from data layout or overridden with
  `index-bitwidth`.
- `use-bare-ptr-memref-call-conv` can use bare pointers for memref arguments.
- `func.varargs` is interpreted for variadic LLVM signatures.
- Explicit `llvm.*` attributes on `func.func` can lower to LLVM function
  properties.

`set-llvm-module-datalayout` attaches an LLVM data layout string to the module for use by LLVM conversion.

### Func to EmitC

`convert-func-to-emitc` lowers Func operations to EmitC operations:

- `func.func` to `emitc.func`
- `func.call` to EmitC-compatible calls
- `func.return` to `emitc.return`

The pass has a `lower-to-cpp` option. Multi-result functions may be represented
with generated EmitC struct-like classes.

### Func to SPIR-V

`convert-func-to-spirv` lowers supported Func operations to SPIR-V:

- `func.func` to `spirv.func`
- `func.call` to `spirv.FunctionCall`
- `func.return` to `spirv.Return` or `spirv.ReturnValue`

SPIR-V has stricter function rules than generic Func. For example, multiple
return values are not generally converted in the simple pattern path.

The pass has options for emulating narrower scalar types and unsupported float
types.

### Conversion Interfaces

Func also registers conversion pattern interfaces used by broader conversion
pipelines:

- `convert-to-llvm`
- `convert-to-emitc`

This means a pipeline may call a broad conversion pass and still pick up Func
conversion patterns through the dialect interface.

## More examples

### Direct Function Call

```mlir
func.func @add_direct(%lhs: f32, %rhs: f32) -> f32 {
  %sum = arith.addf %lhs, %rhs : f32
  func.return %sum : f32
}

func.func @caller(%x: f32, %y: f32) -> f32 {
  %0 = func.call @add_direct(%x, %y) : (f32, f32) -> f32
  func.return %0 : f32
}
```

`@add_direct` is a function symbol. `func.call` references it directly.

### External Declaration

```mlir
func.func private @external_scale(f32) -> f32

func.func @use_external(%x: f32) -> f32 {
  %0 = func.call @external_scale(%x) : (f32) -> f32
  func.return %0 : f32
}
```

`@external_scale` has no body, so it is a declaration. Later lowering can map
it to a target-level function declaration.

### Indirect Call

```mlir
func.func @add_indirect(%lhs: f32, %rhs: f32) -> f32 {
  %sum = arith.addf %lhs, %rhs : f32
  func.return %sum : f32
}

func.func @indirect(%x: f32, %y: f32) -> f32 {
  %fn = func.constant @add_indirect : (f32, f32) -> f32
  %0 = func.call_indirect %fn(%x, %y) : (f32, f32) -> f32
  func.return %0 : f32
}
```

`func.constant` materializes a function symbol as a value. `func.call_indirect`
calls through that value.

### Argument and Result Attributes

```mlir
func.func private @with_attrs(
  %x: i32 {test.readonly}
) -> (i32 {test.result}) attributes {test.marker} {
  func.return %x : i32
}
```

Function boundary attributes are important because later ABI lowering may need
to preserve, translate, or reject them.

## Test a change to the signature

Change only the second result of `@split` to `i64`. There are now
at least two places to inspect: the value supplied by `func.return`
and the result types recorded on `func.call`. If the caller still
promises to return `i32`, it needs a policy as well. For this
specific width of eight, the remainder is between zero and seven;
narrowing it back to `i32` preserves the value. You would need a
different proof if the batch width itself became an unrestricted
64-bit argument.

A useful regression test checks the two unequal results, an exact
multiple, and the smallest nonempty batch. Add a zero-count test
before using the helper on an empty job. Keep the nonzero-width
precondition separate from the zero-count case.

## Common mistakes

- `func.func` is isolated from above. Body operations cannot implicitly capture
  outside SSA values.
- A bodyless `func.func` is an external declaration.
- `func.call` references a symbol, not an SSA function value.
- Use `func.constant` plus `func.call_indirect` for function-typed SSA values.
- `func.return` operands must exactly match the enclosing function result
  types.
- Only dialect attribute names are allowed in function, argument, and result
  attribute dictionaries.
- `no_inline` on a call or function prevents Func inlining.
- Signature conversion must update both function definitions and all call
  sites.
- Func-to-LLVM conversion has input invariants: no tensors, one-dimensional
  vectors, and reachable blocks.
- Multiple Func results may lower differently depending on the target. LLVM
  packs multiple results into a struct; EmitC may generate a struct-like
  return type; SPIR-V support is more restrictive.

## Source references

Primary definitions:

- [`mlir/include/mlir/Dialect/Func/IR/FuncOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/IR/FuncOps.td)
- [`mlir/include/mlir/Dialect/Func/IR/FuncOps.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/IR/FuncOps.h)
- [`mlir/lib/Dialect/Func/IR/FuncOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/IR/FuncOps.cpp)
- [`mlir/include/mlir/Dialect/Func/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/Transforms/Passes.td)
- [`mlir/lib/Dialect/Func/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/Transforms)
- [`mlir/include/mlir/Dialect/Func/Extensions/InlinerExtension.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/Extensions/InlinerExtension.h)
- [`mlir/lib/Dialect/Func/Extensions/InlinerExtension.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/Extensions/InlinerExtension.cpp)
- [`mlir/include/mlir/Dialect/Func/TransformOps/FuncTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/TransformOps/FuncTransformOps.td)
- [`mlir/lib/Dialect/Func/TransformOps/FuncTransformOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/TransformOps/FuncTransformOps.cpp)
- [`mlir/include/mlir/Conversion/FuncToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/FuncToLLVM)
- [`mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp)
- [`mlir/include/mlir/Conversion/FuncToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/FuncToEmitC)
- [`mlir/lib/Conversion/FuncToEmitC/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/FuncToEmitC)
- [`mlir/include/mlir/Conversion/FuncToSPIRV/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/FuncToSPIRV)
- [`mlir/lib/Conversion/FuncToSPIRV/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/FuncToSPIRV)

All Func dialect operations covered in this chapter:

- `func.call`
- `func.call_indirect`
- `func.constant`
- `func.func`
- `func.return`

Func-related passes and transforms covered:

- `inline`
- `duplicate-function-elimination`
- `symbol-dce`
- `symbol-privatize`
- `buffer-results-to-out-params`
- `scalarize-single-element-tensor-return`
- `set-llvm-module-datalayout`
- `transform.apply_conversion_patterns.func.func_to_llvm`
- `transform.func.cast_and_call`
- `transform.func.replace_func_signature`
- `transform.func.deduplicate_func_args`

Conversion paths covered:

- `convert-func-to-llvm`
- `convert-func-to-emitc`
- `convert-func-to-spirv`
- `convert-to-llvm`
- `convert-to-emitc`
