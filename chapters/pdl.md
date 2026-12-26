# `pdl` Dialect

When is it safe to turn an addition into a left shift? A matcher
that looks for two operands of the same type would accept both of
these instructions:

```mlir
func.func @sums(%x: i32, %y: i32) -> (i32, i32) {
  %same = arith.addi %x, %x : i32
  %both = arith.addi %x, %y : i32
  return %same, %both : i32, i32
}
```

Call the function with `x = 3` and `y = 5`. The two answers must be
6 and 8. Doubling `x` gives 6 both times. An optimizer needs to
distinguish “two values of type `i32`” from “the **same SSA value**
in both operand positions.” The first fact lets the addition type
check. The second justifies the change.

PDL, the **Pattern Descriptor Language**, represents such conditions
and actions as MLIR. That lets a compiler combine several rules,
check their structure and compile them into a matcher. The compiler
does not prove the algebra for you. A structurally valid rule can
silently change a program's answer.

## A rule you can defend

For ordinary `i32` addition the low 32 bits of `x + x` equal those
of `x` shifted left by one. For `0x80000000` the low 32 bits are
zero in both cases. The shift amount is always less than the bit
width. These are the reasons the rule works for the plain integer
operations in this example. This is **not** a claim about floating
point, a claim that shifts are faster on your target, or a license
to attach new no-overflow promises.

Read [double.mlir](../examples/double.mlir) in two passes. First
stop at `pdl.rewrite` and list everything you have established.
Then read the region and check that each thing it constructs is
legal under just those assumptions.

```mlir
pdl.pattern @double : benefit(1) {
  %t = pdl.type : i32
  %x = pdl.operand : %t
  %root = pdl.operation "arith.addi"(%x, %x : !pdl.value, !pdl.value)
      -> (%t : !pdl.type)
  pdl.rewrite %root {
    %attr = pdl.attribute = 1 : i32
    %one = pdl.operation "arith.constant" {"value" = %attr}
        -> (%t : !pdl.type)
    %shift = pdl.result 0 of %one
    %result = pdl.operation "arith.shli"(%x, %shift : !pdl.value, !pdl.value)
        -> (%t : !pdl.type)
    pdl.replace %root with %result
  }
}
```

- `%t` fixes the type. Reuse of `%t` links the operand and result
  types; by itself this says nothing about the identity of the inputs.
- `%x` occurs twice in one operand list. The matcher binds the
  first occurrence to a value and compares the second against that
  binding. It doesn't need a theorem prover or the runtime bits.
- `%one` is a handle to a constant **operation**. The shift needs a
  handle to its **result**, hence `pdl.result 0`. The attribute
  `1 : i32` alone could not fill an operand slot.
- `pdl.replace` directs the driver to redirect the old result's
  users to the shift's result. The `return` in the input is one
  such user. You don't have to search for it yourself.

The pattern doesn't filter overflow flags: an unspecified attribute
isn't an assertion of absence. The example uses plain modular
arithmetic. When flags, extra attributes or a different operation
contract matter, constrain them as well or justify how your rewrite
handles the extra cases. Copying a flag without checking its meaning
can introduce poison into previously defined executions.

## Which tool owns the decision?

Use PDL for a graph shape you can describe with bindings and a
small number of conditions. A [native pattern](terminology/rewrite-pattern.md)
is often clearer if most of the work is effect analysis or custom
control flow. A [Transform program](transform.md) can answer a
different question: which region of the module should a particular
transformation visit, and in what order? Choosing the region does
not establish the precondition for every rewrite inside it.

## Core concepts

### Patterns as IR

A pattern is itself an operation. Here is a shorter one where the
replacement already exists. In `arith.bitcast %x : i32 to i32`,
both the bits and the type are unchanged. What would the matcher
need to check before removing the cast?

```mlir
pdl.pattern @same_bits : benefit(1) {
  %t = pdl.type : i32
  %x = pdl.operand : %t
  %root = pdl.operation "arith.bitcast"(%x : !pdl.value) -> (%t : !pdl.type)
  pdl.rewrite %root {
    pdl.replace %root with (%x : !pdl.value)
  }
}
```

Run `mlir-opt --convert-pdl-to-pdl-interp`. Find the operation-name
check, the operand and result counts, and the type checks. A cast
from `f32` to `i32` also preserves bits, but removing it would leave
a floating-point value where the user requires an integer. Reusing
`%t` rules that case out. In the generated rewriter, look for
`pdl_interp.replace`. There is no need to construct a new instruction.

The `benefit` helps the rewrite driver choose among competing matches.
It does not establish that a rewrite is correct or save a particular
number of machine cycles.

Inside the pattern body, most operations describe matcher structure. The final
operation is `pdl.rewrite`, which either names an external rewrite function or
contains a rewrite region.

### Handles, Not Payload Values

PDL values are handles to MLIR concepts:

| PDL type | C++ concept |
| --- | --- |
| `!pdl.operation` | `mlir::Operation *` |
| `!pdl.value` | `mlir::Value` |
| `!pdl.attribute` | `mlir::Attribute` |
| `!pdl.type` | `mlir::Type` |
| `!pdl.range<T>` | A range of PDL handles. |

A value of type `!pdl.value` is not an SSA value in the program being compiled.
It refers to such a value. Reading the handle during matching doesn't
execute the instruction that produced the value.

### Match Region and Rewrite Region

The main body of `pdl.pattern` describes the match. It can bind handles to
payload operations, operands, attributes, types, and results.

The `pdl.rewrite` operation describes the action. It has two forms:

- External rewrite: `pdl.rewrite %root with "rewriter"(...args...)`
- Inline PDL rewrite: `pdl.rewrite %root` followed by a region in braces.

Inline rewrites may create operations with `pdl.operation`, then use
`pdl.replace` or `pdl.erase`.

### Roots

Return to `@same_bits`. Its final operation names the cast, not the
value that will replace it:

```mlir
pdl.rewrite %root {
  pdl.replace %root with (%x : !pdl.value)
}
```

The cast is the operation a driver can offer to this pattern. From
there the matcher can inspect its operand. A value alone could have
many users, so starting at `%x` would pose a different search problem.
If the root is omitted, the PDL-to-PDLInterp lowering selects a root
among candidate operations in the pattern.

### Native Constraints and Rewrites

Some checks or rewrites are easier or only possible in C++. PDL supports this
with named native hooks:

- `pdl.apply_native_constraint "name"(...args...)`
- `pdl.apply_native_rewrite "name"(...args...)`
- `pdl.rewrite %root with "name"(...args...)`

The names are not defined by the PDL dialect itself. They must be registered by
the consumer of the PDL pattern module.

### PDL and PDLInterp

PDL is the authoring form. `pdl_interp` is the interpreter form.

The `convert-pdl-to-pdl-interp` pass lowers `pdl.pattern` operations to a
matcher function and generated rewriter functions. That lowering builds a
predicate tree from the PDL pattern, emits `pdl_interp` checks and switches, and
erases the original `pdl.pattern` operations.

## Operations

::: {.op-index dialect="pdl"}
:::

The dialect has 15 operations.

| Operation | Purpose |
| --- | --- |
| `pdl.pattern` | Defines one rewrite pattern and its benefit. |
| `pdl.operation` | Describes an operation to match or an operation to create. |
| `pdl.operand` | Binds one external operand value in the match. |
| `pdl.operands` | Binds a range of external operand values. |
| `pdl.attribute` | Binds or constructs an attribute handle. |
| `pdl.type` | Binds or constructs one type handle. |
| `pdl.types` | Binds or constructs a range of type handles. |
| `pdl.result` | Extracts one result from an operation handle. |
| `pdl.results` | Extracts a result group or all results from an operation handle. |
| `pdl.rewrite` | Terminates a pattern and specifies the rewrite. |
| `pdl.replace` | Replaces an operation with values or another operation's results. |
| `pdl.erase` | Erases an operation. |
| `pdl.range` | Constructs a range of PDL values or types inside a rewrite. |
| `pdl.apply_native_constraint` | Calls an externally registered native constraint. |
| `pdl.apply_native_rewrite` | Calls an externally registered native rewrite inside a rewrite region. |

### Matcher Operations

`pdl.operation` is the central matcher operation. It can constrain:

- Operation name.
- Operand handles.
- Attribute handles by name.
- Result type handles.

Example:

```mlir
%root = pdl.operation "arith.addi"(%lhs, %rhs : !pdl.value, !pdl.value)
    -> (%type : !pdl.type)
```

`pdl.operand` and `pdl.operands` describe incoming values that are not otherwise
defined in the pattern. `pdl.result` and `pdl.results` walk from an operation
handle to result value handles.

`pdl.attribute`, `pdl.type`, and `pdl.types` may be unconstrained or fixed to
constant attributes/types. An unconstrained type can still be tied to operands,
attributes, or operation results so equality constraints are implied.

### Rewrite Operations

`pdl.rewrite` has either an inline body or a native rewrite name.

Inside an inline rewrite:

- `pdl.operation` means create an operation.
- `pdl.replace` replaces the matched op.
- `pdl.erase` erases the matched op.
- `pdl.range` can build replacement value/type ranges.
- `pdl.apply_native_rewrite` can call out to C++.

The same operation name can therefore have different meaning depending on
context. A `pdl.operation` in the matcher describes an operation that already
exists. A `pdl.operation` inside `pdl.rewrite` describes an operation to create.

### Native Hook Operations

`pdl.apply_native_constraint` checks a condition. It can also return PDL handles
such as attributes, values, or types, but it cannot return an operation handle.

`pdl.apply_native_rewrite` performs or helps perform a rewrite. It may produce
PDL handles that later operations use in the rewrite body.

The external hook names are string attributes. The dialect verifies the shape of
the call, but the actual implementation is supplied by the pattern consumer.

### Assembly Aliases

Inside `pdl.pattern`, the default dialect is `pdl`. Tests and examples often
omit the prefix:

```mlir
%root = operation "foo.op"
rewrite %root { erase %root }
```

That is the same dialect as:

```mlir
%root = pdl.operation "foo.op"
pdl.rewrite %root { pdl.erase %root }
```

This book uses the `pdl.` prefix in most explanations to keep the dialect
visible.

## Types

| Type | Meaning |
| --- | --- |
| `!pdl.attribute` | Handle to an MLIR attribute. |
| `!pdl.operation` | Handle to an MLIR operation. |
| `!pdl.value` | Handle to an MLIR SSA value. |
| `!pdl.type` | Handle to an MLIR type. |
| `!pdl.range<attribute>` | Range of attribute handles. |
| `!pdl.range<operation>` | Range of operation handles. |
| `!pdl.range<value>` | Range of value handles. |
| `!pdl.range<type>` | Range of type handles. |

`!pdl.range` cannot contain another range. The range element must be one of
attribute, operation, value, or type.

The `pdl.range` operation itself currently constructs ranges of values or
types in rewrite regions.

## Transformations

The PDL dialect itself is mainly a representation. Its most important
transformation is conversion to the interpreter dialect:

```text
-convert-pdl-to-pdl-interp
```

This pass:

- Creates a `pdl_interp.func @matcher`.
- Creates a nested `module @rewriters`.
- Lowers match structure to `pdl_interp` checks, switches, traversals, and
  `record_match`.
- Lowers inline rewrites to `pdl_interp` rewrite operations.
- Removes the original `pdl.pattern` operations.

PDL also has ordinary parsing, verification, and canonicalization support, but
the major pipeline boundary is the PDL-to-PDLInterp lowering.

## Conversions and lowering

### Into PDL

PDL can be written directly, but it is often generated.

Common sources:

- PDLL source compiled to MLIR PDL.
- Tests or tools that construct pattern modules.
- Frontends that want to emit rewrite patterns as data.
- C++ code that builds `pdl.pattern` operations programmatically.

### Out of PDL

The main lowering path is:

```text
pdl.pattern
  -> convert-pdl-to-pdl-interp
  -> pdl_interp matcher and rewriter functions
  -> bytecode/runtime pattern application infrastructure
```

PDL does not lower to LLVM, SPIR-V, or executable code directly. It lowers to a
pattern interpreter representation used by MLIR rewrite infrastructure.

## More examples

### Native Constraint and Native Rewrite

```mlir
pdl.pattern @external_rewrite : benefit(2) {
  %input = pdl.operand
  %root = pdl.operation "test.erase_me"(%input : !pdl.value)
  pdl.apply_native_constraint "hasOneUse"(%root : !pdl.operation)
  pdl.rewrite %root with "eraseOrReplace"(%input : !pdl.value)
}
```

This pattern delegates both the constraint and the rewrite to externally
registered functions. PDL records the shape and data flow of the pattern; the
consumer supplies the actual native implementation.

## Run a positive and a negative case together

[patterns.mlir](../examples/patterns.mlir) puts the rule in a
nested module called `@patterns` and the function in `@ir`. Those
names are the convention of the upstream **test driver**, not part
of PDL. An LLVM build with the test passes registered can run:

```bash
mlir-opt examples/patterns.mlir --test-pdl-bytecode-pass
```

The relevant part of the printed function is:

```mlir
%c1_i32 = arith.constant 1 : i32
%0 = arith.shli %arg0, %c1_i32 : i32
%1 = arith.addi %arg0, %arg1 : i32
return %0, %1 : i32, i32
```

Looking only for a shift would miss a rule that rewrites **both**
adds. Looking only for a surviving addition would miss a rule that
never fires. Check both, including what the return uses. Then
change just the function's `i32` types to `i64`. Both adds should
survive: now the first passes the identity test but fails the
type test.

Without that test driver you can still inspect the compiled rule:

```bash
mlir-opt examples/double.mlir --convert-pdl-to-pdl-interp
```

This last command optimizes no additions. It produces a program
*for finding and rewriting* them. Follow the equality checks in
[PDLInterp](pdl_interp.md) before changing the rule.

## Common mistakes

PDL values are handles. `!pdl.value` is not the same as the payload value's
actual type. Use `pdl.type` and `pdl.types` handles to constrain payload types.

`pdl.operation` changes meaning by context. In the matcher body, it describes an
existing operation. In a rewrite body, it creates a new operation.

Unbound matcher values are rejected. Matcher-side `pdl.operand`,
`pdl.operands`, `pdl.attribute`, and similar declarations must be connected to a
bindable use.

Inline rewrite operations need inferable result types. If a created operation's
result types cannot be inferred from constants, matched entities, replacement
uses, native rewrite results, or `InferTypeOpInterface`, verification can fail.

Native hook names are just names until registered. A PDL module can parse with
`"myConstraint"` or `"myRewrite"`, but applying the pattern requires a consumer
that knows those names.

`pdl.apply_native_constraint` must have at least one argument, and it cannot
return an operation handle.

`pdl.apply_native_rewrite` must have at least one argument or one result.

`pdl.attribute` inside a `pdl.rewrite` region must have a constant value.

`pdl.range` construction is limited compared with the type system. The
`!pdl.range<T>` type can describe ranges of attributes, operations, values, or
types, but `pdl.range` constructs value/type ranges in rewrite regions.

## Source references

Primary definitions:

- [`mlir/include/mlir/Dialect/PDL/IR/PDLDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/PDL/IR/PDLDialect.td)
- [`mlir/include/mlir/Dialect/PDL/IR/PDLOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/PDL/IR/PDLOps.td)
- [`mlir/include/mlir/Dialect/PDL/IR/PDLTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/PDL/IR/PDLTypes.td)

Implementation:

- [`mlir/lib/Dialect/PDL/IR/PDL.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/PDL/IR/PDL.cpp)
- [`mlir/lib/Dialect/PDL/IR/PDLTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/PDL/IR/PDLTypes.cpp)

Conversion:

- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/include/mlir/Conversion/PDLToPDLInterp/PDLToPDLInterp.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/PDLToPDLInterp/PDLToPDLInterp.h)
- [`mlir/lib/Conversion/PDLToPDLInterp/PDLToPDLInterp.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PDLToPDLInterp/PDLToPDLInterp.cpp)
- [`mlir/lib/Conversion/PDLToPDLInterp/PredicateTree.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PDLToPDLInterp/PredicateTree.cpp)
- [`mlir/lib/Conversion/PDLToPDLInterp/Predicate.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PDLToPDLInterp/Predicate.cpp)
- [`mlir/lib/Conversion/PDLToPDLInterp/RootOrdering.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PDLToPDLInterp/RootOrdering.cpp)

Tests:

- [`mlir/test/Dialect/PDL/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/PDL)
- [`mlir/test/Conversion/PDLToPDLInterp/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/PDLToPDLInterp)
- [`mlir/test/mlir-pdll/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/mlir-pdll)
