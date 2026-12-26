# `irdl` Dialect

Your image editor emits an operation called `photo.brighten`.
The input pixel is `f32`. A change to the importer accidentally
declares its result to be `f64`. The operation's user expects
`f64` too, so every SSA use agrees with its definition. How can
the compiler know that the operation **itself** breaks a rule?

You could rebuild the tool with a new C++ dialect. For a prototype
you can also give it a second MLIR file that describes the rules
of the first. IRDL is the **IR Definition Language**. Its operations
describe the allowed structure of *other* operations, types and
attributes. The definition and the program both use MLIR syntax,
but only one of the two files describes pixels.

## Write the contract before writing a pass

Suppose a pixel and an adjustment are two floating-point scalars.
The format permits either single or double precision. All arguments
and the result of **one** instruction must use the same precision.
Here is [photo.mlir](../examples/photo.mlir):

```mlir
irdl.dialect @photo {
  irdl.operation @brighten {
    %small = irdl.is f32
    %large = irdl.is f64
    %channel = irdl.any_of(%small, %large)
    irdl.operands(pixel: %channel, delta: %channel)
    irdl.results(output: %channel)
  }
}
```

The symbol names supply the two parts of `photo.brighten`. The
`irdl.is` operations stand for exact type constraints. Think of
`%channel` as one blank on a form. The verifier can fill it with
either permitted type. Once filled for this instruction, it must
agree everywhere it is referenced. A new instruction gets a fresh
form. This lets one function use both single- and double-precision
operations without allowing mixed precision within an operation.

Compare the contract with [adjust.mlir](../examples/adjust.mlir),
written in [generic assembly](terminology/custom-assembly-syntax.md)
because we supplied no custom parser:

```text
func.func @adjust(%x: f32, %d: f32) -> f32 {
  %y = "photo.brighten"(%x, %d) : (f32, f32) -> f32
  return %y : f32
}
```

```bash
mlir-opt --irdl-file=examples/photo.mlir examples/adjust.mlir
```

A round trip here means “well formed under this definition.” It
doesn't mean any implementation knows how to brighten a pixel.
Should a channel at 0.9 plus a delta of 0.2 saturate at 1.0 or
return 1.1? Both answers have the right type. The operation author
must document the numerical rule, and a lowering or interpreter
must implement it. Even permission to remove an unused instruction
requires knowing what effects it may have.

## Take just one rule away

In a scratch copy of `adjust.mlir`, change the function's result
type, the operation's result type and the type on `return` to `f64`.
Keep the inputs at `f32`. This is an important experimental
control: changing just the type on `return` creates an ordinary
SSA type error that would hide the question we want to ask.

```bash
mlir-opt --allow-unregistered-dialect mixed.mlir
mlir-opt --irdl-file=examples/photo.mlir mixed.mlir
```

The first command can round-trip an opaque operation with this
signature. The second reports `expected 'f32' but got 'f64'` at
the operation. Allowing unknown dialects is useful for transporting
generic IR, but it can mask an importer bug. In a test intended
to catch such bugs, load the contract.

Now change **all** channel types to `i32`. Equality alone is
satisfied, yet neither branch of `any_of` accepts that type. You
have separately tested membership in an allowed set and agreement
between positions. Many real verifiers need both.

## Core concepts

### IRDL Definitions are MLIR Operations

An IRDL dialect definition is written with ordinary MLIR operations:

```mlir
irdl.dialect @cmath {
  irdl.type @complex {
    %f32 = irdl.is f32
    %f64 = irdl.is f64
    %elem = irdl.any_of(%f32, %f64)
    irdl.parameters(elem: %elem)
  }

  irdl.operation @mul {
    %f32 = irdl.is f32
    %f64 = irdl.is f64
    %elem = irdl.any_of(%f32, %f64)
    %complex = irdl.parametric @cmath::@complex<%elem>
    irdl.operands(lhs: %complex, rhs: %complex)
    irdl.results(res: %complex)
  }
}
```

This defines a dialect named `cmath`, a type named `complex`, and an operation
named `mul`.

### Constraint Variables

IRDL constraints produce SSA values. Reusing the same constraint value means
the matched attribute or type must be the same within that verification.

Example:

```mlir
%t = irdl.any
irdl.operands(lhs: %t, rhs: %t)
irdl.results(res: %t)
```

This does not merely say that all three positions can be anything. It says that
they must agree on the same thing.

### Types are Wrapped as Attributes

IRDL variables are handles to `mlir::Attribute`. MLIR types are represented
through `TypeAttr`. This simplifies IRDL's internal model: constraints operate
on attributes, and types appear as attributes that wrap a type.

### Runtime Loading

IRDL definitions can be loaded into an MLIR context. `mlir-opt` exposes this
with:

```text
mlir-opt --irdl-file=some-dialect.irdl.mlir input.mlir
```

The IRDL file is parsed, and dialects defined by `irdl.dialect` are registered
dynamically.

### IRDL-to-C++

The C++ exporter supports a subset of IRDL. For example, running
it on `photo.mlir` in this revision stops at the first `irdl.is`
with an unsupported-operation diagnostic. This is a limit of the
exporter, not a failure of dynamic registration. To test a definition
against that subset, use:

```text
mlir-translate --irdl-to-cpp dialect.irdl.mlir
```

This is not a replacement for all hand-written dialect code, but it is an
important path from declarative IRDL definitions to compiled dialect support.

## Operations

::: {.op-index dialect="irdl"}
:::

IRDL defines 17 core operations.

### Definition Operations

| Operation | Purpose |
|---|---|
| `irdl.dialect` | Defines a new dialect and contains type, attribute, and operation definitions. |
| `irdl.type` | Defines a new type in the enclosing `irdl.dialect`. |
| `irdl.attribute` | Defines a new attribute in the enclosing `irdl.dialect`. |
| `irdl.operation` | Defines a new operation in the enclosing `irdl.dialect`. |

### Type and Attribute Shape Operations

| Operation | Purpose |
|---|---|
| `irdl.parameters` | Defines parameters of an `irdl.type` or `irdl.attribute`. |

### Operation Shape Operations

| Operation | Purpose |
|---|---|
| `irdl.operands` | Defines the operands of an `irdl.operation`. |
| `irdl.results` | Defines the results of an `irdl.operation`. |
| `irdl.attributes` | Defines required attributes of an `irdl.operation`. |
| `irdl.region` | Creates a region constraint, including optional entry-block argument and block-count constraints. |
| `irdl.regions` | Attaches named region constraints to an `irdl.operation`. |

### Constraint Operations

| Operation | Purpose |
|---|---|
| `irdl.is` | Matches exactly one concrete attribute or type instance. |
| `irdl.base` | Matches a type or attribute base, either by symbol reference or name. |
| `irdl.parametric` | Matches a type or attribute base plus parameter constraints. |
| `irdl.any` | Matches any type or attribute. |
| `irdl.any_of` | Matches if any operand constraint matches. |
| `irdl.all_of` | Matches only if all operand constraints match. |
| `irdl.c_pred` | Uses a C++ predicate as a constraint. |

### Related Transform Operation

The Transform dialect has an IRDL extension op:

| Operation | Dialect | Purpose |
|---|---|---|
| `transform.irdl.collect_matching` | `transform` | Finds payload operations that match an embedded IRDL operation definition, without registering that dialect. |

`transform.irdl.collect_matching` is not a payload `irdl` operation. It is a
transform op that uses IRDL definitions as matching criteria.

## Types and Attributes

IRDL defines two types:

| Type | Purpose |
|---|---|
| `!irdl.attribute` | A handle to an MLIR attribute; also used for types wrapped as `TypeAttr`. |
| `!irdl.region` | A handle to a region constraint produced by `irdl.region`. |

IRDL also defines variadicity attributes:

| Attribute | Purpose |
|---|---|
| `#irdl.variadicity` | Represents whether an operand/result definition is `single`, `optional`, or `variadic`. |
| `#irdl.variadicity_array` | Array form used by operand/result definitions. |

Most users see variadicity through assembly keywords:

```mlir
irdl.operands(lhs: single %t, extras: variadic %t, maybe: optional %t)
```

## Transformations

Three different consumers use definitions: a loader registers them,
a matcher queries them and a generator produces them from another schema.

### Dynamic Dialect Loading

`irdl::loadDialects` loads `irdl.dialect` definitions from a module into an
MLIR context. This creates dynamic dialect/type/attribute/operation
definitions that can verify later IR.

In `mlir-opt`, this is exposed through:

```text
--irdl-file=<filename>
```

### IRDL Matching in Transform Dialect

`transform.irdl.collect_matching` embeds an IRDL operation definition inside a
transform script and returns handles to payload operations that satisfy it.

Example:

```mlir
%matched = transform.irdl.collect_matching in %root
  : (!transform.any_op) -> !transform.any_op {
  irdl.dialect @test {
    irdl.operation @whatever {
      %i32 = irdl.is i32
      %i64 = irdl.is i64
      %t = irdl.any_of(%i32, %i64)
      irdl.results(res: %t)
    }
  }
}
```

This can match `test.whatever` operations with either `i32` or `i64` results,
without registering the `test` dialect globally.

### TableGen to IRDL

The `tblgen-to-irdl` tool can generate IRDL definitions from TableGen dialect
definitions in supported cases. This is useful when moving between existing
ODS/TableGen dialect definitions and IRDL's self-describing form.

## Conversions and lowering

IRDL is not normally lowered to machine code. Its conversions are about moving
between dialect-definition formats.

Common paths:

```text
IRDL file
  -> mlir-opt --irdl-file
  -> dynamic dialect registration
  -> verification of payload IR
```

```text
IRDL dialect definition
  -> mlir-translate --irdl-to-cpp
  -> C++ dialect/type/op definitions
```

```text
TableGen dialect definition
  -> tblgen-to-irdl
  -> IRDL dialect definition
```

IRDL may also be used as input to analysis tools because verifier constraints
are explicit IR.

## More examples

### A Small Type and Operation Definition

```mlir
irdl.dialect @cmath {
  irdl.type @complex {
    %f32 = irdl.is f32
    %f64 = irdl.is f64
    %elem = irdl.any_of(%f32, %f64)
    irdl.parameters(elem: %elem)
  }

  irdl.operation @norm {
    %any = irdl.any
    %complex = irdl.parametric @cmath::@complex<%any>
    irdl.operands(input: %complex)
    irdl.results(output: %any)
  }
}
```

This defines:

- a `cmath.complex` type parameterized by either `f32` or `f64`;
- a `cmath.norm` operation that consumes a complex value and returns its
  element type.

### Variadic Operands

```mlir
irdl.dialect @example {
  irdl.operation @join {
    %t = irdl.any
    irdl.operands(first: %t, rest: variadic %t)
    irdl.results(out: %t)
  }
}
```

This defines an operation with one required operand and then any number of
additional operands matching the same constraint variable.

### Region Constraints

```mlir
irdl.dialect @example {
  irdl.operation @with_region {
    %i32 = irdl.is i32
    %body = irdl.region(%i32) with size 1
    irdl.regions(body: %body)
  }
}
```

This defines an operation with one region, whose entry block takes one `i32`
argument and whose region has one block.

## Decide where the new rule belongs

Imagine the next version accepts a wider delta than the pixel.
Reusing `%channel` in all three positions is now too strict. If the
delta can independently be either precision, give it a separate
constraint variable, leaving the result tied to the pixel. If only
*widening* is allowed, independence is too weak: it also permits a
narrow delta for a wide pixel. Write the allowed pairs down before
choosing a representation.

| Pixel | Delta | Same precision | Independent | Same or wider delta |
|---|---|---|---|---|
| `f32` | `f32` | yes | yes | yes |
| `f32` | `f64` | no | yes | yes |
| `f64` | `f32` | no | yes | no |
| `f64` | `f64` | yes | yes | yes |

A table like this is a compact verifier test plan. For a product
dialect with elaborate relations, custom assembly, builders, effects
and many optimizations, compare the cost of expressing them here
with [ODS and a custom verifier](terminology/operation.md). A useful
prototype definition does not commit you to keeping all behavior
in a declarative language.

## Common mistakes

- IRDL is meant to be generated and analyzed; it is not optimized for pleasant
  hand-writing.
- Reusing the same constraint SSA value enforces equality of the matched
  attribute/type.
- IRDL variables are attributes; MLIR types are represented through `TypeAttr`.
- `irdl.c_pred` uses C++ predicates, so definitions using it are not fully
  runtime-portable.
- Dynamic dialects are useful, but they do not automatically provide all the
  custom behavior a hand-written dialect might have.
- Multiple optional or variadic operand/result groups may require segment-size
  attributes such as `operandSegmentSizes` or `resultSegmentSizes` on payload
  operations.
- `transform.irdl.collect_matching` currently supports a restricted embedded
  IRDL shape: one dialect with exactly one operation and no IRDL types or
  attributes.

## Source references

Primary dialect files:

- [`mlir/docs/Dialects/IRDL.md`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Dialects/IRDL.md)
- [`mlir/include/mlir/Dialect/IRDL/IR/IRDL.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IR/IRDL.td)
- [`mlir/include/mlir/Dialect/IRDL/IR/IRDLOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IR/IRDLOps.td)
- [`mlir/include/mlir/Dialect/IRDL/IR/IRDLTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IR/IRDLTypes.td)
- [`mlir/include/mlir/Dialect/IRDL/IR/IRDLAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IR/IRDLAttributes.td)
- [`mlir/include/mlir/Dialect/IRDL/IR/IRDLInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IR/IRDLInterfaces.td)
- [`mlir/lib/Dialect/IRDL/IR/IRDL.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/IRDL/IR/IRDL.cpp)
- [`mlir/lib/Dialect/IRDL/IR/IRDLOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/IRDL/IR/IRDLOps.cpp)

Dynamic loading and verification:

- [`mlir/include/mlir/Dialect/IRDL/IRDLLoading.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IRDLLoading.h)
- [`mlir/lib/Dialect/IRDL/IRDLLoading.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/IRDL/IRDLLoading.cpp)
- [`mlir/include/mlir/Dialect/IRDL/IRDLVerifiers.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IRDLVerifiers.h)
- [`mlir/lib/Dialect/IRDL/IRDLVerifiers.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/IRDL/IRDLVerifiers.cpp)
- [`mlir/include/mlir/Dialect/IRDL/IRDLSymbols.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/IRDL/IRDLSymbols.h)
- [`mlir/lib/Dialect/IRDL/IRDLSymbols.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/IRDL/IRDLSymbols.cpp)
- [`mlir/lib/Tools/mlir-opt/MlirOptMain.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Tools/mlir-opt/MlirOptMain.cpp)

Transform extension:

- [`mlir/include/mlir/Dialect/Transform/IRDLExtension/IRDLExtensionOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Transform/IRDLExtension/IRDLExtensionOps.td)
- [`mlir/lib/Dialect/Transform/IRDLExtension/IRDLExtensionOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Transform/IRDLExtension/IRDLExtensionOps.cpp)

Translation:

- [`mlir/include/mlir/Target/IRDLToCpp/IRDLToCpp.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/IRDLToCpp/IRDLToCpp.h)
- [`mlir/lib/Target/IRDLToCpp/IRDLToCpp.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/IRDLToCpp/IRDLToCpp.cpp)
- [`mlir/lib/Target/IRDLToCpp/TranslationRegistration.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/IRDLToCpp/TranslationRegistration.cpp)

Tests:

- [`mlir/test/Dialect/IRDL/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/IRDL)
- [`mlir/test/Dialect/Transform/irdl.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Transform/irdl.mlir)
- [`mlir/test/tblgen-to-irdl/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/tblgen-to-irdl)
- [`mlir/test/lib/Dialect/TestIRDLToCpp/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/lib/Dialect/TestIRDLToCpp)
