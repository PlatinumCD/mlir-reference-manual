# Attribute

A frontend emits a bounds check for an array. Both the index and the
length arrive as 32-bit integers. A reviewer changes three letters,
`ult` to `slt`. The program still parses, the types match and the number
of instructions stays the same. A negative index can now pass the test.

```mlir
func.func @in_range(%x: i32, %limit: i32) -> i1 {
  %ok = arith.cmpi ult, %x, %limit : i32
  return %ok : i1
}
```

Assume `%limit` is a length in the range 0 through 2,147,483,647.
The arguments can vary on each call. The comparison predicate `ult` is
fixed for this particular operation. It is an **attribute**, a piece of
structured data available to the compiler as it reads the operation.
The difference between a predicate and an operand is important enough
to work through before looking at storage or syntax.

## An experiment with a one-word edit

For a length of eight, both versions reject eight and accept seven.
They disagree on the bit pattern `0xffffffff`.

| Bits interpreted as signed | Same bits interpreted as unsigned | `slt` against 8 | `ult` against 8 |
|---|---|---|---|
| -1 | 4,294,967,295 | true | false |
| 0 | 0 | true | true |
| 7 | 7 | true | true |
| 8 | 8 | false | false |

Under our stated length assumption, the unsigned comparison rejects
negative signed indices and indices at or beyond the length in one test.
With `slt` a separate nonnegative test is needed. If a caller can supply
a negative length, revisit the assumption first. One predicate cannot
validate an arbitrary input contract.

A transformation that clones a comparison and substitutes its operands
must preserve or deliberately recompute that predicate. Even swapping
the operands requires care. The equivalent of `x ult limit` is
`limit ugt x`. Keeping `ult` after the swap would reverse the relation.

## Where the predicate lives

Use `mlir-opt bounds.mlir --mlir-print-op-generic` with the original
function. In the build used here the middle line, with names restored,
looks like this.

```mlir
%ok = "arith.cmpi"(%x, %limit) <{predicate = 6 : i64}> : (i32, i32) -> i1
```

The operand list has two entries. The property block contains the
predicate. The trailing function-like type describes what comes in and
what goes out. The `i64` beside the encoded predicate describes the
representation of an enumeration. It does not widen either input.

In C++, a typed operation exposes both the attribute and its interpreted
value. Given an `mlir::arith::CmpIOp cmp`, a pass can write the following.

```cpp
auto attr = cmp.getPredicateAttr();
auto predicate = cmp.getPredicate();
bool isUpperBound = predicate == mlir::arith::CmpIPredicate::ult;
```

Use the enumeration to dispatch on a predicate. A hard-coded comparison
with the number 6 would couple the pass to an encoding and obscure its
intent. Even this example's boolean says only that the relation has the
right orientation. You still have to prove which operand denotes an index
and which denotes a length.

## Attributes, properties and dictionaries

Three related terms describe different aspects of the representation.

An **attribute** such as `IntegerAttr`, `StringAttr` or `TypeAttr` is a
handle to data owned by an MLIR context. Ordinary builtin attributes are
immutable and uniqued. A pass that wants a different number obtains
another attribute and updates the operation's field. Other operations
sharing the old number keep it.

An **inherent** field belongs to the operation's definition. A comparison
needs its predicate, and a constant needs its payload. Operations using
**properties** store inherent attributes and potentially other fields
in per-operation storage. Generic assembly can serialize this storage as
an attribute inside `<...>`. The in-memory structure can be more specific
than a dictionary. A property may hold an attribute, so the terms are
compatible.

A **discardable attribute** has its meaning defined outside the operation
it annotates. In generic syntax a dialect-qualified annotation can appear
in a separate `{...}` dictionary. For example, a profiling tool might
attach a source identifier to a comparison. Losing that identifier can
break the profile even if the comparison still computes the same bit.
Consult the owning dialect's rules when cloning or replacing operations.
The [language reference](https://mlir.llvm.org/docs/LangRef/#attributes)
explains how the two kinds of attributes appear with and without properties.

### See a property beside an annotation

In a scratch copy of the [picture program](../../examples/picture/clip.mlir),
add an annotation to the second clip in `@two_outputs`:

```mlir
%preview = picture.clip %full to 100 {picture.label = "preview"} : i32
```

Use [`picture-opt`](dialect.md#build-the-picture-dialect) with
`--mlir-print-op-generic`. With names restored, the line reads:

```mlir
%preview = "picture.clip"(%full) <{limit = 100 : i32}>
    {picture.label = "preview"} : (i32) -> i32
```

The first dictionary encodes the properties of this operation.
The second contains a discardable attribute. Try an input of 200.
Changing `limit` from 100 to 120 changes the answer. Changing
the label to `"thumbnail"` does not. An analysis or visualization
tool might still care about the label. A rewrite that creates
a replacement operation needs a policy for such metadata: the
new operation will not automatically inherit every annotation
on the one it replaces.

## When a constant is both data and a value

Suppose every call uses the same length. Move eight into the function.

```mlir
func.func @in_eight(%x: i32) -> i1 {
  %limit = arith.constant 8 : i32
  %ok = arith.cmpi ult, %x, %limit : i32
  return %ok : i1
}
```

The payload `8 : i32` is an integer attribute of `arith.constant`.
`%limit` is its SSA result. The constant has no input values. It gives
the comparison an ordinary operand, which lets the same comparison
operation accept a dynamic length in the first program and a fixed length
in the second. A folder may recover the payload by inspecting the
definition. If both inputs become known, it can evaluate the comparison
at compile time.

Now imagine that the caller must choose between signed and unsigned
comparison on every call. A fixed predicate cannot directly encode a
runtime decision. One implementation computes the two candidate predicates
and uses an `i1` argument to select the answer. Another places the
comparisons in separate regions. Choosing between these depends on how
expensive or safe each candidate is to compute.

## Arrays, dense data and references

The shape of an attribute often tells you how to traverse it.

```mlir
func.func @kernel() -> tensor<2x3xi32> {
  %weights = arith.constant dense<[[1, 0, -1], [2, 0, -2]]> : tensor<2x3xi32>
  return %weights : tensor<2x3xi32>
}
```

`DenseElementsAttr` records a shaped collection with element type and
shape. Reading position [1, 2] gives -2. A splat such as `dense<0>` of
this same type represents six zeros compactly. A pass that expands a
splat into a list proportional to a model's weight count can turn a
cheap check into a large allocation. Test for the splat form first if
all you need is its repeated value.

An `ArrayAttr` holds individual attributes and can describe a heterogeneous
list. A `DictionaryAttr` associates names with attributes. A `TypeAttr`
carries a type as data, for example the signature of a function.
A `SymbolRefAttr` records a path to a named operation. It has no SSA
use list of its own, yet a renaming pass must still find and update
those references. [Symbol Table](symbol-table.md) covers that separate
lookup mechanism.

When choosing a representation, ask when the fact becomes known and
who needs to change it. A runtime length flows through a value. A fixed
comparison policy belongs to the operation. A reusable type constraint
belongs in the type system or an operation's verification rules.
The [builtin attribute definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/BuiltinAttributes.td)
and [Arith comparison definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L1938)
show both the storage choices and the generated accessors behind these examples.
