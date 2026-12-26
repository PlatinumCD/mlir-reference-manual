# Operation

A screen displays 250 units of brightness. Add 10 and an eight-bit
counter wraps around to 4. For a brightness control we want the opposite
behavior. The display should stay at its maximum of 255. The compiler
needs two pieces of information from the addition, the low eight bits and
whether the mathematical sum exceeded 255.

One MLIR operation can produce both. This makes it a useful first example
of how to read an operation, find its definition and decide when a pass
can replace it.

```mlir
func.func @saturating_add(%x: i8, %y: i8) -> i8 {
  %max = arith.constant 255 : i8
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  %answer = arith.select %carry, %max, %low : i8
  return %answer : i8
}
```

An **operation** is the unit of IR that a compiler can construct, inspect,
move or replace. There are five in this example if we count the function
itself. The body contains a constant, an extended addition, a selection
and a return. The function owns all four through its body. The addition
owns two results. It uses the function arguments without owning them.
These two relationships, containment and data flow, answer different
questions when a pass changes the program.

## Name, summary and description

The name `arith.addui_extended` has a namespace, `arith`, and a mnemonic,
`addui_extended`. Look for that mnemonic in
[ArithOps.td](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L314).
The record is named `Arith_AddUIExtendedOp`. The generated C++ class is
`mlir::arith::AddUIExtendedOp`. All three names point to the same operation
kind. Searching for the printed name alone can miss the source because
TableGen assembles the dialect prefix and mnemonic from separate records.

MLIR calls this way of describing operations **ODS**, the Operation
Definition Specification. TableGen reads the records at compiler build time
and generates code and documentation. At runtime each occurrence of
the addition is an *instance* with particular arguments, results and a
source location. Many instances share one definition.

The ODS `summary` is a short index entry. It tells us to expect a sum and
an overflow bit. The `description` tells us exactly which overflow counts.
For operands of width N, imagine adding them as unsigned numbers with one
extra bit. The low N bits form the first result. The extra bit forms the
second. Work through three cases at N = 8.

| Inputs | Exact sum | Low byte | Carry | Output of the select |
|---|---|---|---|---|
| 12 and 10 | 22 | 22 | 0 | 22 |
| 127 and 1 | 128 | 128 | 0 | 128 |
| 250 and 10 | 260 | 4 | 1 | 255 |

The middle row distinguishes unsigned carry from signed overflow. A
signed eight-bit integer cannot represent positive 128, but this operation
sets no carry. The type `i8` alone cannot settle the question. You need
the operation's semantics. Neither the summary nor the long description
is stored as a string on every addition.

## Operands and the two result positions

The **operands** of the addition are `%x` and `%y`. Each is a use of an
existing SSA value. The **results** are new SSA definitions. Result zero
is `%low` of type `i8`. Result one is `%carry` of type `i1`. Notice how the
select rearranges them. It reads the carry first, then the maximum value,
then the low byte. Position has meaning on both sides of a use.

Open the [arithmetic lookup](../arith.md#operation-index) and
filter for `addui overflow`. The definition calls the two results
`sum` and `overflow`. Our program calls them `%low` and `%carry`.
The first pair names fields in the operation definition; the
second pair names values at one use of the operation. You can
rename `%carry` to `%too_bright` throughout this function without
changing the definition or the generated C++ accessor.

To see this in the underlying representation, run
`mlir-opt brightness.mlir --mlir-print-op-generic` on [the example file](../../examples/brightness.mlir).
Here are the two central lines with descriptive operand names.

```mlir
%pair:2 = "arith.addui_extended"(%x, %y) : (i8, i8) -> (i8, i1)
%answer = "arith.select"(%pair#1, %max, %pair#0) : (i1, i8, i8) -> i8
```

`%pair:2` is a convenient way to name two separate results. `%pair#1`
refers to the second one. There is no tuple extraction operation here.
A pass can follow the uses of one result independently of the other.
That is exactly what the simplification later in this chapter needs.

Other operations choose different arities. A store can have zero results
and still perform an essential write. A call can have as many arguments
and results as its signature requires. In ODS, optional and variadic
operand groups describe how the flat operand list splits into logical
parts. When several groups can vary in size, generated accessors may
consult segment sizes. Using the accessor for a group avoids guessing
where the next group starts.

## Attributes, properties and locations

The constant in this function has no input SSA values. Its payload
is the integer **attribute** `255 : i8`. It produces an SSA value so
other operations can use that constant and a computed byte through the
same operand API. A printer may show this payload as `-1 : i8`. Both
spellings denote exactly eight one-bits. The saturating logic interprets
that bit pattern as the maximum unsigned byte.

With generic printing the constant can appear as follows.

```mlir
%max = "arith.constant"() <{value = -1 : i8}> : () -> i8
```

The part between `<{` and `}>` is the printed representation of the
operation's **properties**. A registered operation may store inherent data
in a generated C++ structure. A field in that structure can itself contain
an attribute, as `value` does here. Separately, a dictionary in braces
can carry discardable, dialect-qualified metadata. Consider a pass
rebuilding a comparison. Losing a tracking annotation can damage profiling.
Losing the predicate changes which inputs compare true. Use the generated
accessors for the semantic fields, and decide separately which additional
metadata the new operation should inherit.

An operation also carries a **location**. It may point to a source
expression or combine several origins. A pass replacing this entire
calculation can preserve the location of the source expression that asked
for saturation. See [Source Location and Source Maps](source-map.md) for
a diagnosis where this choice determines which line a user sees.

## Regions and successors

Suppose computing one alternative required a memory read that is safe
only when the carry is clear. `arith.select` chooses between *already
available* values. Placing a load before that select would execute it even
on the path where the value was unnecessary. We need control over which
operations execute.

```mlir
func.func @lookup_or_max(%x: i8, %y: i8, %table: memref<256xi8>) -> i8 {
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  %answer = scf.if %carry -> (i8) {
    %max = arith.constant 255 : i8
    scf.yield %max : i8
  } else {
    %pos = arith.index_castui %low : i8 to index
    %byte = memref.load %table[%pos] : memref<256xi8>
    scf.yield %byte : i8
  }
  return %answer : i8
}
```

This variant looks up the sum in a table on the clear-carry path. With
a table holding the identity mapping, it produces the original brightness
values. A different table could implement a display correction. The full
256-entry table makes every low byte a valid position. If the table had
only 200 entries, checking the carry would still allow position 220.
We would need a separate bound check.

The `scf.if` operation owns two **regions**. Each contains the work to
perform for one choice. Each `scf.yield` hands an `i8` back to the parent.
The parent makes exactly one result available outside the regions.
The memory read can stay inside the second region even though the
returned value is needed outside.

Lower with `--convert-scf-to-cf` and look for `cf.cond_br`. It names two
**successors**, blocks in the surrounding region. The branch records
which blocks control can reach. Ownership of those blocks stays with the
region. A pass that moves a branch into another region must rebuild its
control-flow edges. A pass that moves an entire `scf.if` must instead
check the availability of values captured by its nested operations.

## Traits, interfaces and effects

The extended addition's definition declares `Commutative`. For this
operation, swapping the inputs preserves both the sum and the carry. A
generic simplifier can use that **trait** to put a constant on a preferred
side. Swapping the data alternatives of the select would change the
answer, so sharing two `i8` inputs is insufficient justification.

An **interface** supplies methods that generic code can call. For example,
a pass interested in memory can query `MemoryEffectOpInterface`. The
extended addition declares `Pure`, combining freedom from memory effects
with permission to speculate. The table load reads memory. Moving it
across a write to the same element can change the byte observed. Moving
it to a path where its address is invalid can also introduce a fault.
Memory effects and permission to execute early answer different questions.
The [Side Effects](side-effects.md) chapter works through that distinction.

## Builders and generated C++ methods

In C++, an `Operation *` exposes generic structure. A typed wrapper
provides the names used by the operation definition. Suppose a pass has
an `OpBuilder` named `builder` with an insertion point before the intended
user, a location `loc` and two available values `x` and `y` of type `i8`.

```cpp
auto add = mlir::arith::AddUIExtendedOp::create(builder, loc, x, y);
mlir::Value low = add.getSum();
mlir::Value carry = add.getOverflow();
mlir::Operation *node = add.getOperation();
```

The **builder** in the ODS record takes the sum type from the left operand
and derives the corresponding boolean shape for the carry. With two
`vector<4xi8>` operands, the intended results are `vector<4xi8>` and
`vector<4xi1>`. Each lane gets its own carry. A single scalar flag would
lose which lanes to clamp.

`getSum()` and `getOverflow()` are generated from the named results.
`node->getResult(1)` reaches the same carry through the generic API.
The wrapper holds a reference to the underlying operation. Erasing that
operation invalidates the wrapper and handles to its results.

ODS also permits **extra C++ methods**. In this example
`extraClassDeclaration` declares `getIterationShapeToUnroll()`. Its
[implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L563)
returns the vector shape for a vector sum and no shape for a scalar.
A user of the vector unrolling interface can ask the question without
writing a separate test for every arithmetic operation. That method
computes an answer on demand. It contributes no new operand or stored
attribute to the printed addition.

The [picture lab](dialect.md#build-the-picture-dialect) puts
generated and handwritten methods next to each other in a much
smaller record. `getLimitAttr()` is generated from the field
named `limit`. `getSignedLimit()` is an extra method that reads
the signed integer from that attribute. You can put a breakpoint
in the latter without changing any MLIR syntax.

## Verifier, parser and printer

The **parser** reads the spelling and resolves names such as `%x`.
The **assembly format** explains how a compact spelling maps to fields.
The addition prints two operands and two result types. Its type
relationship allows the parser to recover the operand types from the sum.
The **printer** performs the other direction and may choose fresh names.

Try changing the sum type in the example to `i16` while leaving the
arguments as `i8`. The custom parser now expects `%x` to be an `i16`
and reports the conflict with its declaration. To isolate a different
error, keep the operands explicit in generic form and request an
inconsistent sum type.

```text
%pair:2 = "arith.addui_extended"(%x, %y) : (i8, i8) -> (i16, i1)
```

The text describes a possible operation layout. The operation's
**verifier** rejects the unequal input and sum types. ODS generates
checks from constraints such as `AllTypesMatch`. More complicated
operations can define custom verification methods for relationships
that depend on several fields or the contents of a region.
Builders make common cases convenient, but a transformation can still
supply inconsistent operands. Run verification close to the edit.

## Folder and canonicalization patterns

Change the right operand to a constant zero of type `i8`. For every
defined byte `x`, the sum is `x` and the unsigned carry is false.
The [folder](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L576)
can report both replacements, one existing value and one constant
attribute. The surrounding infrastructure can materialize a constant
operation when a user needs an SSA value. It can then simplify the
select. No new arithmetic expression is needed.

Now leave both inputs unknown but return only the low byte.

```mlir
func.func @wrapping_add(%x: i8, %y: i8) -> i8 {
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  return %low : i8
}
```

Run `mlir-opt --canonicalize` on this version. The result contains
`arith.addi`. The inputs still vary, so there is no constant answer.
A [canonicalization pattern](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.td#L148)
checks that the carry has no uses and builds the cheaper expression for
the low bits. The original brightness function fails that match because
the carry controls its select. Try the 250-plus-10 case again to see the
mistake an unconditional replacement would introduce.

Return to the [arithmetic lookup](../arith.md#operation-index).
Search for `addui fold` and inspect `Arith_AddUIExtendedOp`. The
two custom hooks, `fold` and `getCanonicalizationPatterns`, explain
why one pass could perform both experiments. The first can replace
a sum with an existing operand. The second registers a pattern that
can build a different operation. Neither field says the rewrite
will succeed on every input. For that you had to check the right
operand in one experiment and the uses of the carry in the other.

## Follow both results through lowering

In this example, `mlir-opt brightness.mlir --convert-to-llvm`
turns the extended add into an LLVM intrinsic returning a single structure.
Two `llvm.extractvalue` operations recover fields 0 and 1. The select still
uses field 1 to choose between 255 and field 0. Counting results by eye
can be misleading across a conversion. Tracking each result to its
consumer shows whether the information survived.

This is a way to approach any unfamiliar operation. Find the definition,
trace one example through its results, and change one assumption to see
what verification or simplification depends on it. Continue with
[Dialect](dialect.md) for registration, [Value](value.md) for use lists,
or the [ODS reference](https://mlir.llvm.org/docs/DefiningDialects/Operations/)
for the full set of declaration fields.
