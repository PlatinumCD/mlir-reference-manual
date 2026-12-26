# Type Conversion

An array loop advances from position 100 by a step of 4. Everyone
agrees the next position is 104. Now compile one half of the loop
assuming a position occupies 32 bits and the other half assuming 64.
How many bits does the caller pass? Where does the callee read them?
What happens at position 4,294,967,296?

A **type conversion** chooses how a source value will be represented
in a destination. That choice must reach every place that produces,
transports or consumes the value. We can see all three problems in
a function with just one arithmetic operation.

## Convert the middle first

Start with [advance.mlir](../../examples/advance.mlir).

```mlir
func.func @advance(%base: index, %step: index) -> index {
  %next = index.add %base, %step
  return %next : index
}
```

The [index type](../index-dialect.md) lets us postpone the choice of
a machine width. The `index.add` operation adds indices. The result
leaves the function as another index. Try lowering only the arithmetic
for a target where we have chosen a 32-bit index.

```bash
mlir-opt examples/advance.mlir --convert-index-to-llvm='index-bitwidth=32'
```

With names restored, the result is:

```mlir
func.func @advance(%base: index, %step: index) -> index {
  %s = builtin.unrealized_conversion_cast %step : index to i32
  %b = builtin.unrealized_conversion_cast %base : index to i32
  %n = llvm.add %b, %s : i32
  %out = builtin.unrealized_conversion_cast %n : i32 to index
  return %out : index
}
```

Count the crossings. There are two arrows into the changed part,
one for each argument, and one arrow out to the unchanged return.
The three casts mark exactly those crossings. They let this intermediate
program remain well typed. They do **not** specify how a machine should
convert an arbitrary input, check its range or discard high bits.

## Agree on a representation across the boundary

Convert the function with the same choice, then reconcile the temporary
casts.

```bash
mlir-opt examples/advance.mlir \
  --convert-index-to-llvm='index-bitwidth=32' \
  --convert-func-to-llvm='index-bitwidth=32' \
  --reconcile-unrealized-casts
```

```mlir
llvm.func @advance(%base: i32, %step: i32) -> i32 {
  %next = llvm.add %base, %step : i32
  llvm.return %next : i32
}
```

An argument that is already `i32` can now reach an `i32` addition
directly. The intermediate trip from `i32` to `index` and back to
`i32` has no work left to do. The result has a matching path to the
return. **Reconciliation** can remove such redundant paths through
unrealized casts.

Now change *only* the function pass to `index-bitwidth=64`. Inspect
the result before running the final translation.

```bash
mlir-opt examples/advance.mlir \
  --convert-index-to-llvm='index-bitwidth=32' \
  --convert-func-to-llvm='index-bitwidth=64' \
  --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir
```

This deliberately fails. At the input to the addition the path is
`i64 → index → i32`. The types at the ends differ. Translation
reports a failure for `builtin.unrealized_conversion_cast`. Running
reconciliation again cannot decide what to do with the high bits.
Fix the inconsistent target settings. If a real narrowing is
intentional, the source semantics must justify the range restriction
or specify an explicit truncation and any required checks.

## How a type converter encodes a decision

A `TypeConverter` has callbacks for mapping types. Here is the core
of a teaching policy, independent of the real LLVM converter.

```cpp
TypeConverter converter;
converter.addConversion([](Type type) { return type; });
converter.addConversion([](IndexType type) -> Type {
  return IntegerType::get(type.getContext(), 32);
});
```

The most recently added conversion is tried first. An index reaches
the specific rule. An ordinary `f32` falls through to the identity
rule. Registering the catch-all last would quietly leave the index
unchanged. An identity fallback also claims that *every* other type
can survive. For a restrictive target, keep that promise narrow.

The callback chooses a type. It has not added a single operation to
the program. Patterns must still rewrite `index.add`, the function
signature and the return. In an `OpConversionPattern` the original
operation describes the source semantics and the **adaptor** supplies
remapped operands. Building the new `llvm.add` from the old `index`
operands would ignore the work already done for its inputs.

When a user and producer still disagree, a **materialization** can
build IR to bridge the difference. A target materialization supplies
the representation a converted pattern needs. A source materialization
supplies the old representation for a surviving source user. In the
first output the two argument casts point toward the target; the return
cast points back to the source. A materialization may need a real
computation, for example packing multiple fields. The temporary casts
in our experiment are a way to defer the problem, not a universal
implementation of that computation.

## Some values need more than one slot

Suppose a source language has a slice represented at the destination
by a pointer and a length. Consider a function taking a slice and a
boolean. Its first input becomes two inputs. Its second input now
occupies position two, counting from zero. A simple loop that replaces
each type at the same position loses that information.

`TypeConverter::SignatureConversion` records how original argument
positions map to new positions and types. A conversion can map one
value to several, or even to none when every use can be eliminated.
For a block with incoming branches, update each predecessor's branch
operands. For a function, account for its type, entry block, returns,
all calls and declarations, and any external calling convention.
Inspect a loop backedge as carefully as the first trip into the loop.

This is also why checking only result types misses real bugs. A
function operation can have no SSA results at all and still advertise
an obsolete signature in its type attribute. Make that signature
part of the [legality check](legality.md).

For the callback forms and argument mappings see
[TypeConverter](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Transforms/DialectConversion.h).
The [upstream conversion guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/DialectConversion.md)
explains when the adaptor can contain temporary materializations.
