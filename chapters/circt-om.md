# CIRCT `om` Dialect

A firmware engineer asks how much memory is available on a board.
You could point to a spreadsheet saying “1 KiB.” But the hardware
generator divides the memory into rows and allows the row count to
change. Who remembers to update the spreadsheet the next time
someone halves the depth?

CIRCT's **Object Model** (`om`) lets a generator expose named,
typed facts about a design. A class can derive capacity from the
same parameters the generator uses for the memory. Tools can ask
for the `bytes` field instead of recognizing a particular pattern of
registers or parsing generated Verilog. The class describes the
memory. Instantiating it does not add a second RAM to the circuit.

## Compute a fact and check an agreement

In [capacity.mlir](../examples/circt/capacity.mlir) each row contains
four **bytes**, not four bits. The board's address map reserves
1,024 bytes. We deliberately keep that independent expectation
separate from the calculation so a mismatch is detectable.

```mlir
om.class private @Memory(%rows: !om.integer, %bytesPerRow: !om.integer)
    -> (bytes: !om.integer) {
  %n = om.integer.mul %rows, %bytesPerRow : !om.integer
  om.class.fields %n : !om.integer
}

om.class @Board() -> (capacity: !om.integer) {
  %rows = om.constant #om.integer<256 : si64> : !om.integer
  %width = om.constant #om.integer<4 : si64> : !om.integer
  %ram = om.object @Memory(%rows, %width)
      : (!om.integer, !om.integer) -> !om.class.type<@Memory>
  %size = om.object.field %ram["bytes"]
      : (!om.class.type<@Memory>) -> !om.integer
  %expected = om.constant #om.integer<1024 : si64> : !om.integer
  %ok = om.prop.eq %size, %expected : !om.integer
  %msg = om.constant "address map expects 1024 bytes" : !om.string
  om.property_assert %ok, %msg : i1
  om.class.fields %size : !om.integer
}
```

Read the two classes from the outside in:

1. `@Board` supplies 256 and 4 as constructor arguments. These are
   metadata values, not wires waiting for a clock.
2. `@Memory` multiplies those arguments. The first operand of
   `om.class.fields` supplies the first declared field, `bytes`.
3. `om.object.field` reads that field from this particular instance.
   `om.prop.eq` compares its value with the address-map expectation.
4. `om.property_assert` checks the agreement. If it succeeds, the
   board exposes the size under its own public name, `capacity`.

## Evaluate the model

```bash
circt-opt examples/circt/capacity.mlir \
  --om-elaborate-object='target-class=Board' --canonicalize --symbol-dce
```

The remaining class is small enough to inspect in full:

```mlir
om.class @Board() -> (capacity: !om.integer) {
  %size = om.constant #om.integer<1024 : si64> : !om.integer
  om.class.fields %size : !om.integer
}
```

Elaboration substitutes the arguments, computes the field and
discharges the true assertion. Cleanup removes unused intermediate
values and the unreferenced private class. Leave off the last two
passes to see why a private class can still be printed even after a
particular construction has been evaluated.

Change the row count to 128. There is still a valid class definition
and the field type still matches. But elaboration computes 512 and
reports `OM property assertion failed: address map expects 1024 bytes`.
That is neither a parse error nor a failed clocked assertion. It is
a **configuration disagreement**. Decide whether the memory or the
address map is wrong before changing the assertion.

There is one limitation to this check: if you independently type 256
here and 128 in the actual circuit generator, this model can pass
while the hardware is wrong. Derive the descriptive fields from the
real parameters, and reserve independent inputs for the specification
you want to check against.

## Operation reference

::: {.op-index dialect="om"}
:::

## Types and attributes

The core types are `!om.class.type`, `!om.ref`, `!om.list`, `!om.sym_ref`, `!om.integer`, `!om.string`, `!om.basepath`, `!om.path`, `!om.frozenbasepath`, `!om.frozenpath`, and `!om.any`.

`!om.class.type<@ClassName>` is the type of an object reference to an OM class. `!om.ref` is a reference to a hardware entity. `!om.list<T>` is a typed list. `!om.integer` is an arbitrary-width integer for property computation. `!om.string` is a property string. `!om.basepath` and `!om.path` are symbolic paths into hardware hierarchy. The frozen path types are used after hierarchy names have been fixed.

The main typed attributes are `#om.ref`, `#om.sym_ref`, `#om.list`, `#om.path`, and `#om.integer`. `#om.ref` wraps a hardware inner reference. `#om.sym_ref` wraps a flat symbol reference. `#om.path` stores a resolved instance path. `#om.integer` stores arbitrary integer values. The target-kind enum has `dont_touch`, `instance`, `member_instance`, `member_reference`, and `reference`, which tell path operations what kind of hardware target they name.

## Classes, Objects, and Fields

`om.class` defines a class in the object model. A class has a symbol name, formal parameters, field names, field types, and a body region. Its block arguments are the formal parameters. The class body computes field values and ends with `om.class.fields`, the terminator that returns the public field values.

`om.class.extern` declares an external class. It is used when one OM module references a class whose definition is expected to come from another module. This is important for separate compilation and linking of object-model fragments.

`om.object` instantiates a class with actual parameters and returns a value of the corresponding `!om.class.type`. `om.object.field` reads a named field from an object. Together these two operations are the basic "construct and query" surface of the dialect.

`om.elaborated_object` is an internal form produced by elaboration. Instead of storing constructor parameters, it stores explicit field operands in declared field order. Frontends are not expected to create it directly. It exists so the compiler can inline object construction and fold field accesses.

The implication is that OM classes are closer to typed records with constructors than to software classes with methods. They describe a public data API over a domain model.

## Values and Expressions

`om.constant` materializes typed OM constants. It can hold typed attributes such as OM strings, symbols, integers, references, and lists. The dialect has a constant materializer that produces this op.

`om.list_create` builds a typed list from values of the same type. `om.list_concat` concatenates lists of the same list type. Lists let a model expose repeated objects, paths, constraints, or property values without inventing a domain-specific container for each case.

`om.string.concat` concatenates OM string values. It folds constants and has canonicalization patterns that flatten nested concatenations and simplify string expression trees.

`om.integer.add`, `om.integer.mul`, `om.integer.shl`, and `om.integer.shr` operate on arbitrary-precision `!om.integer` values. `om.integer.and`, `om.integer.or`, and `om.integer.xor` operate on integer values of the same MLIR integer type. For bitwise computation on `!om.integer` use `om.integer.bitand`, `om.integer.bitor` and `om.integer.bitnot`. `om.prop.eq` returns `i1`: it compares strings, integers and booleans by value, and objects by identity.

`om.property_assert` checks that a property condition is true during OM evaluation. If the evaluator or elaboration pass can prove the condition false, evaluation fails with the provided message. This is how a model can state invariants about its parameters or derived fields.

`om.any_cast` casts a concrete value to `!om.any`. In the evaluator it is a no-op wrapper around the underlying value. `om.unknown` represents an unknown value, often used to tie off object connections that are intentionally unspecified or not important for the current model.

### Lists, options and shared registries

Use a list for the ordered banks of a memory. `om.list_length` counts
them and `om.list_contains` tests membership using property equality.
Use `om.option_create` for a field that can be absent, such as a user
label. `om.option_get_or_else` selects a default only when the value
is absent. An empty label can still be a present string. Absence is
also different from a value the evaluator does not yet know.

If several children contribute records to the same collection, a
parent can pass a registry created with `om.registry_create` to each
one. `om.registry_insert` appends by reference. The collection is
unordered and keeps duplicates; do not infer an address order from
the order in which children register themselves.

## Paths into Hardware

Path operations connect the object model to CIRCT hardware hierarchy. `om.basepath_create` extends a base path with a hardware instance identified by a symbol. `om.path_create` creates a path from a base path to a target, using a target kind such as reference or instance. `om.path_empty` creates an empty path.

These symbolic path operations are useful while the hardware hierarchy can still change. A model can refer to a `hw.hierpath` or inner reference without baking in final Verilog names.

`om-freeze-paths` converts symbolic paths to frozen paths once hierarchy names are stable. It replaces `om.basepath_create` with `om.frozenbasepath_create`, `om.path_create` with `om.frozenpath_create`, and `om.path_empty` with `om.frozenpath_empty`. It also updates list, object-field, class argument, and class field types from path types to frozen path types. The pass uses the HW instance graph and inner symbol tables to turn symbolic references into final path attributes.

That sequencing matters. Before freeze, paths are robust against hardware renaming. After freeze, paths are hard-coded strings suitable for downstream collateral.

## Transformations

`om-link-modules` links separated OM modules into one module. It flattens nested modules, resolves `om.class.extern` declarations against class definitions, checks that external declarations match definitions, renames private classes when symbol collisions require it, updates `!om.class.type` references and `om.object` class references, and erases external class declarations after resolution.

`om-elaborate-object` performs compile-time evaluation of OM objects. It can elaborate one target class or all public classes. It recursively inlines `om.object` instantiations by cloning class bodies with actual parameters substituted for formal arguments. It then replaces object instantiations with `om.elaborated_object`, folds `om.object.field` into direct field operands, propagates `om.unknown` through pure OM operations, evaluates property assertions, and reports unevaluated operations unless `allow-unevaluated` is enabled.

`strip-om` removes top-level OM operations from a module. It is useful when a later hardware pipeline does not need object-model information, or when OM metadata should be intentionally discarded before export.

The `om-linker` tool builds a pipeline around `om-link-modules` and, by default, runs `om-elaborate-object` over all public classes with unevaluated operations allowed. It is a practical tool for combining object-model fragments from multiple files.

## Reductions and Canonicalization

OM has constant folding and canonicalization for value expressions. Integer operations fold when operands are known. `om.string.concat` folds and flattens nested string concatenations. `om.constant` folds to its attribute value. `om.prop.eq` folds equality when both sides are known. The verifier checks class signatures, field declarations, object-field symbol uses, elaborated object symbol uses, attributes, paths, and integer attributes.

The dialect also registers reducer patterns for `circt-reduce`. These are not normal optimization passes, but they are transformations used to shrink failing OM test cases. The named reduction patterns include `om-object-to-unknown`, `om-list-element-pruner`, `om-class-field-pruner`, `om-class-parameter-pruner`, `om-unused-class-remover`, `om-anycast-of-unknown-simplifier`, and `om-op-to-unknown`.

These reducer patterns show what the dialect considers structurally removable during debugging: unused classes, unused fields, unused parameters, list elements, and object values that can become unknown without losing the interesting failure.

## Choose what equality should mean

Two RAMs can both have `bytes = 1024` and still be distinct
components. Compare the fields to decide whether the capacities
match. Compare the two object references with `om.prop.eq` to ask
whether they refer to the *same object*. Even a cast to `!om.any`
preserves this identity. That difference matters for checking
whether two paths name the same resource.

When a consumer depends on hardware names, keep symbolic paths
until the naming passes have finished. Export or evaluate the model
before `strip-om`. Discarding the model may leave all observable
hardware behavior intact while removing the only structured way
another tool had to find a particular component.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/OM/OM.td)
- [Evaluation, identity, options and registries](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/OM/elaborate-object.mlir)
- [Property assertions that fail](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/OM/elaborate-object-errors.mlir)
- [Resolving hierarchy names](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/OM/freeze-paths.mlir)
- [Value and reference semantics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/OM/OMOps.td)
