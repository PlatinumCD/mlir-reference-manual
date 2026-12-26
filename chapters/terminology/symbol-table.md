# Symbol Table

A linker combines two compiler-generated modules. Each contains a
helper called `@step`. One returns its argument unchanged. The other
increments it. A search for the text `@step` finds both definitions
and a call. Which function does the call invoke?

A **symbol table** gives names a scope. Its owning operation, such
as `builtin.module`, defines the boundary in which a simple name can
be looked up. The table is also where a compiler has to coordinate
edits that change the identity of a definition.

## Find the owner before following the name

Here is [tables.mlir](../../examples/tables.mlir). Try evaluating
`@apply` for an input of 8.

```mlir
module {
  func.func private @step(%x: i32) -> i32 {
    return %x : i32
  }
  module @filters {
    func.func private @step(%x: i32) -> i32 {
      %one = arith.constant 1 : i32
      %next = arith.addi %x, %one : i32
      return %next : i32
    }
    func.func @apply(%x: i32) -> i32 {
      %v = func.call @step(%x) : (i32) -> i32
      return %v : i32
    }
  }
}
```

Start at the call, not at the top of the file. Walk outward through
the containing operations until you find the nearest symbol table.
`func.func @apply` defines a symbol but does not introduce a new
symbol table. The nested module `@filters` does. Its own `@step` adds
one, so `@apply` returns 9.

The outer table has entries for `@step` and `@filters`. The inner
table has entries for `@step` and `@apply`. The nested module plays
two roles: it is a named entry in its parent's table and it owns a
different table. Two helpers can share a spelling without colliding
because each owner sees only one of them.

Now change just the *inner definition* to `@next`. Run `mlir-opt`
on that modified input. The call fails verification. Lookup in the
nearest table does not fall back to the outer `@step` when the inner
lookup misses. Making the outer helper public does not fix the
missing local name either.

## A path is different from a simple name

From the outer scope a symbol reference can describe a path such as
`@filters::@apply`. Resolve the root `@filters`, enter its symbol
table, then resolve `@apply` there. Each component before the last
must lead to another table. A private inner definition is not an
external entry point just because you can spell a path to it.

Whether an operation accepts a path is a second question.
`func.call` takes a flat symbol reference. Pasting a nested path
into that field is not a general way to call into another module.
A dialect that supports nested references can accept a more general
`SymbolRefAttr`. A compiler that flattens modules must plan how it
will disambiguate the two helpers and rewrite the callers.

For the common case of resolving a direct call, C++ code can use
the reference stored on the operation.

```cpp
auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
    call, call.getCalleeAttr());
if (!callee)
  return call.emitOpError("cannot resolve the callee as a function");
```

The typed lookup checks that the named operation is a function. A
successful lookup still leaves a signature to check. If many calls
need resolution, a `SymbolTableCollection` can avoid repeatedly
building the same lookup structures. Keep cached tables consistent
when inserting or removing symbols.

## Separate reachability from textual occurrence

Run the unmodified example through symbol dead-code elimination.

```bash
mlir-opt examples/tables.mlir --symbol-dce
```

The outer private `@step` disappears. The inner one remains because
the visible `@apply` refers to it. Searching the entire module for a
matching string would have falsely kept both. Counting SSA users
of each definition would have found neither caller.

A public symbol may have users outside the compiler's current view.
A private symbol limits where references may come from. Nested
visibility allows access across a nesting boundary under the visibility
conditions of the enclosing symbols. These properties give the
optimizer a basis for deciding which uses it can hope to see.

There is also a difference between *no uses* and *unknown uses*.
`SymbolTable::getSymbolUses` can return `std::nullopt` if it
encounters operations that might introduce an unknown symbol table.
The scan respects nested tables. An empty returned range is evidence
about the scanned scope; an absent range means the scan could not
establish that evidence.

## Rename the right helper

Suppose `filters` is the inner `ModuleOp` from our example. This
helper renames its local private symbol and updates its uses.

```cpp
LogicalResult renameStep(ModuleOp filters) {
  SymbolTable table(filters);
  auto step = table.lookup<func::FuncOp>("step");
  if (!step || !step.isPrivate())
    return filters.emitError("expected a private step function");
  if (table.lookup("advance"))
    return filters.emitError("advance already exists");
  if (failed(table.rename(step, "advance")))
    return filters.emitError("could not update all step references");
  return success();
}
```

The collision check is essential. The
[implementation of rename](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/IR/SymbolTable.cpp)
expects a free destination name. Changing just `sym_name` would also
leave old references and possibly stale table entries. For automatic
name generation, an insertion may choose a unique spelling on
collision. Use the returned name when building new references.

Do this work in a pass that owns the relevant module. A function pass
running on `@apply` cannot freely edit its sibling `@step` while other
functions may be processed in parallel. The [pass pipeline](pass-pipeline.md)
is where we choose that scope. [Symbol](symbol.md) contrasts a direct
reference with a callable SSA value, and the
[symbol table API](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/SymbolTable.h)
documents lookup, use enumeration and mutation.
