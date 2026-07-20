# Symbol

A symbol is a named operation that can be referenced by symbol reference
attributes. Symbols are how MLIR refers to functions, globals, hardware
modules, executables, and other named objects without using SSA values.

The intuitive model is: **a symbol is a named declaration in a symbol table**.

## Supporting Concepts

```text
Symbol
├── Symbol Name
├── Symbol Table
├── Visibility
├── Symbol Reference Attribute
├── Nested Symbol References
├── Users
├── Renaming
├── Lookup
└── Verification
```

## Symbol Name

A symbol operation has a name, often stored in an attribute such as `sym_name`.
For functions, this is the name after `@`:

```mlir
func.func @main() {
  return
}
```

`@main` is a symbol name.

## Symbol Table

A symbol table owns a namespace of symbols. `builtin.module` commonly owns a
symbol table. Some dialect operations also own symbol tables.

Symbol lookup searches the appropriate symbol table, not arbitrary SSA values.

## Visibility

Visibility controls symbol accessibility. Common visibility values are public,
private, and nested. A private symbol is only visible inside the current symbol
table. Public symbols may form part of an ABI or external interface.

Visibility helps optimization. A private function with no uses may be removed.
A public function may need to be preserved even if no local call references it.

## Symbol Reference Attribute

A symbol reference attribute points to a symbol by name:

```mlir
func.call @target() : () -> ()
```

The callee is not an SSA operand. It is a symbol reference. That means a call
can refer to a function symbol even though the function is not a value flowing
through dataflow.

## Nested Symbol References

Nested symbols are useful when a symbol inside another symbol table must be
referenced. This appears in dialects with nested modules, executables, hardware
hierarchies, or target containers.

## Users And Renaming

Symbol users are operations or attributes that reference the symbol. Renaming a
symbol requires updating its references. MLIR has symbol utilities to do this
safely.

Deleting a symbol also requires checking uses. Removing a referenced symbol
leaves invalid IR.

## Lookup

Symbol lookup follows symbol table rules. It is different from SSA dominance.
An operation can reference a symbol that appears later in the module because
symbols are looked up by name in a symbol table.

## Verification

Symbol verification checks that referenced symbols exist and that symbol names
are unique where required. Some operations verify the type or kind of the
referenced symbol.

## Example

```mlir
module {
  func.func private @square(%x: i32) -> i32 {
    %0 = arith.muli %x, %x : i32
    return %0 : i32
  }

  func.func @main(%arg0: i32) -> i32 {
    %1 = func.call @square(%arg0) : (i32) -> i32
    return %1 : i32
  }
}
```

`@square` is a private symbol. `func.call @square` references it.

## Common Mistakes

Do not confuse a symbol reference with an SSA value. A function symbol is not
passed as a normal operand in a direct call. Do not rename symbols with string
editing unless you also update all symbol references.

## Related Concepts

Symbols connect to [Module](module.md), [Symbol Table](symbol-table.md),
[Function](function.md), [Attribute](attribute.md), and
[Verification](verification.md).
