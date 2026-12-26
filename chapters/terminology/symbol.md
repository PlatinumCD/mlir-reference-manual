# Symbol

A function may call a helper defined a hundred lines later. The same
function cannot use a number that is first computed a hundred instructions
later in its own straight-line body. Why can the compiler resolve the
first reference?

The two references identify different things. `@inc` identifies a
named operation in a symbol table. `%x` identifies a value available
where a computation needs it. The compiler can look up a definition by
name before the program runs. It cannot make a later computation
available to an earlier instruction simply by giving it a name.

## Read a direct call twice

Consider this module. Read the call once for the function it names and
again for the data it passes.

```mlir
module {
  func.func @run(%x: i32) -> i32 {
    %v = func.call @inc(%x) : (i32) -> i32
    return %v : i32
  }
  func.func private @inc(%n: i32) -> i32 {
    %one = arith.constant 1 : i32
    %next = arith.addi %n, %one : i32
    return %next : i32
  }
}
```

For input 6, `%x` supplies the number 6 to the callee's entry argument
`%n`. Its return supplies 7 to the call result `%v`. The name `@inc`
does not participate in the integer arithmetic. It tells the compiler
where to find the contract for this call.

The generic form makes the separation visible.

```mlir
%v = "func.call"(%x) <{callee = @inc}> : (i32) -> i32
```

There is exactly one SSA operand. The `callee` field contains a
`FlatSymbolRefAttr`. The function being referenced has a `sym_name`
containing the string `"inc"`. The printed `@` identifies symbol syntax.
A C++ lookup by name uses `"inc"` without that punctuation.

A function definition does not produce a result for all its callers to
share. That would give the definition SSA use-list and dominance
relationships with operations in other isolated functions. Symbol
references let the compiler keep local SSA reasoning separate from
program-wide name resolution. Forward references and recursion follow
naturally from this design.

## From a name to a value

What if the program needs to decide *which* function to call at
runtime? It can materialize a function-typed value for each candidate
and select one with an ordinary SSA operation.

```mlir
module {
  func.func private @inc(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %next = arith.addi %x, %one : i32
    return %next : i32
  }
  func.func private @keep(%x: i32) -> i32 {
    return %x : i32
  }
  func.func @dispatch(%take: i1, %x: i32) -> i32 {
    %a = func.constant @inc : (i32) -> i32
    %b = func.constant @keep : (i32) -> i32
    %fn = arith.select %take, %a, %b : (i32) -> i32
    %v = func.call_indirect %fn(%x) : (i32) -> i32
    return %v : i32
  }
}
```

Trace the three different kinds of names in the body. `@inc` and
`@keep` are symbols. `%a` and `%b` are SSA values representing callable
functions of type `(i32) -> i32`. `%fn` is the selected callable. With
`true, 41` the indirect call returns 42. With `false, 41` it returns
41. The constant operations obtain references to functions. Neither
function body executes until the call.

The two candidate signatures have to agree for the select and call.
If `@keep` accepted an `i64`, changing just its printed type at
`func.constant` would lie about the referenced function. A wrapper
would have to specify how to widen the input and what to do with the
result.

### An optimization you can predict

Change the indirect call to use `%a` directly. Run
`mlir-opt dispatch.mlir --canonicalize --symbol-dce`. With the selected
value bypassed, the call's callee comes straight from a function
constant. In this build it becomes a direct call to `@inc`. The unused
select and constants disappear, and the private helper `@keep` becomes
unreachable.

Run the same passes on the original version. Both function constants
are still needed. A pass that counted only direct calls to `@keep`
would find zero even though the false path still depends on it.
To determine whether a symbol is live, look for symbolic references,
including ones inside attributes, and account for possible outside
users.

## Visibility records who might refer to a symbol

**Public** is the default for a definition. A client outside the
visible IR may refer to that name. You cannot prove it is dead just
because no local operation uses it.

**Private** restricts references to the owning symbol table's scope.
The functions `@inc` and `@keep` can be used by `@dispatch` in the same
module. A caller outside the module cannot depend on either private
name. The compiler can use that fact when deciding whether removal or
specialization is safe.

**Nested** allows a symbol to be referenced from outside its immediate
table while keeping all uses within the visible IR. The path of enclosing
symbol tables must make the symbol reachable. A nested reference such
as `@device::@kernel` first resolves `@device` and then looks for
`@kernel` inside it. An operation such as `func.call` that requires a
flat reference cannot take an arbitrary nested path. Check the actual
reference type accepted by the consuming operation.

Visibility and implementation are separate axes. A declaration such as
`func.func private @read_sensor() -> i32` advertises a callable interface
whose implementation is supplied elsewhere. The `private` here restricts
uses of the declaration in this IR. It does not guarantee that the
eventual runtime implementation lives inside this file.

## A rename that breaks a different line

Rename just the definition of `@inc` to `@step` in the dispatch example.
The diagnostic points at `func.constant @inc`. The caller still contains
a symbol reference to the old name. A search limited to `func.call`
would miss it, and replacing every matching string could also alter
unrelated names in nested modules.

The [Symbol Table](symbol-table.md) chapter shows a scoped rename.
[Function](function.md) follows the other half of the call, its type
and argument mapping. For the underlying rules and the exact operations,
see [Symbols and Symbol Tables](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/SymbolsAndSymbolTables.md)
and [FuncOps.td](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/IR/FuncOps.td).
