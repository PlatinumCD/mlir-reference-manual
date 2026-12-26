# Module

A program contains a public entry point, a private helper and an old
experiment that no one calls. A pass visits the experiment and sees a
perfectly valid return. How can it know whether it may remove the whole
function? The answer depends on other definitions, the visibility of the
function and the boundary within which the pass can see its callers.

In MLIR the usual place to answer that question is a **module**. It
organizes definitions into a scope and gives the pass manager an
operation that owns them all.

## Start with three functions

Use this as `display.mlir`. The helper clamps negative scores to zero.
The public function calls it. The unused function stands in for a leftover
from an earlier version of the program.

```mlir
module @display {
  func.func @show(%p: i32) -> i32 {
    %v = func.call @clamp(%p) : (i32) -> i32
    return %v : i32
  }
  func.func private @clamp(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %v = arith.maxsi %x, %zero : i32
    return %v : i32
  }
  func.func private @unused() {
    return
  }
}
```

Trace an input of -5. The call resolves `@clamp`, passes -5 as its
argument and returns the signed maximum of -5 and zero. The result is
zero. The fact that `@clamp` appears later in the file changes nothing.
The module body groups definitions. Listing them is different from
executing them in order.

The module has an optional name, `@display`. It does not specify that
`@show` is the entry point. Our surrounding application chooses which
function to call. A pass must respect the possibility of external users
for a public definition even if the file contains no call to it.

## Two experiments in reachability

First run just symbol dead-code elimination. Then start again from
the original input and inline before eliminating dead symbols.

```bash
mlir-opt display.mlir --symbol-dce
mlir-opt display.mlir --inline --symbol-dce
```

| Definition | After symbol DCE | After inlining and symbol DCE in this build |
|---|---|---|
| `@show` | Kept for possible callers outside the module | Kept, now containing the maximum |
| `@clamp` | Kept because `@show` calls it | Removed once no remaining reference needs it |
| `@unused` | Removed | Removed |

Each outcome has a different reason. `@unused` contains no broken
operation. Its removal follows from visibility and absence of uses.
`@clamp` is equally private but initially reachable. Inlining transfers
its computation into the caller, which removes the reason to retain the
separate definition. Whether a production inliner accepts a larger helper
also depends on costs and restrictions.

Change `@unused` to a public definition by removing `private`. Try the
first command again. It survives because a caller outside the visible
program could use that name. This is a useful check when a compiler
appears to leave unused library code in a module.

## What the container contributes

Run `mlir-opt display.mlir --mlir-print-op-generic`. At the outermost
level you will find `"builtin.module"`. Its operand list is empty, it
has a name property, and it owns one graph region with a single block.
There is no `return` at the end of the module block. The surrounding
operation allows that shape. The functions inside it follow their own
rules for terminators.

Two properties of the module are especially useful to pass authors.

* **Isolation.** `IsolatedFromAbove` forbids using an SSA value defined
  outside the module directly in its body. A nested `func.func` has its
  own isolation rule too. For example, defining a constant in the module
  block does not make it a valid SSA operand inside every function.
  Put a local constant inside the function, pass an argument, or use a
  suitable named global and an explicit access operation.
* **A symbol table.** The module owns a scope in which immediate symbol
  names are unique. References such as the callee on `func.call` can
  cross a function's isolation boundary. They are resolved by name using
  the relevant table. Isolation controls SSA capture. The table controls
  how symbolic references resolve.

A named nested module can be a symbol in the parent and a symbol table
for definitions inside it. The nearest table matters. Moving `@show`
alone into a nested module can break its flat reference to `@clamp`
even though the helper still exists somewhere in the file. The
[Symbol Table](symbol-table.md) chapter works through this failure.

## What a module pass can see

In C++ a module pass often needs to distinguish the definitions directly
in a module from every definition recursively nested below it.

```cpp
for (auto fn : module.getOps<mlir::func::FuncOp>())
  llvm::errs() << fn.getSymName() << "\n";

module.walk([](mlir::func::FuncOp fn) {
  llvm::errs() << fn.getSymName() << "\n";
});
```

With the original program the two traversals find the same three
functions. Add a nested module containing its own `@show`. The direct
iteration still finds only the outer functions. The walk now reaches
both definitions of `@show`. A pass building a map keyed by a bare name
from the second traversal would silently conflate distinct definitions.
Choose a traversal that matches the scope of the question.

A pipeline such as `builtin.module(func.func(canonicalize),symbol-dce)`
says something similar about ownership. Simplification runs on individual
functions. The later symbol pass runs where all siblings in that module
are available. A pass running on one function cannot safely edit sibling
functions or the module's symbol table while other functions may be
processed concurrently.

## Why module attributes travel with the program

Imagine two modules compiled with different target data layouts. One
lowers an `index` to 32 bits and the other to 64. A linker-like pass that
combines them must ensure agreement on the representation of shared
signatures. Choosing one module's target metadata by accident can leave
a caller and callee expecting different argument widths. An ordinary
parse of their high-level `index` types might reveal no disagreement.

When tracking such a failure, inspect the attributes on the enclosing
module and any nested target-specific container. Determine which pass
reads them and at what point it commits to concrete sizes. The
[`dlti` chapter](../dlti.md) describes how data layout is represented.
The [module definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/IR/BuiltinOps.td#L33)
shows the actual traits and accessors.
Continue to [Symbol](symbol.md) for the distinction between a callable
name and an SSA value.
