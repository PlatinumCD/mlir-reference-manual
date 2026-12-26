# Function

One team provides a counter routine. It returns the incremented count
and an overflow flag. Another team only needs the count. Can its caller
declare that the routine returns one value?

The caller can ignore the flag. Changing the signature of the call
would tell the compiler a different story about what the callee
provides. That difference drives many of the rules for building,
optimizing and lowering functions.

## Match the two ends of a call

Here is the whole program, `count.mlir`. The private helper uses the
extended addition introduced in [Operation](operation.md).

```mlir
module {
  func.func private @increment(%x: i32) -> (i32, i1) {
    %one = arith.constant 1 : i32
    %v, %carry = arith.addui_extended %x, %one : i32, i1
    return %v, %carry : i32, i1
  }
  func.func @count(%x: i32) -> i32 {
    %n, %overflow = func.call @increment(%x) : (i32) -> (i32, i1)
    return %n : i32
  }
}
```

Read `@increment` as three related objects. As a **symbol**, it has a
name and visibility in its parent module. As a **callable**, it has
the function type `(i32) -> (i32, i1)`. As a **definition**, it owns a
region whose entry block has one argument and whose exit returns two
values. A pass can change one of these aspects independently only if
the relationships between them still hold.

Follow the input 41. The call binds the helper's `%x` to 41. The add
produces 42 and false. The return supplies those values, in order, to
`%n` and `%overflow`. The outer return uses just `%n`. Try the unsigned
value 4,294,967,295 next. The low bits are zero and the carry is true.
The public function still returns only the low bits. This caller has
chosen wraparound behavior.

The name `%x` appears inside both functions. These are distinct SSA
values. The call connects them explicitly. Each `func.func` is isolated
from above, so a body cannot obtain a local value from another function
just because the text uses the same spelling.

## Separate an unused result from an absent result

Try this replacement for the call inside `@count`.

```text
%n = func.call @increment(%x) : (i32) -> i32
```

The syntax is complete and the integer operand agrees. The call verifier
still reports an incorrect number of results for the callee. Its symbol
lookup found the original two-result function. The caller must describe
both results even if one has no uses. You can group the names as
`%pair:2` and return `%pair#0` if the naming becomes awkward.

Consider a change to the helper's body instead. Returning only `%v`
leaves the declaration promising a flag that no longer arrives.
A function with several exit blocks has the same obligation on every
`func.return`. The type agreement is positional. Swapping two results
of equal type would require a behavioral test because the verifier
cannot tell which one the caller considers the count.

## What inlining makes visible

Run the following pipelines separately on the original program.

```bash
mlir-opt count.mlir --inline --canonicalize --symbol-dce
mlir-opt count.mlir --convert-to-llvm
```

The first pipeline produces this shape in the build used here.

```mlir
module {
  func.func @count(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %n = arith.addi %x, %one : i32
    return %n : i32
  }
}
```

Inlining maps the helper's parameter to the call argument. It clones
or moves the body as appropriate and connects the returned values to
uses of the call's results. The carry now has no consumer. A local
canonicalization can replace the extended addition with an ordinary
addition. Finally, a private helper with no remaining references need
not be retained.

This reasoning would change if the helper stored the carry in a log
before returning. Ignoring the returned flag would leave a use inside
the body and an observable write. Likewise, the presence of an unused
call result alone does not prove the call safe to erase.

The second pipeline lowers the original two-result signature directly.
Look for `!llvm.struct<(i32, i1)>` on the helper and the call.
The default conversion in this example represents the pair by a single
aggregate. The caller extracts field zero for the count. Both versions
implement wraparound, but the latter has committed to an aggregate
representation before simplifying the interface. This is a concrete
reason why a compiler might inline small helpers before choosing how
to pass their results.

## When there is no body to inspect

A declaration expresses the signature without defining the calculation.

```mlir
module {
  func.func private @sample() -> i32

  func.func @twice() -> i32 {
    %a = func.call @sample() : () -> i32
    %b = func.call @sample() : () -> i32
    %sum = arith.addi %a, %b : i32
    return %sum : i32
  }
}
```

The body region of `@sample` contains no blocks. The module can still
verify the calls. At execution time a runtime or linked object must
provide a compatible implementation. If it reads a device, the two calls
can return different values. Replacing them with one call and doubling
the result requires evidence about the implementation beyond its type.

A calling convention also includes how arguments and results are
represented at the boundary. A memory view can expand into a pointer,
offsets, sizes and strides. Argument and result attributes may describe
alignment or ABI requirements. A function type alone seldom specifies
every detail of a foreign call. Check the [LLVM dialect](../llvm.md)
when the bug appears only after linking.

## Changing a signature in a pass

Imagine adding a second argument to the helper for the amount of the
increment. A module-level rewrite must find its users, decide what amount
each supplies, update the function type and entry block, and rebuild
calls with the new operand. A materialized function value may also carry
the old function type. An exported helper may need a wrapper that
preserves the old calling convention for clients outside the module.

The [function interface](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Interfaces/FunctionInterfaces.td)
supplies helpers such as `insertArgument` for coordinating local
signature changes. Check their results and preserve argument attributes
and locations. A local helper cannot choose the new argument for every
caller. That policy belongs to the transformation. Use
`CallOpInterface` and `CallableOpInterface` when working across
dialect-specific kinds of calls and callable definitions.

Use [Symbol Table](symbol-table.md) to find the users you can see.
For a coordinated change of representation across all these boundaries,
continue with [Type Conversion](type-conversion.md). The
[Func implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/IR/FuncOps.cpp)
shows the checks that caught the one-result call.
