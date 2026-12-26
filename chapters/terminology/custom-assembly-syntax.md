# Custom Assembly Syntax

How can `return`, `return %x : i32` and
`return %x, %y : i32, i1` all spell the same operation? Why is a
colon necessary in two forms and a syntax error in the other? The
answer is in the operation's **assembly format**, the rule relating
pieces of printed text to fields on an operation.

In MLIR, assembly means a textual representation of IR. A dialect
can offer compact notation for a loop, a tensor slice or a function
just as easily as for a machine instruction. Learning to read a format
definition lets you answer syntax questions even when examples only
show the simplest case.

## Decode one format by hand

These two functions use different forms of the same return operation.

```mlir
module {
  func.func @finish() {
    return
  }
  func.func @pair(%x: i32, %ok: i1) -> (i32, i1) {
    return %x, %ok : i32, i1
  }
}
```

The [return definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Func/IR/FuncOps.td#L406)
uses the following declarative format. The operation name and any SSA
result names are handled outside this expression.

```text
attr-dict ($operands^ `:` type($operands))?
```

Read it from left to right. `attr-dict` provides a place for additional
named attributes. An empty dictionary takes no space. The parentheses
followed by `?` enclose an optional group. `$operands` names the variadic
operand list. The caret marks it as the **anchor**, the element whose
presence controls whether the group prints. Backticks around the colon
mean that a literal colon appears in the IR. `type($operands)` prints
the corresponding types in order.

In `@finish` the list is empty, so the whole optional group disappears.
There is no dangling colon. In `@pair` the group contains two values
and two types. The parentheses describing the group never appear in
the return. Literal parentheses would themselves need to be quoted in
the format.

Try `return %x, %ok : i32`. The operand list now has two entries and
the type list has one. Resolving those operands fails. Supplying both
types in the wrong order fails for a different reason. Finally, leave
the correct return alone and change the enclosing function to promise
one result. The return now parses correctly and fails a relationship
check against its parent. Separating parsing from
[verification](verification.md) makes the diagnostic easier to place.

## How a short spelling recovers types

Compare the addition in this function with the compact return.

```mlir
func.func @bias(%x: i32, %b: i32) -> i32 {
  %sum = arith.addi %x, %b overflow<nsw> {audit.id = 7 : i64} : i32
  return %sum : i32
}
```

The addition has two operands and one result, but only one arithmetic
type appears after the colon. The operation's type constraints make
those three types equal. The format can name the result type and the
generated parser can recover the other two. The `i64` inside the braces
belongs to our example annotation and has no role in that inference.

Use `--mlir-print-op-generic` to inspect the corresponding addition.

```mlir
%sum = "arith.addi"(%x, %b) <{overflowFlags = #arith.overflow<nsw>}>
       {audit.id = 7 : i64} : (i32, i32) -> i32
```

The flag has its own compact keyword. The additional annotation remains
in the dictionary. If a custom printer explicitly emits a field and
also includes it in the remaining dictionary, a second parse may see
a duplicate. If it removes the field from both places, the operation
loses information. An assembly format must account for every required
field and give the parser enough information to reconstruct omitted
ones.

`prop-dict` supplies a separate place for remaining properties when a
definition uses that directive. `attr-dict-with-keyword` adds an
`attributes` keyword, useful when a bare pair of braces might be mistaken
for the start of a region. Check the
[directive reference](https://mlir.llvm.org/docs/DefiningDialects/Operations/#directives)
when deciding which form suits a new operation.

## Optional punctuation can carry a whole edge

The [`cf.br` definition](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td#L107)
provides a useful second exercise.

```text
$dest (`(` $destOperands^ `:` type($destOperands) `)`)? attr-dict
```

Here the inner parentheses are literals. The outer ones describe a
group. With no forwarded values the spelling is `cf.br ^done`. With
one forwarded value the spelling is `cf.br ^done(%x : i32)`. Whether
the destination *accepts* that value depends on its block arguments.
The format explains how to write the edge. The branch interface and
verifier explain whether the edge makes sense.

## When a declarative format reaches its limit

A large operation may have one awkward field inside otherwise regular
syntax. `cf.switch` uses a custom directive for a list of cases with
values, destinations, operand groups and types. A local parser and
printer handle that list while the rest stays declarative. This keeps
the general grammar visible in the
[operation record](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td#L298).

For a function definition, the signature introduces names used inside a
region and can contain argument and result annotations. The
[`func.func` implementation](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Func/IR/FuncOps.cpp#L227)
uses handwritten entry points that delegate to shared function parsing
and printing helpers. Conceptually, a parser records unresolved operand
names, obtains enough type information to resolve them and fills an
`OperationState`. Its printer must reconstruct an unambiguous spelling
from that state, including fields no example happened to set.

## How to read an optional limit

In the [picture dialect](dialect.md#build-the-picture-dialect)
the two clips in `@two_outputs` use different spellings:

```mlir
%full = picture.clip %x : i32
%preview = picture.clip %full to 100 : i32
```

Here is the [format](../../examples/picture/PictureOps.td) that
accepts **both**. An assembly format describes what comes after
the operation name.

```tablegen
let assemblyFormat = "$input (`to` $limit^)? attr-dict `:` type($input)";
```

The parser first records an operand name. The optional group
starts with the literal `to`. If that keyword is present, the
integer attribute must follow. Otherwise the group is absent
and the default limit of 255 applies. The caret marks `$limit`
as the anchor: when printing, a non-default limit makes the
whole group appear. Finally the colon introduces the input
type. The definition ties the result type to that input type.

Test this by spelling out `to 255` after `%x` in the first line.
Run the [driver](dialect.md#build-the-picture-dialect) on the
edited file. The keyword and integer disappear. Did the parser
lose information? Print the generic form of the original:

```bash
build/picture/picture-opt examples/picture/clip.mlir --mlir-print-op-generic
```

Look for `<{limit = 255 : i32}>`. The value was always part of
the operation. The printer omitted a redundant spelling. Contrast
this with writing `to : i32`. Once the parser sees `to` it needs
the integer; defaulting the entire group is no longer possible.
The [verification exercise](verification.md#verify-the-setting-not-the-pixel)
compares this parse error with an invalid but present limit.

## A small test matrix for a new format

Start with the smallest legal instance. Then populate the first optional
group, add a second variadic operand of a different type where allowed,
and add a dialect-qualified annotation. Print each instance in generic
form to inspect the actual fields. Reparse the compact form with
`mlir-opt --verify-roundtrip`. A field that disappears only when two
optional groups occur together is difficult to discover with a single
happy-path example.

Finally, remove one required token at a time. A useful parser points
at the first position where the missing token matters and explains
what the reader must supply. The [parsing chapter](parsing-and-printing.md)
shows how to compare those diagnostics with a lossless representation.
For a new dialect, the [ODS guide](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/DefiningDialects/Operations.md)
also shows how to inspect the generated methods with `mlir-tblgen`.
