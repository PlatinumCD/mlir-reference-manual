# CIRCT `datapath` Dialect

A multiplier produces a number. The next adder immediately takes it
apart into bits and carries again. If the only consumer of the
product is that adder, could we finish both calculations with **one**
carry propagation?

This question comes up in dot products, filters and address arithmetic.
[Comb](circt-comb.md) gives the compiler a multiplication and an
addition. `datapath` gives it a way to move the boundary between
them. Several wires together represent one number. While they are in
that form, the compiler can combine another term with them without
first computing all the bits of the product.

## Multiply five by seven, then add three

[mac.mlir](../examples/circt/mac.mlir) is a four-bit multiply-add.
It wraps; there is no saturation or overflow port.

```mlir
hw.module @Mac(in %a: i4, in %b: i4, in %c: i4, out y: i4) {
  %p = comb.mul %a, %b : i4
  %sum = comb.add %p, %c : i4
  hw.output %sum : i4
}
```

The mathematical result for `a = 5`, `b = 7`, `c = 3` is 38. The
hardware owes us the low four bits, `0110`. Start with the pencil and
paper multiplication. Each set bit in `b = 0111` contributes one
shifted copy of `a = 0101`:

| Contribution | As an integer | Bits retained |
|:--|--:|:--|
| Bit 0 | 5 | `0101` |
| Bit 1 | 10 | `1010` |
| Bit 2 | 20 | `0100` |
| Bit 3 | 0 | `0000` |
| Addend | 3 | `0011` |

Adding those last-column values gives 22. Losing 16 from the third row
is harmless: both 22 and 38 have remainder 6 on division by 16. This
is one possible set of rows, not a promise about how a multiplier must
generate them. The invariant is their **sum modulo 16**.

## Find the adder that went away

```bash
circt-opt examples/circt/mac.mlir --convert-comb-to-datapath -o rows.mlir
circt-opt rows.mlir --canonicalize -o joined.mlir
```

In `rows.mlir`, look for four results of one `datapath.partial_product`.
A `datapath.compress` turns those four rows into two. A `comb.add`
combines the two results, then a second add brings in `c`. In
`joined.mlir`, the arithmetic after the partial products has this shape:

```mlir
%r:2 = datapath.compress %p#0, %p#1, %p#2, %p#3, %c : i4 [5 -> 2]
%y = comb.add bin %r#0, %r#1 : i4
```

Read `%p#2` as result number two of a multi-result operation, not
bit two of the product. Similarly the two outputs of the compressor
are **not** high and low halves. You add them; concatenating them
would be a different circuit. For a concrete picture, a single column
with three set bits can emit one bit here and one carry in the next
column: `1 + 1 + 1 = 1 + 2`. Each column can do that work without
waiting for the column to its right. The final adder resolves the
remaining carries.

Try adding a second output port that exposes `%p` as well as
`%sum`. You now owe a consumer the actual product. The compiler
may share or duplicate logic, but it cannot send that consumer one
arbitrary row. This is why the uses of an intermediate value matter
as much as the operations that produced it.

## Types and attributes

The dialect does not define custom types or attributes in this revision.

All three operations use `HWIntegerType`, meaning hardware integer bitvectors such as `i8`, `i16`, or `i32`. The operations generally require operands and results to have the same type. That uniform width matters because compressor trees and partial product rows are represented as rows of same-width bitvectors.

## Operation reference

::: {.op-index dialect="datapath"}
:::

### `datapath.compress`

`datapath.compress` reduces several same-width bitvectors to a smaller number of same-width bitvectors. The result is a redundant carry-save style representation: the two sums agree modulo the row width's power of two, but the results have not yet been collapsed into one carry-propagated value.

Example:

```mlir
%r:2 = datapath.compress %a, %b, %c : i16 [3 -> 2]
```

Read this as "compress three 16-bit rows into two 16-bit rows." The verifier requires at least three inputs, requires the operation to reduce the number of rows, and requires at least two results. If there are only two inputs, an ordinary `comb.add` is the right operation.

This operation is the heart of the dialect. It lets the compiler say "these rows need to be summed eventually, but do not build the final carry-propagate adder yet."

### `datapath.partial_product`

`datapath.partial_product` generates partial product rows for multiplying two same-width operands. Summing all result rows gives the product of the two operands, truncated or represented at the operation's result width.

Example:

```mlir
%pp:4 = datapath.partial_product %a, %b
  : (i4, i4) -> (i4, i4, i4, i4)
```

Read this as "create four partial-product rows for a 4-bit multiply." The operation does not force one exact multiplier implementation. Later lowering may choose an AND array, an optimized square array, or a Booth-style array depending on size and pass options.

### `datapath.pos_partial_product`

`datapath.pos_partial_product` generates partial product rows for `(a + b) * c`. It is useful when the compiler can avoid first computing `a + b` with a full carry-propagate adder.

Example:

```mlir
%pp:3 = datapath.pos_partial_product %a, %b, %c
  : (i3, i3, i3) -> (i3, i3, i3)
```

Read this as "produce partial products for multiplying a carry-save-like sum by another operand." The implementation can encode `(a + b)` using carry and save terms and then build partial products from that representation.

## Canonicalization and Local Transformations

The dialect has several canonicalization patterns. These are not separate named passes, but they run when canonicalization or greedy rewriting asks the operations for their simplifications.

For `datapath.compress`, canonicalization can fold nested compressors into a larger compressor when all compressor results are being summed together. It can also fold a wide `comb.add` that already contains datapath values into a new compressor, fold constants, drop zero rows, and rewrite sign-extension or leading-one-extension patterns into compressor-friendly correction terms.

For `datapath.partial_product`, canonicalization can reduce the number of rows when known leading-zero bits prove that fewer partial products are needed. It can also rewrite selected signed-extension multiplication cases using Baugh-Wooley-style corrections. If one operand is a two-input `comb.add`, it can replace `datapath.partial_product` with `datapath.pos_partial_product`.

For `datapath.pos_partial_product`, canonicalization can reduce the number of generated rows when known bits prove that fewer rows are needed.

These patterns show the purpose of the dialect: it is not just a container for arithmetic nodes. It is a place where arithmetic structure can be reorganized before final gate-level lowering.

## Transformations and conversions

The Datapath dialect has one dialect-owned transform pass and three important conversion passes.

`datapath-reduce-delay` rewrites arithmetic patterns to reduce delay, potentially increasing area. It can replicate logic to expose carry-save values. The implementation includes patterns for nested adds, muxes whose arms contain adds, and unsigned comparisons over add expressions. For example, it can turn an add of nested adders into a `datapath.compress` followed by a two-input `comb.add`. It can also restructure a mux of additions into additions of muxes, making more operands available to a compressor.

`convert-comb-to-datapath` lowers selected `comb` arithmetic into `datapath`. A multi-input `comb.add` becomes `datapath.compress` plus a final two-input `comb.add`. A two-input `comb.mul` becomes `datapath.partial_product` followed by a sum of the partial product rows. The pass also uses the standard `comb` subtraction-to-add conversion, so subtraction can feed compressor-style arithmetic. Two-input `comb.add` operations remain legal because they represent the final carry-propagate adder.

`convert-datapath-to-comb` lowers `datapath` operations back to ordinary `comb` and `hw` operations. `datapath.compress` can lower either to a simple variadic `comb.add` plus zeros, if the `lower-compress-to-add` option is set, or to a concrete compressor tree built from gate-level `comb` operations. The compressor-tree path can use timing information when the `timing-aware` option is enabled. `datapath.partial_product` lowers to an AND array, a square-optimized AND array, or a Booth array. The `lower-partial-product-to-booth` option forces Booth lowering. `datapath.pos_partial_product` lowers through an AND-array-style construction for `(a + b) * c`.

`convert-datapath-to-smt` lowers Datapath operations into SMT constraints. It does not need to construct the exact gate implementation. Instead, it creates fresh SMT variables for the result rows and asserts the mathematical relationship: compressor results sum to compressor inputs, partial-product rows sum to `a * b`, and product-of-sum rows sum to `(a + b) * c`. This is useful for verification-oriented flows.

## Check every input, then ask about timing

```bash
circt-opt joined.mlir --convert-datapath-to-comb -o mac-hw.mlir
firtool mac-hw.mlir --format=mlir --verilog --strip-debug-info \
  --lowering-options=svVarDeclStyle=logic -o Mac.sv
iverilog -g2012 -s tb -o mac-sim Mac.sv examples/circt/mac-tb.sv
vvp mac-sim
```

The [testbench](../examples/circt/mac-tb.sv) checks all 4,096 triples
of ordinary four-bit inputs. It compares the result with
`(x * z + addend) % 16` and reports the first mismatch. Expect
`PASS: all 4096 triples`. No clock is involved. The delay in the
testbench lets combinational simulation settle; it tells you nothing
about silicon speed.

One fewer addition in the intermediate representation is a reason
to **measure** timing, not a timing result. Compare mapped area and
the critical path under the same constraints. A technology mapper
might already recognize the original multiply-add, or use a
dedicated block that the decomposed circuit no longer matches. If
you need a register between operations to meet timing, that changes
latency and belongs in the [pipeline](circt-pipeline.md) discussion.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Datapath/Datapath.td)
- [Arithmetic to rows](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/CombToDatapath/comb-to-datapath.mlir)
- [Rows to concrete logic](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/DatapathToComb/datapath-to-comb.mlir)
- [Which rows may be combined](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Datapath/canonicalization.mlir)
- [Rewrites that trade area for delay](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Datapath/datapath-reduce-delay.mlir)
