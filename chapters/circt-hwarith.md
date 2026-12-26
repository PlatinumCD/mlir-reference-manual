# CIRCT `hwarith` Dialect

An unsigned eight-bit sensor reading needs a signed eight-bit
calibration offset. Both inputs are bytes. Should the adder have
eight, nine or ten result bits?

Start with the values, not the wires. The sensor can report 0
through 255. The offset ranges from −128 to 127. The smallest sum
is −128 and the largest is 382. Nine signed bits cover −256 through
255, which misses the high end. Ten signed bits cover −512 through
511. That is why this example needs an `si10` result.

The `hwarith` dialect records this reasoning in types and operation
rules. Use it when a frontend still knows which quantities are
signed and wants range-preserving arithmetic before committing
to fixed-width bit operations. Once [Comb](circt-comb.md) sees two
`i8` values, it cannot infer that one represents an unsigned
measurement and the other represents a possibly negative correction.

## Keep the full result and a byte

[offset.mlir](../examples/circt/offset.mlir) exposes two outputs
so you can see exactly where information is discarded.

```mlir
hw.module @Offset(in %base: ui8, in %delta: si8, out full: si10, out low: ui8) {
  %sum = hwarith.add %base, %delta : (ui8, si8) -> si10
  %byte = hwarith.cast %sum : (si10) -> ui8
  hw.output %sum, %byte : si10, ui8
}
```

The addition must form the full signed result. The cast then asks
for just the low eight bits. Narrowing wraps; it does not clamp
negative values to zero or cap large values at 255.

| Base | Offset | Full result | Low byte | What a clamped byte would have been |
|--:|--:|--:|--:|--:|
| 40 | 2 | 42 | 42 | 42 |
| 0 | −1 | −1 | 255 | 0 |
| 255 | 1 | 256 | 0 | 255 |
| 255 | 127 | 382 | 126 | 255 |

If a display must clamp, compare the **wide** signed sum against
the limits before truncating it. After truncation, a low byte of
zero could mean either zero or 256. No later comparison of that
byte can tell which one was intended.

## Find where signedness went

```bash
circt-opt examples/circt/offset.mlir --lower-hwarith-to-hw -o offset-hw.mlir
```

The ports are now `i8`, `i8`, `i10` and `i8`, all signless.
Inspect the two inputs to `comb.add`:

1. `base` acquires two leading zeros via `comb.concat`.
2. `delta` supplies bit 7 to `comb.extract`. `comb.replicate`
   copies that sign bit twice and `comb.concat` prepends both copies.
3. The adder works on equal-width ten-bit values. A final
   `comb.extract` starting at bit zero supplies the byte.

For `base = 1` and `delta = -1`, the two extended operands are
`0000000001` and `1111111111`. Adding them modulo 1,024 gives zero.
Zero-extending the offset instead would have produced 256. Both
circuits have identical **low bytes** in this case. A test that
checks only the byte will miss the signedness bug.

## Types and attributes

`hwarith` does not introduce a new printed type syntax. It constrains MLIR integer types to require signedness semantics. A value of type `ui8` is an 8-bit unsigned integer, while `si8` is an 8-bit signed integer. The sign is part of the type-level contract used by the operation verifier and by lowering.

The dialect defines one operation attribute enum for comparisons:

```text
eq
ne
lt
ge
le
gt
```

These are the allowed `hwarith.icmp` predicates. During lowering, `eq` and `ne` map directly to equality and inequality comparisons. Ordered predicates such as `lt`, `ge`, `le`, and `gt` lower to signed or unsigned `comb.icmp` predicates depending on the common comparison type inferred from the operands.

## Operation reference

::: {.op-index dialect="hwarith"}
:::

### Constants

`hwarith.constant` produces a signedness-aware integer constant.

```mlir
%0 = hwarith.constant 22 : ui5
%1 = hwarith.constant -1 : si2
```

The result must be a nonzero-width signed or unsigned integer type. A signless result such as `i1` is rejected, and a zero-width result such as `ui0` is rejected. The operation folds to its raw integer attribute, and the conversion pass lowers it to `hw.constant`.

### Addition

`hwarith.add` is bitwidth-aware integer addition. It is binary and commutative.

```mlir
%0 = hwarith.add %a, %b : (ui3, ui4) -> ui5
%1 = hwarith.add %c, %d : (si3, si3) -> si4
%2 = hwarith.add %e, %f : (ui3, si4) -> si5
```

For same-signed operands, the result width is `max(lhs_width, rhs_width) + 1` and the result keeps that signedness. For mixed signedness, the result is signed. If the unsigned operand is at least as wide as the signed operand, the result needs one more bit than the usual max-plus-one rule, because the unsigned range needs an extra signed bit.

Use `hwarith.add` when overflow must be represented instead of silently truncated.

### Subtraction

`hwarith.sub` is bitwidth-aware integer subtraction.

```mlir
%0 = hwarith.sub %a, %b : (ui3, ui4) -> si5
%1 = hwarith.sub %c, %d : (si3, si3) -> si4
```

Subtraction can produce negative results even when both inputs are unsigned, so its result is always signed. Its width calculation follows the addition width rule, then forces signedness on the result.

This is a useful distinction from plain bit-vector subtraction. In `hwarith`, `ui8 - ui8` does not produce `ui8`; it produces a signed result wide enough to represent the possible negative value.

### Multiplication

`hwarith.mul` is bitwidth-aware integer multiplication. It is binary and commutative.

```mlir
%0 = hwarith.mul %a, %b : (ui3, ui4) -> ui7
%1 = hwarith.mul %c, %d : (si3, si3) -> si6
%2 = hwarith.mul %e, %f : (si3, ui5) -> si8
```

The result width is `lhs_width + rhs_width`. If both operands are unsigned, the result is unsigned. If either operand is signed, the result is signed.

This makes multiplication predictable: the value range of a product is preserved by growing the bitwidth to the sum of operand widths.

### Division

`hwarith.div` is bitwidth-aware integer division.

```mlir
%0 = hwarith.div %a, %b : (ui3, ui4) -> ui3
%1 = hwarith.div %c, %d : (si3, si3) -> si4
%2 = hwarith.div %e, %f : (ui3, si4) -> si4
%3 = hwarith.div %g, %h : (si4, ui6) -> si4
```

The result width is based on the dividend. Unsigned divided by unsigned returns `ui<lhs_width>`. If the divisor is signed, the result width grows by one bit. The result signedness follows the rule that signed operands dominate: same signedness keeps that signedness, and mixed signedness produces signed output.

Lowering chooses `comb.divs` or `comb.divu`. Signed division may require both operands to be extended to a common width, and the result may then be truncated back to the expected `hwarith.div` result width.

### Cast

`hwarith.cast` is the boundary operation between sign-aware `hwarith` values and signless hardware bit vectors.

```mlir
%0 = hwarith.cast %a : (ui3) -> si5
%1 = hwarith.cast %b : (si3) -> si4
%2 = hwarith.cast %c : (si7) -> ui4
%3 = hwarith.cast %d : (i7) -> si5
%4 = hwarith.cast %e : (si14) -> i4
```

At least one side of the cast must be sign-aware. A signless-to-signless cast is rejected.

If the input is unsigned and the target is wider, lowering zero-extends. If the input is signed and the target is wider, lowering sign-extends. If the target is narrower, lowering truncates by extracting low bits. If the input is signless, the cast may only truncate or reinterpret into a same-width or narrower sign-aware type; widening a signless input is rejected because the compiler cannot know whether to sign-extend or zero-extend.

`hwarith.cast` has one canonicalization pattern, `EliminateCast`: a cast whose input and output have identical types is eliminated.

### Integer Comparison

`hwarith.icmp` compares two sign-aware integer operands and returns `i1`.

```mlir
%0 = hwarith.icmp eq %a, %b : ui2, si9
%1 = hwarith.icmp lt %c, %d : si3, ui6
```

The operands must be signed or unsigned `hwarith` integer values. The result is signless `i1` because it is a boolean. Before lowering, the operation determines a common comparison type that can represent both operand ranges. For same-signed operands, the comparison width is the max operand width. For mixed signedness, the comparison type is signed and may need an extra bit to safely represent the unsigned operand.

The predicates are `eq`, `ne`, `lt`, `ge`, `le`, and `gt`. Lowering maps ordered comparisons to signed or unsigned `comb.icmp` predicates according to the inferred comparison type.

## Transformations and conversions

`lower-hwarith-to-hw` lowers HWArith to HW and Comb. The pass runs on `mlir::ModuleOp`, makes the `hwarith` dialect illegal, and applies a full dialect conversion. That means all `hwarith` operations must be removed, and other operations that still carry signedness-aware types must be converted.

The conversion has two parts.

First, it rewrites each `hwarith` operation:

- `hwarith.constant` becomes `hw.constant`.
- `hwarith.add` becomes `comb.add` after operands are sign- or zero-extended to the result width.
- `hwarith.sub` becomes `comb.sub` after operands are extended to the result width.
- `hwarith.mul` becomes `comb.mul` after operands are extended to the product width.
- `hwarith.div` becomes `comb.divs` or `comb.divu`, with extra extension and final extraction when required.
- `hwarith.cast` becomes either the original value, a zero/sign extension built from `hw.constant`, `comb.replicate`, and `comb.concat`, or a truncation built from `comb.extract`.
- `hwarith.icmp` becomes `comb.icmp`, with operands first extended to the inferred comparison type.

Second, it removes signedness from surrounding types. The type converter maps `uiN` and `siN` to signless `iN`, and recursively removes signedness from `hw.array`, `hw.unpacked_array`, `hw.struct`, `hw.union`, `hw.inout`, and `hw.typealias` element types. Generic type-conversion patterns rebuild other operations with converted operand and result types when they are otherwise legal.

The pass depends on the `hw`, `comb`, and `sv` dialects because the lowering may introduce `hw.constant`, `comb.extract`, `comb.concat`, `comb.replicate`, and other signless hardware operations while preserving surrounding SystemVerilog-facing constructs.

## Test both outputs

```bash
firtool offset-hw.mlir --format=mlir --verilog --strip-debug-info -o Offset.sv
iverilog -g2012 -s tb -o offset-sim Offset.sv examples/circt/offset-tb.sv
vvp offset-sim
```

The [testbench](../examples/circt/offset-tb.sv) covers all 65,536
input pairs. It interprets the ten-bit wire with `$signed`, compares
that with an integer calculation, and checks the low byte separately.
Expect `PASS: 65536 signed offsets and low bytes`.

As a separate verifier test, replace every `si10` with `si9` in
the input module. All the uses now agree with one another, but the
addition still rejects the result: its inferred type is `si10`.
The verifier checks the operation's rule, not just agreement
between producer and consumer annotations.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/HWArith/HWArith.td)
- [Mixed operand widths](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HWArith/basic.mlir)
- [Rejected signedness combinations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HWArith/signedness-error.mlir)
- [How the lowering pads and truncates](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/HWArithToHW/test_basic.mlir)
- [Local simplifications](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HWArith/canonicalization.mlir)
