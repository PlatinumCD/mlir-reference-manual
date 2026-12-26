# CIRCT `comb` Dialect

Should `250 + 10` produce 4 or 255? A byte counter wrapping around
wants 4. A pixel-brightness adjustment might want 255, the brightest
representable value. The bits arriving at the adder are the same.
The difference is what the surrounding circuit does with the carry.

The `comb` dialect describes logic whose output depends on the current
input bits. It has no storage or clock edge of its own. An operation
can contribute significant propagation delay even though it does not
introduce a clock cycle. Keep a computation in `comb` while you want
to simplify expressions, reason about bit widths or compare equivalent
Boolean functions. Use [`seq`](circt-seq.md) to decide when the result
is captured.

## Build an unsigned saturating adder

This is the first module of
[byte-stage.mlir](../examples/circt/byte-stage.mlir). The
[CIRCT overview](circt-ecosystem.qmd) includes a testbench that checks
all input pairs.

```mlir
hw.module @SatAdd(in %a : i8, in %b : i8, out sum : i8) {
  %zero = hw.constant 0 : i1
  %max = hw.constant -1 : i8
  %aw = comb.concat %zero, %a : i1, i8
  %bw = comb.concat %zero, %b : i1, i8
  %total = comb.add %aw, %bw : i9
  %carry = comb.extract %total from 8 : (i9) -> i1
  %low = comb.extract %total from 0 : (i9) -> i8
  %sat = comb.mux %carry, %max, %low : i8
  hw.output %sat : i8
}
```

Start from the output and work backward. The multiplexer selects
`%max` if the carry bit is one, or the low eight bits otherwise.
`hw.constant -1 : i8` is eight ones. Interpreted as an **unsigned**
result those bits mean 255. Reading that literal as a mathematical
negative number throughout the circuit would give the wrong intuition.

Where does the carry come from? `comb.add` does not make space for it.
Both operands and the result here are already `i9`. Each `comb.concat`
places a zero in the most significant position. Now the largest possible
sum is 510, which fits in nine bits. `comb.extract` numbers bits from
the least significant end: offset 8 gets the ninth bit; offset 0 with
an `i8` result gets the bottom eight.

| Inputs | Nine-bit sum, shown as carry and low byte | Wrapping answer | Saturating answer |
|---|:---|---:|---:|
| 7, 8 | `0 00001111` | 15 | 15 |
| 255, 0 | `0 11111111` | 255 | 255 |
| 255, 1 | `1 00000000` | 0 | 255 |
| 250, 10 | `1 00000100` | 4 | 255 |
| 255, 255 | `1 11111110` | 254 | 255 |

An easy mistake is to add at eight bits and **then** extend to nine.
At `255 + 1` that gives zero followed by zero extension. The information
you wanted the ninth bit to preserve has already been discarded.

## Ask the compiler about overflow

```bash
circt-opt examples/circt/byte-stage.mlir --comb-overflow-annotating
```

The adder gains `{comb.nuw}`. Read this as "no unsigned wrap **at the
operation's width**." A nine-bit unsigned value can represent up to 511.
The bound 510 rules out a tenth bit, not a ninth. Removing the mux on
the strength of that annotation would be a bug.

For a control case, insert `%wrapped = comb.add %a, %b : i8` in the
adder and use `%wrapped` instead of `%low` in the mux. The high bit
still comes from the wide sum. Run the annotation pass alone. The new
eight-bit addition does not have the same guarantee. This is a useful
way to distinguish a fact about a particular operation from a fact
about the entire module.

## Operation reference

::: {.op-index dialect="comb"}
:::

The operations describe arithmetic, comparisons, selection and the arrangement of bits. No operation in this list schedules an update on a clock edge.

## Data Model

`comb` mostly operates on hardware integer types. Its operations are pure: a `comb.add` or `comb.and` computes a value and has no memory or scheduling side effects. This makes the dialect friendly to canonicalization and rewriting.

A central rule is that many operations require uniform input and result widths. For example, `comb.add`, `comb.mul`, `comb.and`, `comb.or`, and `comb.xor` are variadic, but their operands and result have the same type. Binary operations such as `comb.sub`, `comb.divs`, `comb.divu`, `comb.mods`, `comb.modu`, `comb.shl`, `comb.shru`, and `comb.shrs` also work on hardware integer values. CIRCT's rationale explicitly avoids implicit operand extension because implicit widths make compiler optimization hard.

The dialect also supports zero-width integers in well-defined cases. This matters in generated hardware, where parameterization can produce zero-width slices or concatenations. Do not infer that every operation accepts a zero-width operand just because a parameterized interface can produce one.

The optional `twoState` flag appears in assembly as `bin` on many operations. It means the operation can use ordinary binary 0/1 logic instead of preserving the extended unknown-value behavior that languages such as Verilog or VHDL may require. The `comb-assume-two-valued` pass uses this flag heavily.

## Arithmetic and Logical Ops

`comb.add`, `comb.mul`, `comb.sub`, `comb.divs`, `comb.divu`, `comb.mods`, and `comb.modu` describe integer arithmetic. Signed and unsigned behavior is not a property of the integer type; it is encoded in the operation. That is why there are separate signed and unsigned division and modulus operations. `comb.divs` and `comb.mods` are signed; `comb.divu` and `comb.modu` are unsigned.

`comb.and`, `comb.or`, and `comb.xor` are variadic bitwise logical operations. They are commutative and have extensive folding support. `comb.xor` is also how the dialect represents bitwise complement in canonical form: an xor with an all-ones constant is treated as a not pattern. The dialect deliberately does not add a separate complement operation because fewer equivalent forms make optimization easier.

`comb.shl`, `comb.shru`, and `comb.shrs` are shifts. `comb.shl` shifts left, `comb.shru` is logical right shift, and `comb.shrs` is arithmetic right shift. Like the divide and modulus split, the signed behavior is captured by which operation is used.

These operations imply hardware structure, but they do not force a final gate implementation. Later flows may preserve an adder, lower arithmetic into carry-save datapath nodes, translate to SMT bit-vector operations, or decompose logic into AIG-style synthesis operations.

## Comparison, Unary, and Bit Manipulation Ops

`comb.icmp` compares two integer values and returns an `i1`. It has predicates `eq`, `ne`, `slt`, `sle`, `sgt`, `sge`, `ult`, `ule`, `ugt`, `uge`, `ceq`, `cne`, `weq`, and `wne`. The ordinary signed and unsigned predicates cover normal integer comparison. The `ceq` and `cne` predicates correspond to SystemVerilog case equality and inequality, while `weq` and `wne` correspond to wildcard equality and inequality. Under a two-valued assumption, the specialized equality forms can be simplified to ordinary equality or inequality.

`comb.parity` computes the parity of the bits in an integer input and returns one bit. `comb.reverse` reverses bit order, turning the least significant bit into the most significant bit and vice versa. These operations are small, but important for code generation because not every target dialect has direct equivalents. CIRCT's Comb-to-LLVM patterns specifically handle parity and reverse because most other Comb operations are handled through the Comb-to-Arith path.

`comb.extract` selects a range of bits from an integer input. Its `lowBit` attribute names the lowest included bit, and the result type determines the width. `comb.concat` concatenates operands into a wider integer. Operands are written most-significant to least-significant in assembly, so a concat should be read left to right as the final bit string. `comb.replicate` repeats one operand enough times to create the result width.

These bit manipulation operations are why `comb` does not need separate zero extension or sign extension operations. Zero extension can be represented as `comb.concat` with high zero bits. Sign extension can be represented with `comb.extract`, `comb.replicate`, and `comb.concat`.

## Selection and Truth Tables

`comb.mux` selects between a true value and a false value based on an `i1` condition. Its true value, false value, and result have the same type, but the selected type can be any value type accepted by the operation. The mux is intentionally first class because single-bit selection is extremely common in hardware and many optimizations understand mux trees.

`comb.truth_table` represents a fully elaborated Boolean truth table. It takes variadic `i1` inputs and a dense Boolean lookup table, and returns one bit. Inputs are interpreted from most significant to least significant, and the lookup table has `2^n` entries for `n` inputs. It is useful when a frontend or synthesis step wants to keep a Boolean function compact before deciding whether to lower it into muxes or simpler logic.

The dialect does not provide a first-class multibit mux operation. CIRCT's rationale recommends using `hw.array_create` and `hw.array_get` for multibit indexed selection. `comb.mux` covers the very common single-condition selection case.

## Local Transformations

`lower-comb` lowers operations that are not directly supported by downstream emission. In the current Comb transform set, its main job is lowering `comb.truth_table` into a tree of `comb.mux` operations with `hw.constant` true and false values.

`comb-simplify-tt` simplifies truth tables that are constant or depend on only one effective input. A constant table becomes `hw.constant`. A table that is just identity becomes the selected input. A table that is one-input negation remains a smaller `comb.truth_table`, which is useful for later LUT-oriented mapping.

`comb-assume-two-valued` applies the assumption that all integer bits are only 0 or 1. It marks operations with the two-state flag and rewrites specialized `comb.icmp` predicates such as `ceq`, `cne`, `weq`, and `wne` to ordinary `eq` or `ne` where that is valid.

`comb-int-range-narrowing` uses MLIR integer range analysis to reduce bit widths for selected arithmetic operations. It currently narrows binary `comb.add`, `comb.mul`, and `comb.sub` when leading bits are provably unnecessary, replacing them with extracts, a narrower operation, and a concat back to the original width.

`comb-overflow-annotating` also uses integer range analysis. It annotates selected `comb.add` and `comb.mul` operations with `comb.nuw` when unsigned overflow cannot happen. This gives later passes a stronger fact about the operation.

`comb-balance-mux` optimizes mux chains. It can fold mux chains based on comparisons, rebalance priority mux chains from linear depth to tree depth, and convert certain ors of independent muxes into mux chains. The pass has a `mux-chain-threshold` option that decides how large a chain must be before rebalancing is worthwhile.

The dialect also has extensive canonicalization and folding in `CombFolds.cpp`. These folds flatten associative operations, combine constants, simplify extract/concat/replicate patterns, simplify muxes, canonicalize comparisons, and recognize common hardware idioms. Beginners do not need every rule memorized; the important point is that `comb` is intentionally shaped to make these rewrites reliable.

## Conversions into Comb

`map-arith-to-comb` maps integer `arith` operations into `comb` and `hw.constant`. Its helper `populateArithToCombPatterns` covers `arith.addi`, `subi`, `muli`, signed and unsigned divisions and remainders, bitwise and/or/xor, shifts, select, integer comparisons, integer min/max, integer extension, truncation, and integer constants. Min and max are lowered as `comb.icmp` plus `comb.mux`; zero extension becomes `comb.concat` with zeros; truncation becomes `comb.extract`; signed extension is built from Comb helper logic.

`convert-synth-to-comb` lowers selected `synth` operations back into `comb` and `hw`. This is useful for checking post-synthesis results or moving a synthesized representation back to a more general combinational form. Its pattern population includes choice, inverter, mux, dot, majority, one-hot, and gamble-style synthesis operations.

Other CIRCT flows can also produce `comb` as part of hardware lowering. For example, HWArith lowering and Verilog import can create Comb expressions when they normalize arithmetic or source expressions into CIRCT's common hardware IR.

## Conversions Out of Comb

`convert-comb-to-arith` lowers many `comb` operations into MLIR `arith` operations and `hw.constant`. Its `populateCombToArithConversionPatterns` handles replicate, constants, comparisons, extract, concat, shifts, sub, signed and unsigned division and remainder, mux/select, and variadic add, multiply, and/or/xor. It intentionally leaves `comb.parity` and `comb.reverse` legal because Arith does not have direct equivalents for them.

`populateCombToLLVMConversionPatterns` handles the Comb operations that are not covered well by Comb-to-Arith followed by Arith-to-LLVM. In this source tree, it adds direct LLVM lowering patterns for `comb.parity` and `comb.reverse`.

`convert-comb-to-smt` lowers Comb logic to SMT bit-vector operations for formal reasoning. Its `populateCombToSMTConversionPatterns` covers replicate, comparisons, extract, mux, sub, parity, reverse, shifts, signed and unsigned division and remainder, concat, and the variadic arithmetic and logical operations. The source notes that `comb.truth_table` is not supported by this conversion, so it should be simplified or lowered first when an SMT path needs it.

`convert-comb-to-synth` lowers Comb operations to the `synth` dialect, usually toward AIG-style logic. It can lower bitwise ops, muxes, arithmetic, comparisons, shifts, add, multiply, signed and unsigned div/mod, and can force AIG-only forms. It keeps data movement operations such as `comb.extract`, `comb.concat`, and `comb.replicate` legal.

`convert-comb-to-datapath` lowers arithmetic Comb operations into `datapath` operations, primarily for synthesis flows that want redundant number representations such as carry-save. It converts multi-input `comb.add`, `comb.mul`, and uses `convertSubToAdd` for subtraction. `convert-datapath-to-comb` performs the reverse direction by replacing datapath compressors and partial products with Comb and HW logic, with options for add-based compressor lowering, Booth lowering, and timing-aware synthesis.

## Change the interpretation, not the wires

Imagine the byte `11111111` next to `00000001`. As unsigned numbers
they compare as 255 greater than 1; as two's-complement signed numbers
they compare as -1 less than 1. The circuit still has two `i8` wires.
Choose the predicate on `comb.icmp` according to which comparison the
specification requires. A signless type alone does not settle it.

The same warning applies to shifts. Shifting `10000000` right one
position logically produces `01000000`. An arithmetic right shift
replicates the top bit and produces `11000000`. If your test data
never sets the top bit, either implementation could pass.

Finally, the exhaustive byte test uses only zeros and ones. It cannot
justify assuming a SystemVerilog input is never unknown or undriven.
Before using `comb-assume-two-valued`, ask whether your verification
flow relies on unknowns to reveal missing resets or illegal inputs.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Comb/Comb.td)
- [Comb transformations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Comb/Passes.td)
- [Examples with and without unsigned wrap guarantees](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Comb/comb-overflow-annotating.mlir)
- [Width reduction driven by range analysis](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Comb/comb-int-range-narrowing.mlir)
- [Converting combinational expressions to bit-vector formulas](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/CombToSMT/comb-to-smt.mlir)
