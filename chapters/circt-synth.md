# CIRCT `synth` Dialect

A design contains one OR gate. A synthesis pass replaces it with
two operations whose names both contain `and`. Did it change the
function? Does the new circuit use two gates? These questions need
different evidence.

The `synth` dialect represents Boolean networks in forms that are
convenient for comparing implementations. Instead of maintaining a
different rewrite for every source-language spelling of a Boolean
function, an optimizer can express many of them using a small set
of gates, complemented inputs and shared intermediate results.
The tradeoff is that you must learn to read a network whose shape
can look quite different from the source.

## Where did the OR go?

[either.mlir](../examples/circt/either.mlir) explicitly requests
two-state Boolean behavior with `bin`. There are only four input
pairs, so we can check every one ourselves.

```mlir
hw.module @Either(in %a: i1, in %b: i1, out y: i1) {
  %y = comb.or bin %a, %b : i1
  hw.output %y : i1
}
```

```bash
circt-opt examples/circt/either.mlir --convert-comb-to-synth -o either-synth.mlir
circt-opt either-synth.mlir --synth-print-resource-usage-analysis
```

Inside `@Either` the useful part becomes:

```mlir
%neither = synth.aig.and_inv not %a, not %b : i1
%either = synth.aig.and_inv not %neither : i1
hw.output %either : i1
```

The first node is true when **neither** input is set. The second
has just one operand. AND of one value is that value, and the
operand is complemented. This is De Morgan's law made explicit.

| a | b | NOT a AND NOT b | Complement of that result | a OR b |
|--:|--:|--:|--:|--:|
| 0 | 0 | 1 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 | 1 |

The resource analysis reports `synth.aig.and_inv: 1` even though
the IR contains two such operations. There is one binary AND in the
network. In the analysis's cost model, a complemented connection is
not an additional binary AND. This number is **not** an area report
for a particular FPGA or standard-cell library.

## Check equivalence separately

For a width of 32, enumerating all pairs by hand would mean
examining `2^64` combinations. A logical equivalence checker can
instead ask whether **any** shared input makes the outputs differ.
In a JIT-enabled CIRCT build, set `LIBZ3` to the path to the
compatible Z3 shared library:

```bash
circt-lec examples/circt/either.mlir either-synth.mlir \
  --c1=Either --c2=Either --shared-libs="$LIBZ3"
```

The result is `c1 == c2`. In a scratch copy of the original,
change `comb.or` to `comb.and`. Use that file as the second input
instead. The result is `c1 != c2`. Rows two and three in the table
give witnesses; a test using only all-zero and all-one inputs
would have missed both.

This checks a combinational Boolean function, not physical timing,
area, power, or the treatment of unknown simulator values. It also
assumes the two modules have corresponding ports and that the first
one is the specification you meant to preserve.

## Core concepts

### Invertible Operands

Most important Synth logic operations use invertible operands. Instead of
building a separate NOT operation before a gate, the operation stores an
inversion flag for each input.

For example:

```mlir
%0 = synth.aig.and_inv not %a, %b : i1
```

This means "AND the inverse of `%a` with `%b`." The inversion is part of the
gate representation. This is useful because AIGs are defined around AND nodes
with optional input inversions.

### AIG and MIG

An AIG, or and-inverter graph, represents Boolean logic with AND nodes and
input inversions. CIRCT's `synth.aig.and_inv` is the AIG node.

A MIG, or majority-inverter graph, represents Boolean logic with majority nodes
and inversions. CIRCT's `synth.majority` is the main MIG-style node.

The dialect also includes experimental or specialized three-input gates that
can help synthesis algorithms search for smaller or faster logic networks.

### Variadic and Word-Level Forms

The final AIG representation may need binary single-bit nodes, but it is often
more efficient to keep larger forms temporarily. `synth.aig.and_inv` and
`synth.xor_inv` can be variadic and can operate on integer values wider than
one bit.

Later passes such as `synth-lower-variadic` and `synth-lower-word-to-bits`
lower these scalable forms toward smaller pieces.

### Choices

`synth.choice` means the operands are functionally equivalent alternatives.
A later pass may select any one of them. This is useful when an optimization
discovers multiple implementations of the same logic and wants to preserve that
freedom for mapping or timing decisions.

### Cut Rewriting

A cut is a small subgraph boundary. A cut-rewriting pass enumerates possible
cuts, evaluates replacement patterns, and chooses a better implementation based
on area or timing.

`synth.cut_rewrite_pattern` and `synth.yield` provide a declarative way to
describe rewrite patterns and their costs.

## Types and attributes

The dialect does not define custom Synth types. The operations
work mostly over integer-like hardware values, including `i1` and wider integer
types.

The dialect defines several attributes used by timing and mapping:

| Attribute | Meaning |
| --- | --- |
| `#synth.nldm_table` | Resolved 2D nonlinear delay model lookup table. |
| `#synth.nldm_timing_arc` | NLDM timing arc with delay and transition lookup tables. |
| `#synth.polarity` | Timing arc polarity, either positive or negative. |
| `#synth.linear_timing_arc` | Simplified linear timing arc. |
| `#synth.mapping_cost` | Area and timing cost used by technology mapping and cut rewriting. |

## Operation reference

::: {.op-index dialect="synth"}
:::

The operation index includes the logic nodes and the pattern and yield
operations used to describe candidate replacements.

## Transformations and conversions

### Conversion Passes

| Pass | What it does |
| --- | --- |
| `convert-comb-to-synth` | Lowers Comb operations to Synth operations, usually toward AIG form. |
| `convert-synth-to-comb` | Lowers Synth operations back to Comb, mainly for verification of post-synthesis results. |

`convert-comb-to-synth` has options for additional legal Comb operations,
forcing AIG-only lowering, and controlling how many unknown bits to emulate in
table lookup lowering.

### Synth Transform and Analysis Passes

| Pass | What it does |
| --- | --- |
| `synth-test-priority-cuts` | Tests priority-cut enumeration for synthesis. |
| `synth-tech-mapper` | Performs technology mapping with cut rewriting, NPN forms, and area/timing strategy. |
| `synth-generic-lut-mapper` | Maps logic to generic K-input LUTs represented with `comb.truth_table`. |
| `synth-lower-variadic` | Lowers variadic operations to binary operations, optionally using timing-aware balancing. |
| `synth-lower-word-to-bits` | Lowers multi-bit and-inverter operations to single-bit operations. |
| `synth-print-longest-path-analysis` | Reports longest-path timing information through Synth/AIG logic. |
| `synth-print-resource-usage-analysis` | Reports local and hierarchical resource usage. |
| `synth-aiger-runner` | Exports to AIGER, runs an external solver, and imports the result. |
| `synth-abc-runner` | Runs ABC over AIGER files as a wrapper around the AIGER runner. |
| `synth-structural-hash` | Performs structural hashing and synthesis-aware CSE. |
| `synth-maximum-and-cover` | Collapses single-fanout and-inverter nodes into users where profitable. |
| `synth-sop-balancing` | Uses sum-of-products balancing for delay optimization. |
| `synth-exact-synthesis` | Searches for implementations of small `comb.truth_table` operations. |
| `synth-functional-reduction` | Uses simulation and SAT solving to prove equivalent values and materialize `synth.choice`. |

### Pipeline definitions in the source

The source defines two pipeline registrations. A driver must call
the registration function to expose these names. The `circt-opt`
build used here exposes the individual passes but not these two
pipeline flags:

| Pipeline | Purpose |
| --- | --- |
| `synth-comb-lowering-pipeline` | Default pipeline for lowering Comb-oriented logic toward Synth. |
| `synth-optimization-pipeline` | Default AIG optimization pipeline. |

The optimization pipeline can lower word-level logic to bits, lower variadic
ops, run structural hashing, run maximum-and-cover, optionally run SOP
balancing, optionally run functional reduction, and optionally run ABC.

## Read the return path

```bash
circt-opt either-synth.mlir --convert-synth-to-comb
```

In this example the result uses XOR with a true constant to express
each inversion and `comb.and` for the binary node. It does not
recreate the original `comb.or`. Converting back to a dialect is
not an undo operation. This is a reason to use equivalence checking
instead of comparing files line by line.

For a larger circuit, decide which measurement you want before
choosing a rewrite. Structural hashing shares identical logic;
functional reduction can identify expressions that behave the same
despite different structure. Sharing may reduce node count while
increasing the load on a signal. A timing-driven mapping decision
can therefore disagree with a minimum-node decision.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Synth/Synth.td)
- [Basic Boolean conversions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/CombToSynth/comb-to-aig.mlir)
- [How the resource report is calculated](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/Synth/Analysis/ResourceUsageAnalysis.cpp)
- [Equivalence testing at larger widths](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/circt-synth/comb-lowering-add.mlir)
- [Source-level pipeline registration and ordering](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/Synth/Transforms/SynthesisPipeline.cpp)
- [Available transformation options](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Synth/Transforms/SynthPasses.td)
