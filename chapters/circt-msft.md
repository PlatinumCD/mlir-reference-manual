# CIRCT `msft` Dialect

A tile contains two copies of the same memory. The implementation
team asks you to place a bank of the **second** copy at a particular
FPGA site. Where do you put that information? An attribute on the
memory definition would apply to both copies. A string containing a
guessed Verilog name may stop matching after the exporter renames an
instance.

`msft` lets you attach a physical constraint to an occurrence in a
hardware hierarchy and keep the target symbolic until export. It
also provides constructs for generating repeated hardware. These two
uses meet in a large array: a short description can generate many
copies of a processing element, and only some of those copies may
need special placement.

## Constrain one occurrence

[tile.mlir](../examples/circt/tile.mlir) contains a declaration of
`@Ram` and two instances named `a` and `b`. The memories are empty
at this level so we can focus on their identities. Think of
`memBank2` as a vendor-specific name inside an external component.

```mlir
hw.module.extern @Ram()
hw.module @Tile() {
  hw.instance "a" sym @a @Ram() -> ()
  hw.instance "b" sym @b @Ram() -> ()
}
msft.instance.hierarchy @Tile {
  msft.instance.dynamic @Tile::@b {
    msft.pd.location M20K x: 8 y: 19 n: 1 path: "|memBank2"
  }
}
```

There are three different names in the annotation:

- `@Tile` is the hardware module at which the path begins.
- `@Tile::@b` names an inner symbol in that module, not the global
  definition `@Ram`.
- `|memBank2` is a suffix below the boundary of what the IR knows.
  The downstream tool must recognize it. CIRCT cannot validate the
  internals of an opaque memory from this declaration.

```bash
circt-opt examples/circt/tile.mlir --msft-lower-instances -o paths.mlir
circt-opt paths.mlir --msft-export-tcl='tops=Tile tcl-file=locations.tcl' \
  --export-verilog -o /dev/null
```

First find `hw.hierpath @instref [@Tile::@b]` in `paths.mlir`.
The location now refers to that symbol rather than living in a
nested dynamic instance. In the second command `-o /dev/null`
discards the final MLIR dump. The exporter prints a combined stream;
look for the section marked `locations.tcl`. It contains:

```tcl
proc Tile_config { parent } {
  set_location_assignment M20K_X8_Y19_N1 -to $parent|b|memBank2
}
```

The output still declares **both** memories in Verilog. Only `b`
appears in the placement command. Replace `@Tile::@b` by
`@Tile::@a` and repeat. The target path changes while the circuit
does not. Neither run proves that this device has an M20K at those
coordinates, that the bank exists, or that the placement meets
timing. Those checks belong to the physical design tools.

## How much hardware does a short loop describe?

[pair-sums.mlir](../examples/circt/pair-sums.mlir) illustrates the
other reason to encounter `msft`. Give two row values and three
column values to one processing-element description:

```mlir
hw.module @PairSums(in %rows: !hw.array<2xi8>,
                    in %cols: !hw.array<3xi8>,
                    out sums: !hw.array<2xarray<3xi8>>) {
  %all = msft.systolic.array [%rows : 2 x i8] [%cols : 3 x i8]
      pe (%r, %c) -> (i8) {
    %v = comb.add %r, %c : i8
    msft.pe.output %v : i8
  }
  hw.output %all : !hw.array<2xarray<3xi8>>
}
```

At row indices 0 and 1 let the values be 2 and 5. At column indices
0, 1 and 2 let them be 10, 20 and 30. The six sums, indexed by row
and column, are:

| | Column 0 | Column 1 | Column 2 |
|:--|--:|--:|--:|
| Row 0 | 12 | 22 | 32 |
| Row 1 | 15 | 25 | 35 |

```bash
circt-opt examples/circt/pair-sums.mlir --msft-lower-constructs
```

Count the `comb.add` operations before further optimization. There
are six. The operation replicates a region across a grid; it does
not schedule one adder for six successive cycles. Nor does the word
“systolic” insert registers into this particular body. If the
processing element must take a clock cycle, model its state
explicitly. This is a resource decision, not just compact syntax.

## Types, Attributes, and Interfaces

The `msft` dialect does not define custom types in this revision. Its operations use existing CIRCT and MLIR types, especially `hw` arrays, integer types, and `!seq.clock`.

It defines physical-design attributes:

- `#msft.physloc<...>` describes one physical primitive location. It stores a primitive type plus X, Y, and number coordinates.
- `#msft.physical_bounds<...>` describes an inclusive rectangular physical region using X and Y ranges.
- `#msft.location_vec<...>` stores one optional location per bit of a hardware type. It is used by register placement because each bit of a register may have its own physical location.

The primitive-type enum is `PrimitiveType`, with current values `M20K`, `DSP`, and `FF`. These correspond to FPGA memory blocks, DSP blocks, and flip-flops in the supported physical-design model.

The dialect also defines two operation interfaces.

`DynInstDataOpInterface` marks an operation as carrying data associated with a dynamic instance path. It provides a method for discovering the top module to which the data applies.

`UnaryDynInstDataOpInterface` is for annotations that refer to one `hw.hierpath`. It verifies that an operation either lives inside a `msft.instance.dynamic` before lowering or has a global `hw.hierpath` reference after lowering, but not both.

## Operation reference

::: {.op-index dialect="msft"}
:::

### High-Level Hardware Constructs

`msft.systolic.array` models a row/column broadcast systolic array. It takes an array of row inputs and an array of column inputs. Its region describes one processing element, with one row value and one column value as arguments. The result is a matrix, represented as an `hw` array of `hw` arrays.

This operation is not a graph region. The processing-element body is feed-forward, and lowering clones the body for each row/column pair.

`msft.pe.output` terminates the processing-element region of `msft.systolic.array`. It yields the output value for one processing element.

`msft.hlc.linear` models a linear, feed-forward datapath that can be pipelined. It has a clock operand, produces one or more results, and contains a single-block datapath region. The verifier only allows `hw`, `comb`, and `msft` dialect operations inside the datapath.

`msft.output` terminates `msft.hlc.linear` regions and returns values from MSFT region constructs.

### Dynamic Instance Hierarchy

`msft.instance.hierarchy` is the root of a dynamic instance hierarchy. It names the top hardware module and can optionally name a particular instance of that top module. Dynamic instance operations live inside its region.

`msft.instance.dynamic` represents one instance in a hierarchy path. It uses an `hw` inner reference such as `@module::@inst`. Dynamic instances can nest, building a path through the design. During lowering, this path becomes an `hw.hierpath`.

`msft.instance.verb_attr` attaches an arbitrary name/value assignment to a dynamic instance. In the Quartus Tcl exporter, it becomes a `set_instance_assignment` command.

These operations are useful because placement annotations often need to refer to an instance path without requiring every static instance operation to carry a back-pointer attribute from the beginning.

### Physical-Design Operations

`msft.physical_region` declares a named physical region at module scope. It stores one or more `#msft.physical_bounds` rectangles.

`msft.pd.location` assigns one physical location to a dynamic instance or to an entity under that instance. It can include a `path` string for a subpath inside an external module or primitive.

`msft.pd.reg_location` assigns per-bit locations to a register. It uses `#msft.location_vec` syntax, where `*` means that no location is specified for that bit.

`msft.pd.physregion` assigns an instance to a named `msft.physical_region`. The Tcl exporter turns this into placement-region, reservation, core-only, and region-name assignments.

`msft.pd.multicycle` records a multicycle timing constraint from one register path to another. The source and destination are `hw.hierpath` symbols, and the cycle count must be at least one. The operation checks that the source and destination paths belong to the same top module.

## Transformations and conversions

The dialect has three MSFT-owned passes.

`msft-lower-constructs` lowers high-level MSFT constructs. In this revision, it marks `msft.systolic.array` illegal and rewrites it. The pass extracts each row input with `hw.array_get`, extracts each column input with `hw.array_get`, clones the processing-element region for every row/column pair, collects each `msft.pe.output` value, and builds the resulting matrix with `hw.array_create`. It also preserves useful name hints by suffixing cloned operation names with row and column indices.

`msft-lower-instances` lowers dynamic instance hierarchy structure into `hw.hierpath` symbols. It walks `msft.instance.hierarchy` regions in post-order so nested `msft.instance.dynamic` ops are processed before their parents. If a dynamic instance contains operations using `DynInstDataOpInterface`, the pass creates a unique `hw.hierpath` such as `@instref`, moves the annotation operations to the hierarchy root, sets their path reference, and erases the dynamic instance.

`msft-export-tcl` emits Tcl from MSFT physical-design annotations. It groups dynamic-instance data by top module and optional instance name, writes Tcl into `emit.file` and `sv.verbatim` operations, then removes MSFT physical-design operations. It handles `msft.pd.location`, `msft.pd.reg_location`, `msft.pd.physregion`, `msft.pd.multicycle`, `msft.instance.verb_attr`, `msft.instance.hierarchy`, and `msft.physical_region`. The pass depends on `emit`, `hw`, and `sv`.

There is no separate general CIRCT conversion pass for the MSFT dialect in this revision. The conversion story is internal to those MSFT passes: high-level constructs lower to `hw`, dynamic instances lower to `hw.hierpath`, and physical-design annotations lower to Tcl emission plus removal.

## Inspect constraints after a structural change

When a design is replicated, first decide whether the constraint
belongs to the **definition**, to **each** generated copy, or to
**one** occurrence. When a hierarchy is flattened, inspect the
resolved path before exporting Tcl. A stale inner symbol can be
diagnosed in IR, while a misspelled opaque suffix may survive until
the vendor flow. Keep those checks separate from functional tests:
all six sums could be correct even if the wrong block was constrained.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/MSFT/MSFT.td)
- [Nested instance references and Tcl output](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/MSFT/dynamic_instance.mlir)
- [Expanding a two-by-three array](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/MSFT/constructs.mlir)
- [How paths are constructed](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/MSFT/Transforms/MSFTLowerInstances.cpp)
- [Rendering physical constraints](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Dialect/MSFT/ExportQuartusTcl.cpp)
