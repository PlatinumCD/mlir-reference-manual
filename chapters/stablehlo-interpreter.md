# StableHLO `interpreter` Dialect

Your compiled model gives `[[11,22,33],[14,15,16]]`. You
expected `[[11,22,33],[14,25,36]]`. The first row is perfect.
Did the compiler broadcast the wrong bias into the second row?
Did it index the sum incorrectly? Or did the program already
contain the error before compilation?

The StableHLO reference interpreter gives you a second way to
evaluate the **same input program**. Its small `interpreter`
dialect lets you observe intermediate values and run controlled
multi-process tests. These operations belong in the test copy
of the program. They are not part of the portable
[StableHLO](stablehlo-stablehlo.md) computation.

## Find the first difference

Start with [channel-bias.mlir](../examples/ecosystem/channel-bias.mlir).
The ordinary result tells us the test case reproduces the
intended calculation. To see **where** it differs from another
implementation, ask the instrumentation pass to insert probes:

```bash
dir=$(mktemp -d)
stablehlo-opt examples/ecosystem/channel-bias.mlir \
  --interpreter-instrument-with-probe -o "$dir/traced.mlir"
stablehlo-translate "$dir/traced.mlir" --interpret \
  --probe-output-dir="$dir" --interpreter-print-dense \
  --args='[dense<[[1., 2., 3.], [4., 5., 6.]]> : tensor<2x3xf32>, dense<[10., 20., 30.]> : tensor<3xf32>]'
cat "$dir/index.csv"
```

Look at `traced.mlir` before opening the files. The first
`interpreter.probe` sits after the broadcast and feeds the
addition. The second sits after the addition and feeds the
return. Each probe returns its operand unchanged so it can
occupy an existing edge in the [use-def chain](terminology/value.md).
With NumPy installed, inspect the saved tensors in this fresh
directory:

```bash
python3 -c 'import numpy as np, sys
for path in sys.argv[1:]:
    print(path, np.load(path).tolist())' "$dir"/*.npy
```

| Observation | Row 0 | Row 1 |
|---|---|---|
| Broadcast | `[10,20,30]` | `[10,20,30]` |
| Sum | `[11,22,33]` | `[14,25,36]` |

Now inspect the equivalent values in the other implementation.
If its first rows match but its **second broadcast row** is
`[10,10,10]`, the addition could be perfectly correct. Check
the column index of the bias load. If both broadcasts match,
compare the other input and the addresses used to write the
sum. A fused kernel might have no intermediate array to dump.
In that case expose the broadcast as a second function result
in a diagnostic variant and check whether the problem survives.

A probe records what the reference implementation did. It
doesn't tell you which side is right when a specification
allows several results, as in a floating-point reduction.
Keep the uninstrumented input for the actual backend and use
the same argument values and element types for both runs.

## Operation reference

::: {.op-index dialect="interpreter"}
:::

The `programs` attribute of `interpreter.run_parallel` holds a two-dimensional grid of function symbol references.

The dialect does not define custom public types in this revision. Its operations work with ordinary StableHLO tensor values, StableHLO tokens, tuples indirectly through surrounding StableHLO operations, and function symbol references. The runtime value model used by the interpreter is implemented in C++ classes such as `Tensor`, `Token`, `Tuple`, and `InterpreterValue`, not as separate MLIR types owned by the `interpreter` dialect.

## The interpreter's role

The StableHLO reference interpreter evaluates MLIR functions by tracking a mapping from SSA values to runtime values. Function arguments are mapped to input tensors, operations are visited in order, operands are looked up in the runtime map, and operation-specific evaluation code computes new runtime values for the results.

The implementation is intentionally written for readability. For example, an elementwise operation can allocate a result tensor, iterate over result indices, read elements from operand tensors, compute a new element, and write it into the result tensor. That style is slower than a production tensor runtime, but speed is not the main goal. The interpreter is a reference for what StableHLO means.

## `interpreter.run_parallel`

`interpreter.run_parallel` runs a two-dimensional grid of StableHLO processes. The dimensions are replicas and partitions. Its `programs` attribute is a two-dimensional array of function symbol references, where each entry names the function to execute for one process in the grid.

The operation has variadic inputs and variadic results. Because each function in the process grid can have a different signature, the operation flattens all process inputs into one operand list and flattens all process outputs into one result list. The order is row-major over the process grid: first replica 0 partition 0, then replica 0 partition 1, and so on.

The verifier checks several structural facts:

```text
programs must be non-empty
all rows of the programs grid must have the same size
every referenced function must exist
the number of operands must match the sum of all referenced function arguments
the number of results must match the sum of all referenced function results
infeed, if present, must be non-empty and reference valid functions
infeed functions must return exactly one tensor
```

At runtime, the evaluator builds a `ProcessGrid`, creates one `Process` for each replica and partition coordinate, and evaluates the referenced functions in a thread pool. This is how the reference interpreter tests collective and communication-like StableHLO behavior. Operations such as all-reduce, all-gather, send, receive, infeed, outfeed, replica ID, and partition ID need a notion of multiple processes to be meaningful.

Use `interpreter.run_parallel` when a StableHLO test needs to execute the same or different programs across a process grid. Do not use it as a general parallel programming abstraction. It is an interpreter support operation for reference testing, not a portable StableHLO computation operation.

## `interpreter.print`

`interpreter.print` prints a tensor value to stdout while the reference interpreter is running.

```mlir
interpreter.print %operand : tensor<i1>
```

It takes one tensor operand and produces no result. The evaluator prints the SSA value name followed by the tensor contents. This is useful when debugging small programs and trying to understand what the interpreter sees at a particular point.

For systematic capture, prefer a probe and a fresh output directory.

## `interpreter.probe`

`interpreter.probe` records a tensor value while preserving the value in the IR. It has the same operand and result type, so users of the original value can be rewired to use the probe result.

```mlir
%result = interpreter.probe %operand, probe_id = "probe0" : tensor<3xi32>
```

The operation writes the runtime tensor value to disk in NumPy `.npy` format. The output directory comes from the interpreter configuration, exposed by the translate tool through its probe output option. The interpreter also appends metadata to an index file so the serialized file can be associated with the original probe ID and tensor type.

`probe_id` should be unique for each probe operation in a module. A probe may execute more than once, especially inside loops or repeatedly called functions. In that case, each execution gets a separate serialized file. The implementation uses an increasing file ID for the actual filename, which avoids unsafe filenames even when the logical probe ID contains characters that would be awkward on a filesystem.

The evaluator adds the probe result to the interpreter scope with the same runtime value as the operand. That means `interpreter.probe` observes the value but does not change the program's dataflow semantics.

Use `interpreter.probe` when comparing the StableHLO reference interpreter against another runtime. A test can instrument intermediate values, run the interpreter to produce `.npy` files, run another backend, and compare the captured tensors.

## Probe Instrumentation Pass

The dialect registers one transformation pass:

```text
interpreter-instrument-with-probe
```

This is a `ModuleOp` pass that inserts `interpreter.probe` operations after suitable operations in a StableHLO program. The pass has one option:

```text
useDebugInfo
```

When `useDebugInfo` is false, generated probes use names such as `probe1`, `probe2`, and so on. When `useDebugInfo` is true and a result operation has a named location, the pass uses the location name as the base of the probe ID, then appends a numeric suffix.

The pass deliberately skips constants, operations with no results, and values that are not statically shaped ranked tensors. It only instruments tensor values whose element type is integer, floating-point, or complex. It does not instrument tokens, tuples, dynamically shaped tensors, string tensors, or operations with no tensor return values.

Instrumentation can be generated across a whole module, including operations nested inside regions such as `stablehlo.if` or `stablehlo.while`. That makes it practical to capture a broad trace of intermediate tensors.

## Interpreter API Flow

The public interpreter API can evaluate a parsed MLIR module with a list of runtime inputs. The configuration includes:

```text
probeInstrumentationDir
mainFunction
fallback
```

`mainFunction` selects the entry point. If a module has exactly one function and the default name `main` is used, the interpreter can use that single function even if its symbol name is different. The API validates that the number and types of runtime inputs match the selected entry function.

Before evaluation, the API may run supporting StableHLO pipelines. If the entry function has dynamic argument shapes, it uses the runtime input values to refine those shapes through the StableHLO remove-dynamism pipeline. If quantized types are present, it runs the StableHLO quantization lowering pipeline so the interpreter can evaluate primitive math instead of unsupported quantized constructs.

The fallback mechanism handles operations that are not matched by ordinary StableHLO interpreter kernels. The default fallback recognizes the `interpreter` dialect operations, including `print`, `probe`, and `run_parallel`. The command-line translate tool also installs a fallback for StableHLO's test `check` operations so interpreter tests can assert expected results.

## Two workers, two meanings

Run [replicas.mlir](../examples/ecosystem/replicas.mlir):

```mlir
func.func @id() -> tensor<ui32> {
  %id = stablehlo.replica_id : tensor<ui32>
  return %id : tensor<ui32>
}
func.func @main() -> (tensor<ui32>, tensor<ui32>) {
  %a, %b = "interpreter.run_parallel"() {
    programs = [[@id], [@id]]
  } : () -> (tensor<ui32>, tensor<ui32>)
  check.expect_eq_const %a, dense<0> : tensor<ui32>
  check.expect_eq_const %b, dense<1> : tensor<ui32>
  return %a, %b : tensor<ui32>, tensor<ui32>
}
```

```bash
stablehlo-translate examples/ecosystem/replicas.mlir \
  --interpret --interpreter-print-dense
```

Two rows of one function each mean two replicas with one
partition apiece. They return replica IDs 0 and 1. Change
`programs` to `[[@id, @id]]` and **also** change the second
expectation to zero. There are still two processes, but both
partitions now belong to replica 0. To distinguish them, query
`stablehlo.partition_id` instead and restore the second
expectation to 1. This is a simulated process grid, not a
measurement of two hardware devices.

### Turning an observation into a test

The six operations in StableHLO's
[test-only `check` dialect](stablehlo-check.md)
are helpers for this driver. They are unrelated to the
[IREE dialect with the same namespace](iree-check.md).

- `check.expect_eq_const` compares a tensor to a literal;
  `check.expect_eq` compares two computed tensors. Use these
  for the IDs above.
- `check.expect_almost_eq_const` and `check.expect_almost_eq`
  permit an approximate comparison with a literal or another
  value. Read the implementation's tolerance before depending
  on it.
- `check.expect_close` expresses floating-point error bounds in
  units of representable steps, or ULPs. A one-step difference
  near a large value need not be small in absolute units.
- `check.expect_serialized_eq` compares against a saved value
  identified by a probe ID. Use the index to confirm you picked
  the intended execution of the right probe.

After isolating a discrepancy, keep the smallest case that
distinguishes the two behaviors. The grid example needs no
model weights, no physical replicas and no arithmetic: changing
one pair of brackets tests the interpretation of the process
coordinates directly.

## Sources and tests

- [Dialect definitions](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/reference/InterpreterOps.td)
- [Where the automatic pass can place probes](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/reference/InterpreterInstrumentWithProbe.cpp)
- [Serialized-value checks](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/interpret/probe.mlir)
- [Replica grid test](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/interpret/replica_id.mlir)
- [Partition grid test](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/interpret/partition_id.mlir)
