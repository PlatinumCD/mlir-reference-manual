# StableHLO `check` Test Dialect

You run the same calculation twice and get `1.0` and `1.00000012`.
Did the implementation lose accuracy? Printing more digits reveals a
difference but does not tell you whether it is acceptable. To turn this
observation into a regression test, choose what to compare and how much
error the computation permits.

StableHLO's **test** dialect adds expectations to programs run by the
[reference interpreter](stablehlo-interpreter.md). A check observes
values and reports a mismatch. It does not return a Boolean for the
program to branch on. It is not part of the portable StableHLO operation
set, and there is no ordinary deployment pass that turns these expectations
into device instructions. Keep them in your test inputs.

There is also an [IREE `check` dialect](iree-check.md). Even
`check.expect_eq_const` has a different spelling for its operands in
the two tools. Identify the driver that is supposed to read the file
before you debug a parser error.

## One representable step

The two constants in [one-step.mlir](../examples/ecosystem/one-step.mlir)
give us a controlled error. Hexadecimal literals here specify exact
`f32` bit patterns, not integers to be converted to floating point.

```mlir
func.func @main() -> tensor<2xf32> {
  %ref = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %x = stablehlo.constant dense<[0x3F800001, 0x40000001]> : tensor<2xf32>
  check.expect_close %x, %ref, max_ulp_difference = 1,
      min_ulp_difference = 1 : tensor<2xf32>, tensor<2xf32>
  check.expect_almost_eq %x, %ref, tolerance = 0.000001 : tensor<2xf32>
  return %x : tensor<2xf32>
}
```

```bash
stablehlo-opt examples/ecosystem/one-step.mlir
stablehlo-translate --interpret examples/ecosystem/one-step.mlir
```

The first command parses and prints the test. Only the second executes
it. It prints a tensor containing `[1.00000012, 2.00000024]`.
Why do both checks pass?

* The `f32` encoding of 1 is `0x3F800000`. The next larger value is
  `0x3F800001`. The gap is about `0.0000001192`.
* The encoding of 2 is `0x40000000`. One step up gives `0x40000001`.
  The gap is now about `0.0000002384`, twice as wide.
* Both distances are **one representable step**, also called one unit
  in the last place (ULP) here. Both absolute errors are smaller than
  `0.000001`. The two expectations agree for different reasons.

Change only the absolute tolerance to `0.00000015`. The first element
still fits; the second does not. Conversely, replace the second input
pattern with `0x40000000`. This makes that element **exact**, but the
first check now fails: the minimum permitted distance in this deliberately
strict experiment is one. For an ordinary test that allows exact results,
omit `min_ulp_difference` or set it to zero.

The interpreter may terminate with an error on a failed expectation.
Run negative cases separately so that the first mismatch does not obscure
the other experiment. Do not use the number of printed decimal digits
as a substitute for the bounds on the operation.

## Operation reference

::: {.op-index dialect="stable.check"}
:::

| Question | Operation to use | Detail worth checking |
|---|---|---|
| Is this the expected integer tensor? | `check.expect_eq` or `check.expect_eq_const` | The constant form embeds the expected elements. The two-operand form can compare different computations. |
| Is the absolute numerical error small enough? | `check.expect_almost_eq` or `check.expect_almost_eq_const` | For finite real inputs the reference implementation compares absolute difference against one tolerance, not a percentage. |
| Is the rounding error small in the chosen format? | `check.expect_close` | The upper and lower ULP bounds are inclusive. Use matching element formats. |
| Is the recorded intermediate the one I expected? | `check.expect_serialized_eq` | Supply a probe identifier and, for repeated observations, the intended occurrence. |

For complex numbers the approximate check tests the real and imaginary
components separately. The ULP check uses the larger component distance.
For non-finite real inputs, identical infinities and pairs of NaNs have
distance zero in the ULP implementation. Other non-finite mismatches
are assigned the largest unsigned 64-bit distance. A finite test alone
does not exercise those cases.

## Compare a recorded value with an independent answer

Suppose a long pipeline first diverges just after an addition. A probe
lets the interpreter write that result to disk. Comparing the file to
the very same computed value would check the recording path, but would
still pass if the program had subtracted instead of adding. In
[subtotal.mlir](../examples/ecosystem/subtotal.mlir) the answer is a
separate literal calculated by hand: `2 + 5 = 7` and `7 + 1 = 8`.

```mlir
func.func @sum_probe() {
  %a = stablehlo.constant dense<[2, 7]> : tensor<2xi32>
  %b = stablehlo.constant dense<[5, 1]> : tensor<2xi32>
  %s = stablehlo.add %a, %b : tensor<2xi32>
  %observed = interpreter.probe %s, probe_id = "subtotal" : tensor<2xi32>
  %expected = stablehlo.constant dense<[7, 8]> : tensor<2xi32>
  check.expect_serialized_eq %expected, probe_id = "subtotal" : tensor<2xi32>
  return
}
```

```bash
out=$(mktemp -d)
stablehlo-translate --interpret --probe-output-dir="$out" \
  examples/ecosystem/subtotal.mlir
cat "$out/index.csv"
```

The index records `subtotal`, `tensor<2xi32>` and a path to a NumPy
array. Use a fresh directory for each experiment. The check reads the
matching record, checks the type and compares elements. If it cannot
find a record, start with the probe ID, directory and occurrence. If
it finds the correct record but reports a different element, inspect
the computation feeding the probe. The function has no returned values;
there is no final result tensor to print in this case.

## Keep the test out of the exported program

The checks here belong to the interpreter driver. When a test fails,
reduce the program to the smallest input that still distinguishes the
two answers. Preserve the expected value and tolerance in that test.
Export the actual computation separately, then compare its outputs
in the destination system's own harness. That keeps the numerical
requirement explicit without making your deployment depend on a test
dialect.

## Sources and tests

- [Dialect definitions](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/CheckOps.td)
- [Interpreter implementation, ULP distances and serialized equality](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/CheckOps.cpp)
- [Floating-point tolerance in the reference evaluator](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/reference/Element.cpp#L160)
- [Interpreter expectations](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/interpret/check.mlir)
- [Checking saved tensors](https://github.com/openxla/stablehlo/blob/ca898598a8bb53e81d6b79b81b8cfb2ebf78d2d3/stablehlo/tests/interpret/probe.mlir)
