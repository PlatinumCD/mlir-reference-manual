# CIRCT `rtgtest` Dialect

In [RTG](circt-rtg.md), choosing a number is a generator decision.
Adding that number to a register is an instruction in the program
being generated. How can a general-purpose generator know what an
instruction looks like, which operands it writes or how to print it?

`rtgtest` is CIRCT's small **test target** for that boundary. It
offers a RISC-V-style vocabulary, register attributes and test
operations for exercising the generator. It is not a general compiler
backend or a processor model. We can nevertheless assemble and run
the particular integer instructions in this example.

## Follow a live register through three instructions

[dependency.mlir](../examples/circt/dependency.mlir) contains a
directed test. There is no random choice of constants. We want one
temporary to survive until the last instruction, so we can check
that register assignment respects that dependency.

```mlir
rtg.test @dependency() {
  %zero = rtg.constant #rtgtest.zero
  %dest = rtg.constant #rtgtest.a0
  %tmp = rtg.virtual_reg [#rtgtest.t0, #rtgtest.t1]
  %seven = rtg.constant 7 : i12
  %six = rtg.constant 6 : i12
  rtgtest.addi %tmp, %zero, %seven
  rtgtest.addi %dest, %tmp, %six
  rtgtest.add %dest, %dest, %tmp
}
```

The first important distinction is between a value representing a
**register name** and the contents of that register. `%dest` is an
SSA value computed once, by `rtg.constant`. It designates `a0`. The
generated program writes `a0` twice. Reusing the same register
designation does not redefine an MLIR SSA result.

The second distinction is between fixed and virtual registers.
`%zero` names the register that reads as zero. `%tmp` needs a
register, but either `t0` or `t1` would do. The constraint is
expressed before the final spelling is known.

```bash
circt-opt examples/circt/dependency.mlir \
  --rtg-emission-pipeline='split-output=false path=./trial.s' -o emitted.mlir
```

Find the concrete register constants inside `emit.file` in
`emitted.mlir` and compare them with `trial.s`. In this build
the temporary was assigned `t0`:

```asm
addi t0, zero, 7
addi a0, t0, 6
add a0, a0, t0
```

| After instruction | Temporary | `a0` | Why the temporary is still needed |
|--:|--:|:--|:--|
| 1 | 7 | Unspecified | The next instruction reads it. |
| 2 | 7 | 13 | The final instruction also reads it. |
| 3 | 7 | 20 | No subsequent use in this program. |

If the second instruction overwrote the temporary with 13 instead
of keeping it distinct from the destination, the last addition
could compute 26. Looking only at the number of instructions would
not reveal the mistake. You need the **source and destination roles**
of the operands. Those roles and the assembly formats come from
the target's operation definitions.

## Run the emitted fragment

`trial.s` contains the instructions but no process entry point or
exit. [exit.S](../examples/circt/exit.S) supplies a minimal Linux
entry point. It includes `trial.s`, leaves the result in `a0` and
exits using that register as the process status. With GNU RISC-V
cross-binutils and QEMU user-mode installed, run the following in
a shell from the manual root:

```bash
riscv64-linux-gnu-as -I. -o trial.o examples/circt/exit.S
riscv64-linux-gnu-ld -o trial trial.o
status=0
qemu-riscv64 ./trial || status=$?
printf 'result = %s\n' "$status"
```

Expect `result = 20`. The nonzero exit is intentional. Only the
low eight bits of a Linux process status are observable this way,
so this harness is suitable for these small results, not a general
register comparison tool.

Now regenerate `trial.s` using the seed-1 command in the RTG chapter.
Reassemble and relink: the expected result is 42. Running the old
executable without rebuilding would still report 20. This separates
four possible failure points: generating the wrong instructions,
printing them incorrectly, assembling an old file, or executing them
with the wrong initial state.

## Read a target operation definition

Change `%seven` to `rtg.constant 7 : i8`. Seven fits in eight bits,
but `rtgtest.addi` requires an `i12` operand. The parser reports the
inconsistent type at the use and points to the earlier definition.
An instruction field has a specified width, not merely a range of
values that might fit.

This dialect also provides register-register operations, immediate
forms, loads, stores, labels, jumps and branches. Do not infer that
every operation is an instruction. `rtgtest.get_hartid` obtains the
hardware-thread identifier from a generator CPU resource.
`rtgtest.constant_test` exercises constant folding and
`rtgtest.implicit_constraint_op` exercises constraint materialization.
These helpers are for testing the generator itself.

## Which pipeline owns the work?

There is no separate target optimization pipeline to run here.
The generic `rtg` emission pipeline organizes output files, assigns
registers, resolves labels, inlines test bodies and prints assembly
using the target's interfaces. For a new target, check operand
roles, immediate widths and assembly spelling with a directed case
like this before adding random instruction selection. A seed is
useful only after the emitter can represent the intended program.

## Operation reference

::: {.op-index dialect="rtgtest"}
:::

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/RTGTest/IR/RTGTest.td)
- [The test dialect’s scope](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/RTGTest/IR/RTGTestDialect.td)
- [Register roles and instruction encodings](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/RTGTest/IR/RTGTestOps.td)
- [CPU, register and instruction syntax](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTGTest/IR/basic.mlir)
- [Final register allocation and assembly](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/RTG/Transform/emission-pipeline.mlir)
- [Register allocation interface tests](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/unittests/Dialect/RTGTest/RegisterAllocationInterfaceTest.cpp)
