# Tooling

MLIR tooling is the collection of command-line tools, generated documentation,
test utilities, and project-specific drivers used to inspect and transform IR.
Tooling is how most people first learn what a dialect or pass actually does.

The intuitive model is: **tooling turns MLIR from a library into something you
can experiment with, test, debug, and explain**.

## Supporting Concepts

```text
Tooling
├── mlir-opt
├── mlir-translate
├── Dialect-Specific Tools
├── Pass Flags
├── Pipeline Strings
├── Split Input Files
├── FileCheck
├── Expected Diagnostics
├── IR Printing
├── Crash Reproducers
├── Generated Documentation
└── Build Integration
```

## mlir-opt

`mlir-opt` is the main tool for running MLIR passes over MLIR input. It reads
IR, applies a pass or pipeline, and prints the result.

Example:

```bash
mlir-opt input.mlir --canonicalize
```

For learning MLIR, `mlir-opt` is essential. It lets you take a small piece of
IR, run one pass, and see what changed.

## mlir-translate

`mlir-translate` translates between MLIR and other representations. Common uses
include translation to or from LLVM IR, SPIR-V, or other textual/binary formats
depending on which translations are registered in the build.

Where `mlir-opt` transforms MLIR to MLIR, `mlir-translate` often crosses a
format boundary.

## Dialect-Specific Tools

Many MLIR projects provide their own tools. These tools register project
dialects and passes, then expose pipelines relevant to that project.

Examples in the broader ecosystem include tools for Torch-MLIR, IREE, CIRCT,
StableHLO, and other projects. The exact executable names vary, but the pattern
is common: project-specific tools build on MLIR infrastructure while registering
their own dialects and pipelines.

## Pass Flags

Individual passes are often exposed as command-line flags:

```bash
mlir-opt input.mlir --cse --canonicalize
```

This is convenient for short experiments. For larger pipelines, the structured
`--pass-pipeline` form is usually clearer because it controls nesting.

## Pipeline Strings

Pipeline strings describe nested pass pipelines:

```bash
mlir-opt input.mlir --pass-pipeline='builtin.module(func.func(canonicalize,cse))'
```

Learning to read these strings is a practical skill. They reveal which operation
scope each pass runs on and in what order.

## Split Input Files

MLIR tests often contain multiple test cases in one file separated by split
markers:

```text
// -----
```

Tools can process each chunk independently. This keeps related tests together
without forcing every case into a separate file.

## FileCheck

`FileCheck` verifies textual output using patterns. It is widely used in LLVM
and MLIR tests.

Example idea:

```text
// CHECK: arith.addi
```

The test does not need to match the entire output. It checks the important
features of the transformed IR.

## Expected Diagnostics

MLIR tests can verify diagnostics. This is important for parsers, verifiers, and
passes that are supposed to reject invalid IR.

An invalid test is successful when the expected error appears. This is how
dialects test that their verifier catches bad operation instances.

## IR Printing

IR printing options help debug pipelines by printing IR before or after passes.
This is often the fastest way to locate where a transformation changed the IR.

For large pipelines, printing after every pass can be noisy. A more focused
approach is to print around a suspected pass or filter by operation.

## Crash Reproducers

Crash reproducers record the pipeline and IR needed to reproduce a failure. They
are useful when a compiler crashes deep inside a transformation.

A reproducer should make the failure independent of the original frontend or
large input program.

## Generated Documentation

Many dialect and pass documents are generated from TableGen definitions. This
generated documentation is often the most direct way to list operations,
attributes, types, traits, interfaces, and passes.

When studying a dialect, generated docs answer:

```text
Dialect Questions
├── What operations exist?
├── What types and attributes exist?
├── What traits and interfaces are declared?
├── What syntax examples are provided?
└── What passes are registered?
```

## Build Integration

MLIR tools are built through CMake and linked with dialect, conversion, and pass
registration libraries. If a tool does not recognize an operation or pass, the
problem may be that the dialect or pass was not registered into that executable.

This is a common beginner issue: the IR may be valid for a dialect, but the tool
being used does not know that dialect.

## Example Workflow

```bash
mlir-opt example.mlir --verify-diagnostics
mlir-opt example.mlir --canonicalize
mlir-opt example.mlir --pass-pipeline='builtin.module(func.func(cse,canonicalize))'
```

The first command tests expected errors. The second runs one cleanup pass. The
third runs a nested pipeline over functions.

## Common Mistakes

Do not assume every MLIR build registers every dialect and pass in every tool.

Do not test transformations by comparing entire output files when a focused
`FileCheck` pattern would be more stable.

Do not ignore command-line pipeline nesting. Tool behavior often depends on
where a pass is anchored.

## Related Concepts

Tooling connects to [Pass Pipeline](pass-pipeline.md), [Pass](pass.md),
[Verification](verification.md), [Parsing And Printing](parsing-and-printing.md),
[Custom Assembly Syntax](custom-assembly-syntax.md), and [Source Map](source-map.md).
