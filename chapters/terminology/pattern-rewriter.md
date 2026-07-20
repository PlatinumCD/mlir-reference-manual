# Pattern Rewriter

The pattern rewriter is the API used to modify IR during pattern application.
It keeps the rewrite driver informed while operations, values, blocks, and
regions change.

The intuitive model is: **the pattern rewriter is the safe editing tool for IR
rewrites**.

## Supporting Concepts

```text
Pattern Rewriter
├── Insertion Point
├── Operation Creation
├── Operation Replacement
├── Operation Erasure
├── Value Replacement
├── Block And Region Updates
├── Listener Notifications
├── Transaction-Like Root Updates
└── Legality With Driver
```

## Insertion Point

The insertion point controls where new operations are created. A pattern may
insert before the root operation, after a value, at the start of a block, or at
the end of a block.

Bad insertion points can create invalid IR, such as operations after a
terminator or uses before definitions.

## Operation Creation

The rewriter creates new operations through builder-like APIs. New operations
must have valid operands, attributes, regions, result types, and locations.

## Operation Replacement

Replacing an operation usually means replacing its results with other values
and erasing the old operation.

```text
replace op result %old with %new
update all users of %old
erase old op if safe
```

This is one of the most common rewrite actions.

## Operation Erasure

An operation can be erased when it has no required uses and no side effects
that must be preserved. The rewriter notifies the driver that the operation is
gone.

## Value Replacement

The rewriter can replace all uses of a value or a subset of uses. Value
replacement must obey dominance and type rules.

## Block And Region Updates

Some rewrites modify control structure. They may split blocks, inline regions,
move blocks, or replace region bodies. These edits are more delicate than local
operation replacement because they affect dominance and terminators.

## Listener Notifications

Rewrite drivers and analyses may track IR changes. The rewriter provides
notifications so the driver knows which operations were created, erased, or
modified.

## Transaction-Like Root Updates

Some APIs support modifying an operation in place while notifying the driver.
This is safer than directly mutating an operation behind the driver's back.

## Legality With Driver

In dialect conversion, the rewriter also cooperates with legality and type
conversion infrastructure. It may need to replace operations with converted
values, update block signatures, or insert materializations.

## Example

```text
Pattern sees: %0 = arith.addi %x, %zero : i32
Rewriter does:
  replace %0 with %x
  erase arith.addi
```

The pattern rewriter performs the actual IR edits.

## Common Mistakes

Do not use raw operation mutation when the rewrite driver expects rewriter
notifications. Do not erase an operation before replacing its uses. Do not
insert operations where their operands are not visible.

## Related Concepts

The pattern rewriter connects to [Rewrite Pattern](rewrite-pattern.md),
[Operation](operation.md), [Value](value.md), [Block](block.md),
[Region](region.md), and [Dialect Conversion](dialect-conversion.md).
