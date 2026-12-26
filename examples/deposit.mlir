emitc.include <"stddef.h">
emitc.include <"stdint.h">

emitc.func @deposit(%counts: !emitc.array<4xui32>, %slot: !emitc.size_t,
                    %delta: ui32) -> ui32 {
  %cell = emitc.subscript %counts[%slot] :
      (!emitc.array<4xui32>, !emitc.size_t) -> !emitc.lvalue<ui32>
  %before = emitc.load %cell : !emitc.lvalue<ui32>
  %after = emitc.add %before, %delta : (ui32, ui32) -> ui32
  emitc.assign %after : ui32 to %cell : !emitc.lvalue<ui32>
  emitc.return %before : ui32
}
