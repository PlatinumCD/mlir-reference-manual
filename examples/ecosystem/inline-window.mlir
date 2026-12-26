util.func public @window(%base: !hal.buffer) -> !hal.buffer_view {
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %four = arith.constant 4 : index
  %f32 = arith.constant 553648160 : i32
  %dense = arith.constant 1 : i32
  %span = hal_inline.buffer.subspan<%base : !hal.buffer>[%c16, %c32] : !hal.buffer
  %v = hal_inline.buffer_view.create buffer(%span : !hal.buffer)[%c8, %c16]
      shape([%four]) type(%f32) encoding(%dense) : !hal.buffer_view
  util.return %v : !hal.buffer_view
}
