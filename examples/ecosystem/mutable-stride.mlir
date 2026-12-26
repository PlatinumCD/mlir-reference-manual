util.global private @width = 3 : i32
util.global private mutable @stride : i32
util.initializer {
  %n = util.global.load @width : i32
  %four = arith.constant 4 : i32
  %bytes = arith.muli %n, %four : i32
  util.global.store %bytes, @stride : i32
  util.return
}
util.func public @row_bytes() -> i32 {
  %size = util.global.load @stride : i32
  util.return %size : i32
}
util.func public @set_stride(%new: i32) {
  util.global.store %new, @stride : i32
  util.return
}
