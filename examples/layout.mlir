module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i32>} {
  func.func @width() -> index {
    %w = index.sizeof
    return %w : index
  }
}
