llvm.func @tile_load(%ptr: !llvm.ptr<1>, %width: i32, %height: i32,
                     %pitch: i32, %x: i32, %y: i32) -> vector<8xi16> {
  %tile = xevm.blockload2d %ptr, %width, %height, %pitch, %x, %y
    <{elem_size_in_bits = 16 : i32, tile_width = 16 : i32,
      tile_height = 8 : i32, v_blocks = 1 : i32,
      transpose = false, pack_register = false,
      cache_control = #xevm.load_cache_control<L1uc_L2uc_L3uc>}>
    : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi16>
  llvm.return %tile : vector<8xi16>
}
