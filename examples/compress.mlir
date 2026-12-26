func.func @avx512_mask_compress(
    %k: vector<16xi1>,
    %a: vector<16xf32>) -> vector<16xf32> {
  %0 = x86.avx512.mask.compress %k, %a
      constant_src = dense<5.0> : vector<16xf32> : vector<16xf32>
  func.return %0 : vector<16xf32>
}
