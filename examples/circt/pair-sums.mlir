hw.module @PairSums(in %rows: !hw.array<2xi8>,
                    in %cols: !hw.array<3xi8>,
                    out sums: !hw.array<2xarray<3xi8>>) {
  %all = msft.systolic.array [%rows : 2 x i8] [%cols : 3 x i8]
      pe (%r, %c) -> (i8) {
    %v = comb.add %r, %c : i8
    msft.pe.output %v : i8
  }
  hw.output %all : !hw.array<2xarray<3xi8>>
}
