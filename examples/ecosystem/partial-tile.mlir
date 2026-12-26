func.func @tail(%dst: memref<6xi32>) {
  pcf.generic scope(#pcf.sequential)
      execute(%tile = %dst)[%worker: index, %count: index]
          : (!pcf.sref<6xi32, #pcf.sequential>) -> (memref<6xi32>) {
    %data = arith.constant dense<[21, 22, 23, 24]> : vector<4xi32>
    pcf.write_slice %data into %tile[4] [2] [1]
        : vector<4xi32> into !pcf.sref<6xi32, #pcf.sequential>
    pcf.return
  }
  return
}
