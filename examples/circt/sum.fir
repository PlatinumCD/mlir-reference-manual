FIRRTL version 4.0.0
circuit Sum:
  public module Sum:
    input a : UInt<8>
    input b : UInt<8>
    output full : UInt<9>
    output wrapped : UInt<8>

    wire wide : UInt
    connect wide, add(a, b)
    connect full, wide
    connect wrapped, bits(wide, 7, 0)
