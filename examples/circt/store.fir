FIRRTL version 4.0.0
circuit Store:
  public module Store:
    input clk : Clock
    input addr : UInt<2>
    input data : UInt<8>
    input write : UInt<1>
    output q : UInt<8>

    smem cells : UInt<8>[4], undefined
    node ra = addr
    infer mport rd = cells[ra], clk
    connect q, rd
    when write:
      infer mport wr = cells[addr], clk
      connect wr, data
