!bus = !axi4.port<
  addr_width = 32, data_width = 64,
  write_id_width = 4, read_id_width = 4, user_width = 0,
  windows = <<base = 0x0, last = 0xfff,
              burst_specs = <<fixed, len = 4>>>>,
  outstanding_writes = 4, outstanding_reads = 4>

hw.module @Link(in %clk: !seq.clock, in %other: !seq.clock,
                in %rst_n: i1) {
  %bus = axi4.abstract_manager %clk, %rst_n : !bus
  axi4.abstract_subordinate %clk, %rst_n, %bus
      concurrent_writes 4 concurrent_reads 4 : !bus
}
