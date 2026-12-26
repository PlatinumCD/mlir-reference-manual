module tb;
  logic [7:0] base, delta;
  wire [9:0] full;
  wire [7:0] low;
  integer b, d, expected;
  Offset dut(.*);

  initial begin
    for (b = 0; b < 256; b = b + 1)
      for (d = -128; d < 128; d = d + 1) begin
        base = b; delta = d; expected = b + d;
        #1;
        if ($signed(full) !== expected || low !== expected[7:0])
          $fatal(1, "base=%0d delta=%0d full=%0d low=%0d",
                 b, d, $signed(full), low);
      end
    $display("PASS: 65536 signed offsets and low bytes");
    $finish;
  end
endmodule
