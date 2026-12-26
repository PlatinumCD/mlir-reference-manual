module tb;
  logic [3:0] a, b, c;
  wire [3:0] y;
  integer x, z, addend, expected;
  Mac dut(.a(a), .b(b), .c(c), .y(y));

  initial begin
    for (x = 0; x < 16; x = x + 1)
      for (z = 0; z < 16; z = z + 1)
        for (addend = 0; addend < 16; addend = addend + 1) begin
          a = x; b = z; c = addend;
          expected = (x * z + addend) % 16;
          #1;
          if (y !== expected[3:0])
            $fatal(1, "%0d * %0d + %0d: expected %0d, got %0d",
                   x, z, addend, expected, y);
        end
    $display("PASS: all 4096 triples");
    $finish;
  end
endmodule
