module tb;
  logic [7:0] x;
  logic x_valid, y_ready;
  wire [7:0] y;
  wire x_ready, y_valid;
  integer i;
  Increment dut(.*);

  initial begin
    for (i = 0; i < 1024; i = i + 1) begin
      {x_valid, y_ready, x} = i[9:0];
      #1;
      if (x_ready !== y_ready || y_valid !== x_valid)
        $fatal(1, "handshake mismatch at %0d", i);
      if (y_valid && y !== x + 8'd1)
        $fatal(1, "incorrect payload for %0d", x);
    end
    $display("PASS: all 1024 input combinations");
    $finish;
  end
endmodule
