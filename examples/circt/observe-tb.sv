module tb;
  logic [7:0] a, b;
  wire [7:0] mask;
  Observe dut(.*);

  initial begin
    a = 8'h3c; b = 8'h35;
    #1;
    if (mask !== 8'h09)
      $fatal(1, "mask is %h", mask);
    b = 8'h3c;
    #1;
    if (mask !== 8'h00)
      $fatal(1, "mask did not follow b");
    $display("PASS: 09 then 00");
    $finish;
  end
endmodule
