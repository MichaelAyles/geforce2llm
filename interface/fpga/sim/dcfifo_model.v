// Behavioural stand-in for Altera's dcfifo, for simulation only (no clock-domain delays).
module dcfifo #(parameter intended_device_family = "", lpm_type = "", lpm_width = 8, lpm_numwords = 16,
                lpm_widthu = 4, lpm_showahead = "OFF", overflow_checking = "ON", underflow_checking = "ON",
                use_eab = "ON", rdsync_delaypipe = 4, wrsync_delaypipe = 4) (
    input wire [lpm_width-1:0] data, input wire wrclk, input wire wrreq, output wire wrfull,
    output wire [lpm_widthu-1:0] wrusedw, output wire [lpm_width-1:0] q, input wire rdclk, input wire rdreq,
    output wire rdempty, input wire aclr, output wire rdfull, output wire [lpm_widthu-1:0] rdusedw, output wire wrempty);
    reg [lpm_width-1:0] mem [0:lpm_numwords-1];
    integer wp = 0, rp = 0;
    reg [lpm_width-1:0] qr = 0;
    wire [31:0] used = wp - rp;
    assign wrfull = used >= lpm_numwords; assign rdfull = wrfull;
    assign rdempty = used == 0; assign wrempty = rdempty;
    assign wrusedw = used; assign rdusedw = used;
    assign q = (lpm_showahead == "ON") ? mem[rp % lpm_numwords] : qr;
    always @(posedge wrclk) if (wrreq && !wrfull) begin mem[wp % lpm_numwords] <= data; wp <= wp + 1; end
    always @(posedge rdclk) if (rdreq && !rdempty) begin qr <= mem[rp % lpm_numwords]; rp <= rp + 1; end
endmodule
