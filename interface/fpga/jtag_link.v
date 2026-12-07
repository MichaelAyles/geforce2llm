// Host link over a Virtual JTAG node (replaces In-System Sources and Probes, which allows one short scan per
// transaction). Four virtual IR codes:
//
//   0 SRC_READ  DR 74 bits: capture the source register, no update
//   1 STREAM    DR n x 72 bits: every 72 bits shifted in (LSB first) is pushed as one record into a 1024-deep FIFO;
//               the record layout is the low 72 bits of the source register {cmd, be_n, addr, wdata}
//   2 PROBE     DR 256 bits: capture the probe vector
//   3 SRC_WRITE DR 74 bits: capture, then update the source register on Update-DR (same semantics as the old
//               Sources and Probes source: fields plus a go toggle)
//
// The FIFO is drained in the logic clock domain by the executor in top.v, which runs each record as one PCI
// transaction. If the FIFO ever fills, the record is dropped and a sticky overflow flag is set.
module jtag_link #(
    // Measured: every stream scan reaches the node with 7 extra bits in front of the data (the 74-bit and 200-bit
    // scans hide this, because a plain shift register keeps only the last N bits). They are dropped here; the host
    // checks the alignment with a calibration record when it connects (agp.py).
    parameter integer STREAM_SKIP = 7
) (
    input  wire         clk,          // logic clock (FIFO read side)
    output reg  [73:0]  src = 74'd0,  // TCK domain; consumers synchronise the go toggle
    input  wire [255:0] probe,        // captured asynchronously at Capture-DR
    input  wire         rec_rdreq,
    output wire [71:0]  rec_q,
    output wire         rec_empty,
    output wire         overflow      // TCK domain, sticky; synchronise before use
);
    wire       tck, tdi, cdr, sdr, udr;
    wire [1:0] ir;
    reg        tdo_r;

    sld_virtual_jtag #(
        .sld_auto_instance_index("YES"), .sld_instance_index(0), .sld_ir_width(2),
        .sld_sim_action(""), .sld_sim_n_scan(0), .sld_sim_total_length(0), .lpm_type("sld_virtual_jtag")
    ) vj (
        .tck(tck), .tdi(tdi), .tdo(tdo_r), .ir_in(ir), .ir_out(2'b00),
        .virtual_state_cdr(cdr), .virtual_state_sdr(sdr), .virtual_state_udr(udr),
        .virtual_state_e1dr(), .virtual_state_pdr(), .virtual_state_e2dr(), .virtual_state_cir(),
        .virtual_state_uir(), .jtag_state_cdr(), .jtag_state_cir(), .jtag_state_e1dr(), .jtag_state_e1ir(),
        .jtag_state_e2dr(), .jtag_state_e2ir(), .jtag_state_pdr(), .jtag_state_pir(), .jtag_state_rti(),
        .jtag_state_sdr(), .jtag_state_sdrs(), .jtag_state_sir(), .jtag_state_sirs(), .jtag_state_tlr(),
        .jtag_state_udr(), .jtag_state_uir(), .tms()
    );

    reg [73:0]  sdr_src = 0;     // IR 0 / 3
    reg [255:0] sdr_prb = 0;     // IR 2
    reg [71:0]  rec = 0;         // IR 1
    reg [6:0]   nbit = 0;
    reg [3:0]   skip = 0;
    reg         wrreq = 1'b0;
    reg [71:0]  wdata = 0;
    reg         ovf = 1'b0;
    wire        wrfull;

    always @(posedge tck) begin
        wrreq <= 1'b0;
        if (cdr) begin
            sdr_src <= src;
            sdr_prb <= probe;
            nbit <= 0;
            skip <= STREAM_SKIP[3:0];
        end
        if (sdr) begin
            case (ir)
                2'd1: if (skip != 0) skip <= skip - 1'b1; else begin
                    rec <= {tdi, rec[71:1]};
                    if (nbit == 7'd71) begin
                        nbit <= 0;
                        if (wrfull) ovf <= 1'b1;
                        else begin wrreq <= 1'b1; wdata <= {tdi, rec[71:1]}; end
                    end else nbit <= nbit + 1'b1;
                end
                2'd2:    sdr_prb <= {tdi, sdr_prb[255:1]};
                default: sdr_src <= {tdi, sdr_src[73:1]};
            endcase
        end
        if (udr && ir == 2'd3) src <= sdr_src;
    end
    always @(*) tdo_r = (ir == 2'd2) ? sdr_prb[0] : (ir == 2'd1) ? 1'b0 : sdr_src[0];
    assign overflow = ovf;

    dcfifo #(
        .intended_device_family("Cyclone IV E"), .lpm_type("dcfifo"),
        .lpm_width(72), .lpm_numwords(1024), .lpm_widthu(10), .lpm_showahead("OFF"),
        .overflow_checking("ON"), .underflow_checking("ON"), .use_eab("ON"),
        .rdsync_delaypipe(4), .wrsync_delaypipe(4)
    ) fifo (
        .data(wdata), .wrclk(tck), .wrreq(wrreq), .wrfull(wrfull),
        .q(rec_q), .rdclk(clk), .rdreq(rec_rdreq), .rdempty(rec_empty),
        .aclr(1'b0), .rdfull(), .rdusedw(), .wrempty(), .wrusedw()
    );
endmodule
