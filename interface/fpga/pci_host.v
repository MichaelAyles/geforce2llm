// Minimal single-transfer PCI master (bring-up). One data phase per transaction; the FPGA is the only master,
// so it parks the bus (drives AD, C/BE#, PAR) whenever it is idle and keeps FRAME#/IRDY# driven.
//
// Timing model (spec section 8): the logic clock lags the forwarded AGP_CLK by ~2 ns and inputs are constrained
// as a 2-cycle path, so the raw pins seen at logic edge k are exactly what the card's receivers sample at its
// edge k. Control decisions therefore use the raw TRDY#/DEVSEL#/STOP# pins, not an extra input register, which
// keeps the master's reactions on the same clock as a normal PCI agent (IRDY# released the clock after transfer).
//
// A retry (STOP# with DEVSEL#, no TRDY#) is repeated here, immediately, up to 65535 times: a target that answers with
// a delayed transaction (the ROM, the framebuffer) discards the fetched data if the master takes longer than 2^15
// clocks to come back, so the repeat cannot wait for the PC.
//
// status: 0 ok, 1 master abort (no DEVSEL#), 2 retry/disconnect without data, 3 target abort, 4 timeout
module pci_host (
    input  wire        clk,
    input  wire        bus_en,      // 0: every bus output tri-stated (card unpowered or held in reset)
    input  wire        go,          // one-cycle start pulse, ignored while busy
    input  wire [3:0]  cmd,         // PCI command; cmd[0] = 1 for writes (0011 IO wr, 0111 mem wr, 1011 cfg wr)
    input  wire [31:0] addr,
    input  wire [3:0]  be_n,
    input  wire [31:0] wdata,
    output reg         busy = 1'b0,
    output reg         done = 1'b0, // one-cycle pulse when the bus is parked again
    output reg  [2:0]  status = 3'd0,
    output reg  [31:0] rdata = 32'd0,
    output reg         rpar_ok = 1'b0, // read: the card's PAR matched its AD/C/BE#
    output reg  [3:0]  devsel_at = 4'd0, // data-phase clock DEVSEL# was first seen (1 = fast decode)
    output reg  [7:0]  waits = 8'd0,
    output reg  [15:0] retries = 16'd0, // retries the last transaction needed (repeated in hardware)
    inout  wire [31:0] AD,
    inout  wire [3:0]  CBE_N,
    inout  wire        PAR,
    inout  wire        FRAME_N,
    inout  wire        IRDY_N,
    input  wire        TRDY_N,
    input  wire        DEVSEL_N,
    input  wire        STOP_N
);
    localparam S_IDLE = 3'd0, S_ADDR = 3'd1, S_DATA = 3'd2, S_END = 3'd3, S_TURN = 3'd4;
    localparam ST_OK = 3'd0, ST_MABORT = 3'd1, ST_RETRY = 3'd2, ST_TABORT = 3'd3, ST_TIMEOUT = 3'd4;

    // output registers, one enable per pin so each can sit in its I/O element
    reg [31:0] ad_q = 0;
    (* preserve *) reg [31:0] ad_oe = 0;   // one per pin, kept apart so each packs into its I/O element
    reg [3:0]  cbe_q = 0, cbe_oe = 0;
    reg        par_q = 0, par_oe = 0;
    reg        frame_q = 1, irdy_q = 1, frame_oe = 0, irdy_oe = 0;

    genvar i;
    generate for (i = 0; i < 32; i = i + 1) begin : g_ad
        assign AD[i] = ad_oe[i] ? ad_q[i] : 1'bz;
    end endgenerate
    generate for (i = 0; i < 4; i = i + 1) begin : g_cbe
        assign CBE_N[i] = cbe_oe[i] ? cbe_q[i] : 1'bz;
    end endgenerate
    assign PAR     = par_oe   ? par_q   : 1'bz;
    assign FRAME_N = frame_oe ? frame_q : 1'bz;
    assign IRDY_N  = irdy_oe  ? irdy_q  : 1'bz;

    wire devsel = ~DEVSEL_N, trdy = ~TRDY_N, stop = ~STOP_N;

    reg [2:0]  st = S_IDLE;
    reg [5:0]  cnt = 0;
    reg        is_wr = 0;
    reg [31:0] wd = 0;
    reg [3:0]  be = 0;
    reg [35:0] rcap = 0;    // AD and C/BE# at the transfer edge, for the read parity check
    reg [3:0]  l_cmd = 0;
    reg [31:0] l_addr = 0;
    reg        again = 1'b0;  // repeat the latched transaction (hardware retry)

    always @(posedge clk) begin
        done <= 1'b0;
        if (!bus_en) begin
            st <= S_IDLE; busy <= 1'b0; again <= 1'b0;
            ad_oe <= 0; cbe_oe <= 0; par_oe <= 0; frame_oe <= 0; irdy_oe <= 0;
            frame_q <= 1'b1; irdy_q <= 1'b1;
        end else case (st)
            S_IDLE: begin
                // park: AD = 0, C/BE# = 0, PAR = parity of the previous cycle (also 0)
                frame_oe <= 1'b1; irdy_oe <= 1'b1; frame_q <= 1'b1; irdy_q <= 1'b1;
                ad_oe <= {32{1'b1}}; cbe_oe <= 4'hf; par_oe <= 1'b1;
                ad_q <= 0; cbe_q <= 0; par_q <= 1'b0;
                if (again) begin                                // hardware retry: same command again
                    again <= 1'b0; devsel_at <= 0; waits <= 0;
                    frame_q <= 1'b0; ad_q <= l_addr; cbe_q <= l_cmd;
                    st <= S_ADDR;
                end else if (go) begin
                    busy <= 1'b1; is_wr <= cmd[0]; wd <= wdata; be <= be_n;
                    l_cmd <= cmd; l_addr <= addr; retries <= 0;
                    devsel_at <= 0; waits <= 0;
                    frame_q <= 1'b0; ad_q <= addr; cbe_q <= cmd;   // address phase
                    st <= S_ADDR;
                end
            end
            S_ADDR: begin
                // single data phase: FRAME# off and IRDY# on together; PAR now covers the address phase
                frame_q <= 1'b1; irdy_q <= 1'b0; cbe_q <= be;
                par_q <= ^{ad_q, cbe_q};
                if (is_wr) ad_q <= wd; else ad_oe <= 0;   // read: turnaround, the card drives AD
                cnt <= 0;
                st <= S_DATA;
            end
            S_DATA: begin
                cnt <= cnt + 1'b1;
                if (is_wr) par_q <= ^{ad_q, cbe_q}; else par_oe <= 1'b0;   // write: PAR lags the data by a clock
                if (devsel && devsel_at == 0) devsel_at <= cnt[3:0] + 1'b1;
                if (devsel && trdy) begin
                    rcap <= {AD, cbe_q}; rdata <= AD;
                    status <= ST_OK; waits <= cnt; irdy_q <= 1'b1; st <= S_END;
                end else if (stop) begin
                    status <= devsel ? ST_RETRY : ST_TABORT; irdy_q <= 1'b1; st <= S_END;
                end else if (!devsel && cnt == 6'd4) begin
                    status <= ST_MABORT; irdy_q <= 1'b1; st <= S_END;
                end else if (cnt == 6'd63) begin
                    status <= ST_TIMEOUT; irdy_q <= 1'b1; st <= S_END;
                end
            end
            S_END: begin
                // read: the card drives PAR for the data phase now; sample it, keep off PAR one more clock
                rpar_ok <= (PAR == ^rcap);
                ad_oe <= {32{1'b1}}; ad_q <= 0; cbe_q <= 0;   // the turnaround clock is over: park AD again
                st <= S_TURN;
            end
            S_TURN: begin
                par_q <= 1'b0; par_oe <= 1'b1;
                if (status == ST_RETRY && retries != 16'hffff) begin
                    retries <= retries + 1'b1; again <= 1'b1;   // bus parks for a clock, then the repeat
                end else begin
                    busy <= 1'b0; done <= 1'b1;
                end
                st <= S_IDLE;
            end
            default: st <= S_IDLE;
        endcase
    end
endmodule
