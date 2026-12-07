// geforce2llm interface, bring-up build: a PCI host for the GeForce2 MX, driven from the PC over JTAG.
//
// Power and reset follow spec section 8:
//   - nothing is driven toward the card (clock, GNT#, bus) until CARD_PGOOD has been high for 10 ms
//   - AGP_RST_N is held low (also by its 1k pull-down) for 200 ms after that, with the clock running
//   - "ready" comes 2^25 clocks (~1 s) after reset is released; the host waits for it before config cycles
//   - the host can hold the card in reset (source bit 73)
//
// Host link: a Virtual JTAG node (jtag_link.v, used by interface/host/agp.py).
//   source (IR 3, 74 bits): [31:0] wdata  [63:32] addr  [67:64] be_n  [71:68] cmd  [72] go toggle  [73] hold reset
//   stream (IR 1): 72-bit records {cmd, be_n, addr, wdata}, queued and run back to back by the executor below;
//                  command 0 (interrupt acknowledge, never used here) is padding and is skipped
//   probe  (IR 2, 200 bits):
//     [31:0] rdata  [34:32] status  [38:35] devsel_at  [46:39] waits  [47] done toggle (host transactions only)
//     [48] busy  [49] pgood  [50] reset released  [51] ready  [52] INTA#  [53] REQ#  [54] read parity ok
//     [55] PLL locked  [56] PERR#  [57] SERR#  [63:58] build id  [79:64] retries of the last transaction
//     [95:80] streamed records executed  [111:96] streamed records that ended in a bus error
//     [112] stream FIFO empty  [113] executor idle  [114] stream FIFO overflowed (sticky)
//     [199:128] the last streamed record the executor ran
module top (
    input  wire        CLOCK_50,
    output wire [7:0]  LED,
    input  wire        CARD_PGOOD,
    output wire        AGP_CLK,
    output wire        AGP_RST_N,
    output wire        AGP_GNT_N,
    input  wire        AGP_REQ_N,
    input  wire        AGP_INTA_N,
    inout  wire [31:0] AGP_AD,
    inout  wire [3:0]  AGP_CBE_N,
    inout  wire        AGP_PAR,
    inout  wire        AGP_FRAME_N,
    inout  wire        AGP_IRDY_N,
    input  wire        AGP_TRDY_N,
    input  wire        AGP_DEVSEL_N,
    input  wire        AGP_STOP_N,
    input  wire        AGP_PERR_N,
    input  wire        AGP_SERR_N,
    output wire [7:0]  DBG
);
    localparam [5:0] BUILD_ID = 6'd4;

    // ---------------------------------------------------------------- clocks: 33.33 MHz logic, forwarded clock 2 ns ahead
    wire [4:0] pll_clk;
    wire       locked;
    altpll #(
        .operation_mode("NORMAL"), .intended_device_family("Cyclone IV E"), .lpm_type("altpll"),
        .inclk0_input_frequency(20000), .pll_type("AUTO"), .width_clock(5),
        .clk0_multiply_by(2), .clk0_divide_by(3), .clk0_duty_cycle(50), .clk0_phase_shift("0"),
        .clk1_multiply_by(2), .clk1_divide_by(3), .clk1_duty_cycle(50), .clk1_phase_shift("28000"),
        .port_clk0("PORT_USED"), .port_clk1("PORT_USED"), .port_inclk0("PORT_USED"), .port_locked("PORT_USED")
    ) pll (.inclk({1'b0, CLOCK_50}), .clk(pll_clk), .locked(locked));
    wire clk = pll_clk[0];

    // ---------------------------------------------------------------- power good and reset sequencing
    reg [2:0]  pg_s = 0;
    always @(posedge clk) pg_s <= {pg_s[1:0], CARD_PGOOD};
    wire pg_raw = pg_s[2] & locked;

    localparam integer T10MS  = 333_333;       // 10 ms at 33.33 MHz
    localparam integer T200MS = 6_666_667;     // 200 ms
    localparam integer TREADY = 33_554_432;    // 2^25 clocks
    reg [18:0] pg_cnt = 0;
    reg        pg_ok = 1'b0;
    always @(posedge clk)
        if (!pg_raw) begin pg_cnt <= 0; pg_ok <= 1'b0; end
        else if (pg_cnt == T10MS) pg_ok <= 1'b1;
        else pg_cnt <= pg_cnt + 1'b1;

    wire [73:0] src;
    reg  [2:0]  go_s = 0;
    always @(posedge clk) go_s <= {go_s[1:0], src[72]};
    wire go = go_s[2] ^ go_s[1];
    reg  [1:0]  hold_s = 2'b11;
    always @(posedge clk) hold_s <= {hold_s[0], src[73]};
    wire hold = hold_s[1];

    reg [25:0] rst_cnt = 0;
    reg        rst_rel = 1'b0, ready = 1'b0;
    always @(posedge clk)
        if (!pg_ok || hold) begin rst_cnt <= 0; rst_rel <= 1'b0; ready <= 1'b0; end
        else if (!rst_rel) begin
            if (rst_cnt == T200MS) begin rst_rel <= 1'b1; rst_cnt <= 0; end
            else rst_cnt <= rst_cnt + 1'b1;
        end else if (!ready) begin
            if (rst_cnt == TREADY) ready <= 1'b1;
            else rst_cnt <= rst_cnt + 1'b1;
        end

    // RST#: driven low always (never above an unpowered card's rail), driven high only once released
    reg rst_q = 1'b0;
    always @(posedge clk) rst_q <= rst_rel;
    assign AGP_RST_N = rst_q;
    // GNT#: the FPGA is the only master; drive it high only while the card is powered (pull-up does the rest)
    assign AGP_GNT_N = pg_ok ? 1'b1 : 1'bz;

    // forwarded clock through a DDIO output register, stopped low unless the card is powered
    reg clk_en = 1'b0;
    always @(posedge pll_clk[1]) clk_en <= pg_ok;
    altddio_out #(.width(1), .intended_device_family("Cyclone IV E"), .lpm_type("altddio_out"))
        clk_fwd (.datain_h(clk_en), .datain_l(1'b0), .outclock(pll_clk[1]), .dataout(AGP_CLK),
                 .aclr(1'b0), .aset(1'b0), .oe(1'b1), .outclocken(1'b1), .sclr(1'b0), .sset(1'b0), .oe_out());

    // ---------------------------------------------------------------- host link
    wire [199:0] probe;
    wire [71:0]  rec_q;
    wire         rec_empty, ovf_tck;
    reg          rec_rdreq = 1'b0;
    jtag_link link (.clk(clk), .src(src), .probe(probe_q), .rec_rdreq(rec_rdreq), .rec_q(rec_q),
                    .rec_empty(rec_empty), .overflow(ovf_tck));
    reg [1:0] ovf_s = 0;
    always @(posedge clk) ovf_s <= {ovf_s[0], ovf_tck};

    // ---------------------------------------------------------------- executor: host transactions and streamed records
    wire        busy, done, rpar_ok;
    wire [2:0]  status;
    wire [31:0] rdata;
    wire [3:0]  devsel_at;
    wire [7:0]  waits;
    wire [15:0] retries;
    reg  [71:0] ex_rec = 0;
    reg         ex_busy = 1'b0, ex_go = 1'b0, host_go = 1'b0, host_pend = 1'b0, host_active = 1'b0;
    reg  [1:0]  rd_pend = 0;     // FIFO read in flight: q is valid two clocks after rdreq is raised
    reg  [15:0] ex_cnt = 0, ex_err = 0;
    reg         done_t = 1'b0;
    wire        idle = !busy && !ex_busy && !host_active && rd_pend == 0 && !rec_rdreq && !ex_go && !host_go;
    always @(posedge clk) begin
        rec_rdreq <= 1'b0; ex_go <= 1'b0; host_go <= 1'b0;
        rd_pend <= {rd_pend[0], rec_rdreq};
        if (go) host_pend <= 1'b1;
        if (rd_pend[1]) begin
            ex_rec <= rec_q;
            if (rec_q[71:68] == 4'd0) ex_cnt <= ex_cnt + 1'b1;   // command 0: padding, counted but not run
            else begin ex_go <= 1'b1; ex_busy <= 1'b1; end
        end else if (idle && rst_rel) begin
            // a host transaction waits for the stream to drain (the host flushes before reading anyway)
            if (!rec_empty) rec_rdreq <= 1'b1;
            else if (host_pend) begin host_go <= 1'b1; host_pend <= 1'b0; host_active <= 1'b1; end
        end
        if (done) begin
            if (ex_busy) begin
                ex_busy <= 1'b0; ex_cnt <= ex_cnt + 1'b1;
                if (status != 3'd0) ex_err <= ex_err + 1'b1;
            end else begin
                host_active <= 1'b0; done_t <= ~done_t;
            end
        end
        if (!pg_ok) begin ex_busy <= 1'b0; host_active <= 1'b0; host_pend <= 1'b0; end
    end
    wire [71:0] f = ex_busy ? ex_rec : src[71:0];
    pci_host m (
        .clk(clk), .bus_en(pg_ok), .go(ex_go | host_go),
        .cmd(f[71:68]), .addr(f[63:32]), .be_n(f[67:64]), .wdata(f[31:0]),
        .busy(busy), .done(done), .status(status), .rdata(rdata), .rpar_ok(rpar_ok),
        .devsel_at(devsel_at), .waits(waits), .retries(retries),
        .AD(AGP_AD), .CBE_N(AGP_CBE_N), .PAR(AGP_PAR), .FRAME_N(AGP_FRAME_N), .IRDY_N(AGP_IRDY_N),
        .TRDY_N(AGP_TRDY_N), .DEVSEL_N(AGP_DEVSEL_N), .STOP_N(AGP_STOP_N)
    );

    assign probe = {ex_rec, 13'd0, ovf_s[1], !ex_busy && rd_pend == 0, rec_empty, ex_err, ex_cnt,
                    retries, BUILD_ID, ~AGP_SERR_N, ~AGP_PERR_N, locked, rpar_ok, ~AGP_REQ_N, ~AGP_INTA_N,
                    ready, rst_rel, pg_ok, busy, done_t, waits, devsel_at, status, rdata};
    reg [199:0] probe_q = 0;
    always @(posedge clk) probe_q <= probe;

    // ---------------------------------------------------------------- lights
    reg [24:0] hb = 0;
    always @(posedge clk) hb <= hb + 1'b1;
    // carrier debug LEDs: pgood, reset released, ready, busy, last status ok, INTA#, REQ#, heartbeat
    assign DBG = {hb[24], ~AGP_REQ_N, ~AGP_INTA_N, status == 3'd0, busy, ready, rst_rel, pg_ok};
    assign LED = DBG;
endmodule
