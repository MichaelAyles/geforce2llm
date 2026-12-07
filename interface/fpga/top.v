// geforce2llm interface, bring-up build: a PCI host for the GeForce2 MX, driven from the PC over JTAG.
//
// Power and reset follow spec section 8:
//   - nothing is driven toward the card (clock, GNT#, bus) until CARD_PGOOD has been high for 10 ms
//   - AGP_RST_N is held low (also by its 1k pull-down) for 200 ms after that, with the clock running
//   - "ready" comes 2^25 clocks (~1 s) after reset is released; the host waits for it before config cycles
//   - the host can hold the card in reset (source bit 73)
//
// Host link: In-System Sources and Probes, instance "PCIH" (interface/host/agp.py).
//   source[31:0]  wdata     source[63:32] addr     source[67:64] be_n    source[71:68] cmd
//   source[72]    go toggle (flip to start one transaction)            source[73]    hold card in reset
//   probe[31:0]   rdata     probe[34:32]  status   probe[38:35]  devsel_at        probe[46:39] waits
//   probe[47]     done toggle  [48] busy  [49] pgood  [50] reset released  [51] ready  [52] INTA#  [53] REQ#
//   probe[54]     read parity ok  [55] PLL locked  [56] PERR#  [57] SERR#  [63:58] build id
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
    localparam [5:0] BUILD_ID = 6'd1;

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

    // ---------------------------------------------------------------- the master
    wire        busy, done, rpar_ok;
    wire [2:0]  status;
    wire [31:0] rdata;
    wire [3:0]  devsel_at;
    wire [7:0]  waits;
    pci_host m (
        .clk(clk), .bus_en(pg_ok), .go(go & rst_rel),
        .cmd(src[71:68]), .addr(src[63:32]), .be_n(src[67:64]), .wdata(src[31:0]),
        .busy(busy), .done(done), .status(status), .rdata(rdata), .rpar_ok(rpar_ok),
        .devsel_at(devsel_at), .waits(waits),
        .AD(AGP_AD), .CBE_N(AGP_CBE_N), .PAR(AGP_PAR), .FRAME_N(AGP_FRAME_N), .IRDY_N(AGP_IRDY_N),
        .TRDY_N(AGP_TRDY_N), .DEVSEL_N(AGP_DEVSEL_N), .STOP_N(AGP_STOP_N)
    );
    reg done_t = 1'b0;
    always @(posedge clk) if (done) done_t <= ~done_t;

    // ---------------------------------------------------------------- JTAG link
    wire [63:0] probe = {BUILD_ID, ~AGP_SERR_N, ~AGP_PERR_N, locked, rpar_ok, ~AGP_REQ_N, ~AGP_INTA_N,
                         ready, rst_rel, pg_ok, busy, done_t, waits, devsel_at, status, rdata};
    reg [63:0] probe_q = 0;
    always @(posedge clk) probe_q <= probe;
    altsource_probe #(
        .sld_auto_instance_index("YES"), .sld_instance_index(0), .instance_id("PCIH"),
        .probe_width(64), .source_width(74), .source_initial_value("0"), .enable_metastability("NO")
    ) sp (.probe(probe_q), .source(src));

    // ---------------------------------------------------------------- lights
    reg [24:0] hb = 0;
    always @(posedge clk) hb <= hb + 1'b1;
    // carrier debug LEDs: pgood, reset released, ready, busy, last status ok, INTA#, REQ#, heartbeat
    assign DBG = {hb[24], ~AGP_REQ_N, ~AGP_INTA_N, status == 3'd0, busy, ready, rst_rel, pg_ok};
    assign LED = DBG;
endmodule
