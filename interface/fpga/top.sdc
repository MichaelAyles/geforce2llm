# PCI 33 MHz timing at the card pins, referenced to the forwarded clock at its pin (as hw/scripts/quartus_pincheck.py).
create_clock -name clk50 -period 20.000 [get_ports CLOCK_50]
derive_pll_clocks
derive_clock_uncertainty
create_generated_clock -name agp_clk -source [get_pins -compatibility_mode {clk_fwd|auto_generated|ddio_outa[0]|muxsel}] [get_ports AGP_CLK]
set bus [get_ports {AGP_AD[*] AGP_CBE_N[*] AGP_PAR AGP_FRAME_N AGP_IRDY_N}]
set ins [get_ports {AGP_AD[*] AGP_PAR AGP_TRDY_N AGP_DEVSEL_N AGP_STOP_N}]
# card input: tsu 7 ns / th 0, plus 0.5 ns board each way
set_output_delay -clock agp_clk -max 7.5 $bus
set_output_delay -clock agp_clk -min -0.5 $bus
# card clock-to-out 2..11 ns, plus board
set_input_delay -clock agp_clk -max 11.5 $ins
set_input_delay -clock agp_clk -min 2.0 $ins
# card launches on agp_clk edge N; the logic clock (2 ns behind) captures one bus cycle later
set_multicycle_path -setup -from [get_clocks agp_clk] -to [get_clocks {*pll1|clk[0]}] 2
set_multicycle_path -hold  -from [get_clocks agp_clk] -to [get_clocks {*pll1|clk[0]}] 1
# slow / static
set_false_path -from [get_ports {CARD_PGOOD AGP_INTA_N AGP_REQ_N AGP_PERR_N AGP_SERR_N}]
set_false_path -to [get_ports {AGP_RST_N AGP_GNT_N LED[*] DBG[*]}]
# Teensy link: J3 inputs are sampled asynchronously (synchronisers in teensy_link.v); the 133 MHz sampling clock
# meets the logic clock only through dual-clock FIFOs and display-only counters
set_false_path -from [get_ports {DBG[*]}]
set_clock_groups -asynchronous -group [get_clocks {*pll1|clk[0]}] -group [get_clocks {*pll1|clk[2]}]
