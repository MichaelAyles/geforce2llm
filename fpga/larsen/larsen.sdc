create_clock -name clk50 -period 20.000 [get_ports CLOCK_50]
derive_clock_uncertainty
# Buttons and LEDs are slow and asynchronous to anything that matters
set_false_path -from [get_ports {KEY[*]}]
set_false_path -to [get_ports {LED[*]}]
