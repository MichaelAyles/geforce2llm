# Short test sequence, run by quartus_stp -t run.tcl [high_idx ...] against the SHRT Sources and Probes instance.
# Prints one line per step: BASE <probe hex>, LOW <idx> <probe hex>, HIGH <idx> <probe hex>.
# Arguments are the pin indices that may also be driven high (the carrier's DBG LED nets only).
set hw [lindex [get_hardware_names] 0]
set dev [lindex [get_device_names -hardware_name $hw] 0]
puts "INFO hardware=$hw device=$dev"
set inst -1
foreach i [get_insystem_source_probe_instance_info -hardware_name $hw -device_name $dev] {
    if {[lindex $i 3] eq "SHRT"} { set inst [lindex $i 0] }
}
if {$inst < 0} { puts "ERROR no SHRT instance: is shorttest.sof loaded?"; exit 1 }
start_insystem_source_probe -hardware_name $hw -device_name $dev

proc wr {v} { global inst; write_source_data -instance_index $inst -value_in_hex -value [format %03X $v] }
proc rd {}  { global inst; after 2; return [read_probe_data -instance_index $inst -value_in_hex] }

wr 0
puts "BASE [rd]"
for {set k 0} {$k < 68} {incr k} {
    wr [expr {0x100 | $k}]
    puts "LOW $k [rd]"
    wr 0
}
puts "BASE [rd]"
# DBG LED nets: drive high one at a time, held long enough to see the carrier's debug LEDs walk
foreach k $quartus(args) {
    wr [expr {0x180 | $k}]
    puts "HIGH $k [rd]"
    after 400
    wr 0
}
puts "BASE [rd]"
end_insystem_source_probe
