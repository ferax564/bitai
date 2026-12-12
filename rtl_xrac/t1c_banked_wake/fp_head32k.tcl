# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# dn_head32k floorplan. SRAM22 pins are all on the bottom edge (R0). NH=1: two macros at the top (R0, pins down), two at the
# bottom (MX, pins up), logic in between. NH=8: 4 columns x (4 + 4) rows around a central logic band; rows 2 and 3 of each half face
# each other across a routing channel, row 4 has its own. Net names: g_bank[<bank>].u_sram.
set MW 1206.24
set MH 467.76
set blk [ord::get_db_block]
set macs {}
foreach i [$blk getInsts] { if {[[$i getMaster] isBlock]} { lappend macs [$i getName] } }
set nm [llength $macs]
proc mac {b} { global macs; foreach m $macs { if {[regexp "g_bank\\\\*\\\[${b}\\\\*\\\]" $m]} { return $m } }; error "no macro for bank $b" }
proc put {b x y o} {
    set x [expr {round($x / 0.46) * 0.46}]; set y [expr {round($y / 2.72) * 2.72}]
    place_inst -name [mac $b] -location [list $x $y] -orientation $o -status FIRM
}
if {[info commands place_inst] == ""} {
    proc put {b x y o} {
        set x [expr {round($x / 0.46) * 0.46}]; set y [expr {round($y / 2.72) * 2.72}]
        place_cell -inst_name [mac $b] -cell sram22_512x128m4w8 -origin [list $x $y] -orient $o -status FIRM
    }
}
set g 20.0
if {$nm == 4} {
    set LH [expr {[info exists env(LH)] ? $env(LH) : 1400.0}]
    set W [expr {2 * $MW + 3 * $g + 20}]
    set Hh [expr {2 * $MH + $LH + 60}]
    initialize_floorplan -die_area "0 0 $W $Hh" -core_area "10 10.88 [expr {$W - 10}] [expr {$Hh - 10.88}]" -site unithd
    foreach b {0 1} { put $b [expr {25 + $b * ($MW + $g)}] 24 MX }
    foreach b {2 3} { put $b [expr {25 + ($b - 2) * ($MW + $g)}] [expr {$Hh - 24 - $MH}] R0 }
} else {
    set LH [expr {[info exists env(LH)] ? $env(LH) : 640.0}]
    set ch 90.0
    set half [expr {4 * $MH + 12 + 2 * $ch + 24}]
    set W [expr {4 * $MW + 3 * $g + 50}]
    set Hh [expr {2 * $half + $LH}]
    initialize_floorplan -die_area "0 0 $W $Hh" -core_area "10 10.88 [expr {$W - 10}] [expr {$Hh - 10.88}]" -site unithd
    # y offsets of the 4 rows above the logic band, as distance from the band: row1 R0 | 12 | row2 MX | channel | row3 R0 | channel | row4 R0
    set y1 0; set y2 [expr {$MH + 12}]; set y3 [expr {$y2 + $MH + $ch}]; set y4 [expr {$y3 + $MH + $ch}]
    set rows [list [list $y1 R0 MX] [list $y2 MX R0] [list $y3 R0 MX] [list $y4 R0 MX]]
    for {set b 0} {$b < 32} {incr b} {
        set col [expr {$b % 4}]; set hd [expr {$b / 4}]; set r [lindex $rows [expr {$hd / 2}]]
        set x [expr {25 + $col * ($MW + $g)}]
        if {$hd % 2 == 0} { put $b $x [expr {$half + $LH + [lindex $r 0]}] [lindex $r 1]
        } else { put $b $x [expr {$half - [lindex $r 0] - $MH}] [lindex $r 2] }
    }
}
puts "FLOORPLAN macros=$nm die_um=$W x $Hh area_mm2=[expr {$W * $Hh / 1e6}]"
