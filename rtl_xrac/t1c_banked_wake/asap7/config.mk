export PLATFORM      = asap7
# T1C_D = dn | gdn (paired heads, identical flow settings)
export DESIGN_NAME   = $(T1C_D)_head_tile_cg
export DESIGN_NICKNAME = $(T1C_D)_cg_asap7
ifeq ($(T1C_D),gdn)
export VERILOG_TOP_PARAMS = NMUL_PER_LANE 5
endif
export SRC = $(T1C_SRC)
export VERILOG_FILES = $(SRC)/$(T1C_D)_head_tile_cg.sv $(SRC)/asap7/icg_asap7.v
export VERILOG_INCLUDE_DIRS = $(SRC)
export SYNTH_HDL_FRONTEND = slang
export VERILOG_DEFINES = -D SYNTHESIS
export SDC_FILE      = $(SRC)/asap7/constraint.sdc
# typical corner (TT, 0.70 V); the ORFS asap7 default CORNER=BC is FF 0.77 V
export CORNER        = TC
export CORE_UTILIZATION = 40
export PLACE_DENSITY = 0.50
export CORE_MARGIN   = 1
export NUM_CORES ?= 4
# T1-C CTS recipe: no sink clustering (keeps the RTL ICGs: 70 dn / 140 gdn)
export CTS_ARGS      = -repair_clock_nets
