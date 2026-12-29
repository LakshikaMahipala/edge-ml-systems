# INT8 FPGA kernels: reference model, test vectors and RTL simulation (Icarus Verilog).
#   make test     -> Python reference-model unit tests
#   make vectors  -> generate test vectors + expected outputs
#   make sim      -> simulate all testbenches (needs iverilog >= 11)
#   make uart     -> simulate the UART echo and the framed UART protocol
#   make all      -> test + sim + uart

PYTHON  ?= python3
IVERILOG = iverilog -g2012 -Wall -I vectors
BUILD    = build
PKG      = rtl/fxp_pkg.sv
TBS      = tb_fxp_ops tb_int8_fc tb_int8_fc_seq tb_dwconv1d_int8 tb_requant_m0

tb_fxp_ops_SRC       = rtl/fxp_ops.sv
tb_int8_fc_SRC       = rtl/int8_fc.sv
tb_int8_fc_seq_SRC   = rtl/int8_fc_seq.sv tb/fc_seq_protocol_checker.sv
tb_dwconv1d_int8_SRC = rtl/dwconv1d_int8.sv
tb_requant_m0_SRC    =

.PHONY: all test vectors sim uart clean
all: test sim uart

test:
	cd reference && $(PYTHON) -m pytest -q

vectors/config.svh: reference/gen_vectors.py reference/int8_ref.py
	cd reference && $(PYTHON) gen_vectors.py --out ../vectors

vectors: vectors/config.svh

sim: vectors
	@mkdir -p $(BUILD)
	@set -e; for tb in $(TBS); do \
	  case $$tb in \
	    tb_fxp_ops) src="$(tb_fxp_ops_SRC)";; \
	    tb_int8_fc) src="$(tb_int8_fc_SRC)";; \
	    tb_int8_fc_seq) src="$(tb_int8_fc_seq_SRC)";; \
	    tb_dwconv1d_int8) src="$(tb_dwconv1d_int8_SRC)";; \
	    tb_requant_m0) src="$(tb_requant_m0_SRC)";; \
	  esac; \
	  $(IVERILOG) -o $(BUILD)/$$tb.vvp $(PKG) $$src tb/$$tb.sv; \
	  vvp -n $(BUILD)/$$tb.vvp | tee $(BUILD)/$$tb.log; \
	  grep -q "^PASS" $(BUILD)/$$tb.log; \
	done
	@echo "All RTL testbenches passed."

uart:
	@mkdir -p $(BUILD)
	@set -e; for d in uart_echo uart_frame_protocol; do \
	  bash uart/$$d/scripts/sim_iverilog.sh | tee $(BUILD)/$$d.log; \
	  grep -q "^PASS" $(BUILD)/$$d.log; \
	done

clean:
	rm -rf $(BUILD) vectors
