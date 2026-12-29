# make test -> Python reference tests
# make sim  -> RTL simulation (Icarus Verilog >= 11) for WORD_W = 32, 64 and 128
PYTHON ?= python3
IVERILOG = iverilog -g2012 -I vectors
RTL = rtl/popcount32.v rtl/xnor_popcount_dot.v
.PHONY: all test sim clean
all: test sim
test:
	cd reference && $(PYTHON) -m pytest -q
sim:
	@mkdir -p build
	@set -e; for ww in 32 64 128; do \
	  rm -rf vectors; (cd reference && $(PYTHON) gen_vectors.py --word_w $$ww --out ../vectors) > /dev/null; \
	  $(IVERILOG) -o build/tb_bnn_dot.vvp $(RTL) rtl/bnn_dot_top.v tb/tb_bnn_dot.sv; \
	  vvp -n build/tb_bnn_dot.vvp | tee build/tb_bnn_dot_$$ww.log; grep -q "^PASS" build/tb_bnn_dot_$$ww.log; \
	  $(IVERILOG) -o build/tb_bnn_layer.vvp $(RTL) rtl/bnn_layer.v tb/tb_bnn_layer.sv; \
	  vvp -n build/tb_bnn_layer.vvp | tee build/tb_bnn_layer_$$ww.log; grep -q "^PASS" build/tb_bnn_layer_$$ww.log; \
	done
	@echo "All BNN testbenches passed for WORD_W = 32, 64, 128."

clean:
	rm -rf build vectors
