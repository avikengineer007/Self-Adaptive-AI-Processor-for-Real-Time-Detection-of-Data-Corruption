PYTHON ?= python3
SIM ?= verilator
TOPLEVEL_LANG ?= verilog

RTL_DIR := rtl
TB_DIR := tb
RESULTS_DIR := results

RTL_SRCS := \
	$(RTL_DIR)/sapu_pkg.sv \
	$(RTL_DIR)/pe.sv \
	$(RTL_DIR)/systolic_array.sv \
	$(RTL_DIR)/abft_encoder.sv \
	$(RTL_DIR)/abft_checker.sv \
	$(RTL_DIR)/abft_corrector.sv \
	$(RTL_DIR)/bounds_unit.sv \
	$(RTL_DIR)/fault_injector.sv \
	$(RTL_DIR)/adaptive_ctrl.sv \
	$(RTL_DIR)/csr.sv \
	$(RTL_DIR)/sapu_top.sv

.PHONY: all check-tools lint test synth campaign clean

all:
	@if ! $(PYTHON) scripts/check_tools.py; then \
		echo "Exiting cleanly due to missing tools."; \
		exit 0; \
	fi
	@$(MAKE) lint
	@$(MAKE) test
	@$(MAKE) synth
	@$(MAKE) campaign
	@$(PYTHON) scripts/acceptance_report.py

check-tools:
	@$(PYTHON) scripts/check_tools.py

lint:
	@mkdir -p $(RESULTS_DIR)
	verilator --lint-only -Wall -I$(RTL_DIR) $(RTL_SRCS) --top-module sapu_top
	@echo "Verilator lint: CLEAN"

test:
	@mkdir -p $(RESULTS_DIR)
	SIM=$(SIM) TOPLEVEL_LANG=$(TOPLEVEL_LANG) $(PYTHON) -m pytest -v $(TB_DIR)

synth:
	@mkdir -p $(RESULTS_DIR)
	$(PYTHON) scripts/synth_report.py

campaign:
	@mkdir -p $(RESULTS_DIR)
	SIM=$(SIM) TOPLEVEL_LANG=$(TOPLEVEL_LANG) $(PYTHON) scripts/campaign.py
	$(PYTHON) scripts/plots.py

clean:
	rm -rf sim_build results/*.vcd results/*.log __pycache__ $(TB_DIR)/__pycache__
