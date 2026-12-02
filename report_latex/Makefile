SHELL := /bin/sh

TEX_MAIN := main
BUILD_DIR := build
LATEXMK := latexmk
LATEXMK_FLAGS := -xelatex -interaction=nonstopmode -halt-on-error -file-line-error
BUILD_MAIN := 系统优化课程报告_512195903121_周立成

.PHONY: all pdf clean

all: pdf

pdf: $(BUILD_DIR)/$(BUILD_MAIN).pdf

$(BUILD_DIR)/$(BUILD_MAIN).pdf: $(TEX_MAIN).tex
	@mkdir -p $(BUILD_DIR)
	$(LATEXMK) $(LATEXMK_FLAGS) -jobname=$(BUILD_MAIN) -outdir=$(BUILD_DIR) $(TEX_MAIN).tex

clean:
	$(LATEXMK) -C -jobname=$(BUILD_MAIN) -outdir=$(BUILD_DIR) $(TEX_MAIN).tex
