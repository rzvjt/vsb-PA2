NVCC  ?= nvcc
ARCH  ?= native
BUILD := build

NVFLAGS := -std=c++17 -arch=$(ARCH) -lineinfo \
           -Xcompiler -Wall,-Wextra,-fno-strict-aliasing
RUNNER  :=

ifeq ($(SAN),1)
	NVFLAGS += -G -g -O0
	RUNNER  := compute-sanitizer --tool memcheck --leak-check full
else
	NVFLAGS += -O3
endif

LIBS_A :=
LIBS_B := -lGLEW -lglut -lGL -lGLU -lfreeimage
LIBS_C := -lcublas -lopencv_core -lopencv_imgcodecs -lopencv_imgproc
INC_C  := -I/usr/include/opencv4 --diag-suppress=611

BINS := $(BUILD)/CreditTaskA $(BUILD)/CreditTaskB $(BUILD)/CreditTaskC

.PHONY: all run run-a run-b run-c clean

all: $(BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/CreditTaskA: CreditTaskA/CreditTaskA.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ $(LIBS_A)

$(BUILD)/CreditTaskB: CreditTaskB/CreditTaskB.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@ $(LIBS_B)

$(BUILD)/CreditTaskC: CreditTaskC/CreditTaskC.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $(INC_C) $< -o $@ $(LIBS_C)

run: run-a run-b run-c

run-a: $(BUILD)/CreditTaskA
	$(RUNNER) $<

run-b: $(BUILD)/CreditTaskB
	$(RUNNER) $< data/map.png $(BUILD)/map_out.png

run-c: $(BUILD)/CreditTaskC
	$(RUNNER) $< data/src.png data/pattern0.png data/pattern1.png

clean:
	rm -rf $(BUILD)
