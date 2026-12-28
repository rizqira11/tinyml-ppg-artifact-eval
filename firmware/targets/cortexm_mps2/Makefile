# Bare-metal ARM Cortex-M3 (MPS2-AN385) Makefile for tinyml_eval + TensorFlow Lite Micro.
#
# Usage:
#   make TFLM_DIR=/path/to/tflm_tree GEN_DIR=../../../results_SIMULASI/firmware_generated
#   make FDATA_SECTIONS=0 ...   # optional build without -fdata-sections (plain .bss test)

TFLM_DIR       ?=
GEN_DIR        ?= ../../../results_SIMULASI/firmware_generated
ARENA_BYTES    ?= 32768
FDATA_SECTIONS ?= 1
BUILD_DIR      ?= build

ifeq ($(strip $(TFLM_DIR)),)
$(error Set TFLM_DIR to a standalone TFLM tree created by tensorflow/lite/micro/tools/project_generation/create_tflm_tree.py)
endif

CC      := arm-none-eabi-gcc
CXX     := arm-none-eabi-g++
SIZE    := arm-none-eabi-size

CPU_FLAGS := -mcpu=cortex-m3 -mthumb -mfloat-abi=soft
ifeq ($(FDATA_SECTIONS),1)
SEC_FLAGS := -ffunction-sections -fdata-sections
GC_FLAGS  := -Wl,--gc-sections
else
SEC_FLAGS :=
GC_FLAGS  :=
endif

COMMON_FLAGS := $(CPU_FLAGS) -O2 $(SEC_FLAGS) -DTF_LITE_STATIC_MEMORY \
                -DTINYML_FEEDBACK_CONFIGURED=1 -DARENA_BYTES=$(ARENA_BYTES) \
                -DNDEBUG -fno-unwind-tables -fno-asynchronous-unwind-tables

INCLUDES := -I../.. -I$(GEN_DIR) \
            -I$(TFLM_DIR) \
            -I$(TFLM_DIR)/third_party/flatbuffers/include \
            -I$(TFLM_DIR)/third_party/gemmlowp \
            -I$(TFLM_DIR)/third_party/ruy \
            -I$(TFLM_DIR)/third_party/kissfft

CFLAGS   := $(COMMON_FLAGS) -std=c11 $(INCLUDES)
CXXFLAGS := $(COMMON_FLAGS) -std=c++17 -fno-rtti -fno-exceptions -fno-threadsafe-statics $(INCLUDES)
LDFLAGS  := $(CPU_FLAGS) -T mps2.ld -Wl,-Map=$(BUILD_DIR)/linker.map $(GC_FLAGS) \
            --specs=nano.specs --specs=nosys.specs -u _printf_float -Wl,--no-warn-rwx-segments

TFLM_CC := $(shell find $(TFLM_DIR)/tensorflow $(TFLM_DIR)/signal -name '*.cc' \
             ! -name '*_test.cc' ! -path '*/testing/*' ! -path '*/examples/*' \
             ! -path '*/xtensa/*' ! -path '*/cmsis_nn/*' ! -path '*/hexagon/*' \
             ! -path '*/ceva/*' ! -path '*/arc_mli/*' ! -path '*/riscv/*' 2>/dev/null)
TFLM_C  := $(shell find $(TFLM_DIR)/tensorflow $(TFLM_DIR)/signal $(TFLM_DIR)/third_party/kissfft -name '*.c' \
             ! -name '*_test.c' ! -path '*/testing/*' 2>/dev/null)

APP_CC  := ../../eval_main.cc platform_mps2.cc $(GEN_DIR)/model_data.cc
APP_S   := startup_mps2.S

OBJS := $(patsubst %.cc,$(BUILD_DIR)/obj/%.o,$(notdir $(APP_CC))) \
        $(BUILD_DIR)/obj/startup_mps2.o \
        $(patsubst $(TFLM_DIR)/%.cc,$(BUILD_DIR)/tflm/%.o,$(TFLM_CC)) \
        $(patsubst $(TFLM_DIR)/%.c,$(BUILD_DIR)/tflm/%.o,$(TFLM_C))

TARGET := $(BUILD_DIR)/tinyml_eval_mps2.elf

.PHONY: all clean

all: $(TARGET)
	$(SIZE) $(TARGET)

$(TARGET): $(OBJS) mps2.ld
	@mkdir -p $(dir $@)
	$(CXX) $(OBJS) $(LDFLAGS) -lm -lc -o $@

$(BUILD_DIR)/obj/eval_main.o: ../../eval_main.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/platform_mps2.o: platform_mps2.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/model_data.o: $(GEN_DIR)/model_data.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/startup_mps2.o: startup_mps2.S
	@mkdir -p $(dir $@)
	$(CC) $(CPU_FLAGS) -c $< -o $@

$(BUILD_DIR)/tflm/%.o: $(TFLM_DIR)/%.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -w -c $< -o $@

$(BUILD_DIR)/tflm/%.o: $(TFLM_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -w -c $< -o $@

clean:
	rm -rf $(BUILD_DIR)
