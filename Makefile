NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17

BUILD := build

all: $(BUILD)/hello

$(BUILD)/hello: hello.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(BUILD):
	mkdir -p $(BUILD)

run: $(BUILD)/hello
	./$(BUILD)/hello

clean:
	rm -rf $(BUILD)

.PHONY: all run clean
