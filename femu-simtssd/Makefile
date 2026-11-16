CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -std=c11 -Wall -Wextra -Werror
BUILD ?= build
GUEST_HEADER ?= guest/simtssd_embed.h

.PHONY: all clean guest
all: $(BUILD)/gpu_server $(BUILD)/libsimtssd_fused.so

$(BUILD):
	mkdir -p $@

$(BUILD)/gpu_server: gpu_server.c gpu_protocol.h simtssd_kernels_src.h | $(BUILD)
	$(CC) $(CFLAGS) $< -ldl -lm -o $@

$(BUILD)/libsimtssd_fused.so: simtssd_csd_plugin.c gpu_protocol.h csd_args_shim.h simtssd_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $< -lm -o $@

guest: $(BUILD)/guest_test
$(BUILD)/guest_test: guest/simtssd_guest_test.c $(GUEST_HEADER) | $(BUILD)
	$(CC) $(CFLAGS) -DSIMTSSD_EMBED_HEADER='"$(abspath $(GUEST_HEADER))"' -static $< -lm -o $@

clean:
	rm -rf $(BUILD)
