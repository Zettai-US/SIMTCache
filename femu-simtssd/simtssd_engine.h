/* SPDX-License-Identifier: Apache-2.0
 *
 * SIMT SSD hetgpu engine for FEMU: the in-storage compute fabric of
 * the emulated SSD. Compiles with a plain C compiler (no CUDA dev
 * headers): libcuda and libnvrtc are dlopen'd at runtime, and the
 * compute kernels (simtssd_hetgpu_kernels.cu) are NVRTC-compiled to
 * PTX and launched on a real GPU — functional execution on hardware,
 * NAND/channel timing in FEMU's SSD model.
 *
 * Wire formats mirror protocol.py / program.py (keep in sync):
 *   - MemoryRange descriptor: 64 B little-endian
 *   - Program blob: 16 B header + 32 B op records
 */

#ifndef FEMU_SIMTSSD_ENGINE_H
#define FEMU_SIMTSSD_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* Protocol constants (mirror protocol.py). */
#define SIMTSSD_RANGE_KIND_NAND 0
#define SIMTSSD_RANGE_KIND_DRAM 1
#define SIMTSSD_RANGE_KIND_HOST 2

#define SIMTSSD_RANGE_DIR_READ 1
#define SIMTSSD_RANGE_DIR_WRITE 2

#define SIMTSSD_RANGE_FLAG_PAGE_INDIRECT 1

#define SIMTSSD_DTYPE_FP32 2
#define SIMTSSD_DTYPE_BOOL 5
#define SIMTSSD_DTYPE_INT32 6

#define SIMTSSD_OP_MATMUL 1
#define SIMTSSD_OP_SOFTMAX_TILE 2
#define SIMTSSD_OP_LSE_REDUCE 3
#define SIMTSSD_OP_FILTER_MERGE 4
#define SIMTSSD_OP_COPY 5

#define SIMTSSD_OPFLAG_TRANS_B 1
#define SIMTSSD_OPFLAG_MERGE_K 1
#define SIMTSSD_OPFLAG_MERGE_V 2
#define SIMTSSD_OPFLAG_MULTI_CHANNEL 4

/* MemoryRange wire layout (64 B). */
typedef struct simtssd_range {
    uint8_t kind;
    uint8_t dir;
    uint8_t ndim;
    uint8_t dtype;
    uint8_t _pad0[4];
    uint64_t addr;      /* LBA byte offset (NAND) / IOVA / host ptr */
    uint64_t length;    /* bytes */
    uint32_t dims[8];
    uint32_t page_bytes;
    uint16_t flags;
    uint8_t _pad1[2];
} simtssd_range_t;      /* static-asserted == 64 in the .c file */

/* Host-memory resolver: the glue maps a HOST_DMA descriptor address
 * (QEMU guest physical or IOVA) to a host virtual pointer. */
typedef void *(*simtssd_host_resolve_fn)(void *ctx, uint64_t addr,
                                         uint64_t length);

/* Page gatherer: reads `page_bytes` at each u64 NAND byte offset into
 * out, capping every entry (and the whole call) at `total_len` bytes so
 * a final partial page is trimmed. The FEMU glue routes this through
 * its flash model so page-read latencies land in the SSD timing. */
typedef int (*simtssd_read_pages_fn)(void *ctx, const uint64_t *offsets,
                                     int n, uint32_t page_bytes,
                                     uint8_t *out, uint64_t total_len);

typedef struct simtssd_callbacks {
    void *ctx;
    simtssd_host_resolve_fn host_resolve;
    simtssd_read_pages_fn read_pages;
} simtssd_callbacks_t;

typedef struct simtssd_engine simtssd_engine_t;

/* Lifecycle. */
simtssd_engine_t *simtssd_engine_create(int device_index);
void simtssd_engine_free(simtssd_engine_t *e);

/* Program lifecycle (blob = program.py wire format). */
int simtssd_engine_load_program(simtssd_engine_t *e, const uint8_t *blob,
                                uint32_t len);
int simtssd_engine_activate_program(simtssd_engine_t *e, int program_id);
int simtssd_engine_delete_program(simtssd_engine_t *e, int program_id);

/*
 * Execute the fused attention program. `ranges` are the 13 operands in
 * the documented fused_attn_prefill order; the op sequence is
 * validated against the loaded program. HOST_DMA outputs are written
 * through the host_resolve callback. Returns 0 on success.
 */
int simtssd_engine_execute_fused(simtssd_engine_t *e, int program_id,
                                 const simtssd_range_t *ranges, int n_ranges,
                                 const simtssd_callbacks_t *cb);

#endif /* FEMU_SIMTSSD_ENGINE_H */
