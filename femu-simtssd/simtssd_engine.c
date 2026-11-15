/* SPDX-License-Identifier: Apache-2.0
 *
 * SIMT SSD hetgpu engine implementation (see simtssd_engine.h).
 *
 * CUDA driver API + NVRTC are resolved via dlopen/dlsym so this file
 * compiles with a plain C toolchain and no CUDA dev headers — drop it
 * into the FEMU tree (hw/femu/simtssd/) and add simtssd_engine.o to
 * the femu-obj list; -ldl is the only extra link requirement.
 */

/* Standard */
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simtssd_engine.h"

_Static_assert(sizeof(simtssd_range_t) == 64, "range wire size must be 64");

#define CHECK(expr)                                                    \
    do {                                                               \
        int _rc = (expr);                                              \
        if (_rc != 0) {                                                \
            return _rc;                                                \
        }                                                              \
    } while (0)

#define ERR_PROGRAM 1
#define ERR_RANGE 2
#define ERR_CUDA 3
#define ERR_SUPPORT 4

/* The kernel source is embedded verbatim from the shared .cu so the
 * FEMU-side engine and the Python executor compile byte-identical
 * PTX. Regenerate with: awk '1' of the .cu (see README). */
#include "simtssd_kernels_src.h"

typedef struct simtssd_op {
    uint8_t kind;
    uint8_t dst;
    uint8_t src_a;
    uint8_t src_b;
    uint8_t mask_range;
    uint8_t flags;
    float param;
} simtssd_op_t;

typedef struct simtssd_program {
    int id;
    int num_ranges;
    int num_ops;
    simtssd_op_t *ops;
    int activated;
} simtssd_program_t;

struct simtssd_engine {
    void *libcuda;
    void *libnvrtc;
    void *module;
    void *fn_filter_merge;
    void *fn_matmul;
    void *fn_softmax;
    void *stream;
    simtssd_program_t programs[64];
    int next_program_id;
};

/* ---- dlsym prototypes (driver API, minimal subset) ---- */
typedef int (*pfn_culaunch)(void *, unsigned, unsigned, unsigned, unsigned,
                            unsigned, unsigned, unsigned, void *, void **,
                            void **);
typedef int (*pfn_curet)(void *, const void *, unsigned long long,
                         unsigned long long, void *);
typedef int (*pfn_cualloc)(void **, unsigned long long);
typedef int (*pfn_cufree)(void *);

/* ---- tiny helpers ---- */

/* CUDA 4.0 split 64-bit memory APIs into _v2 entry points; the
 * undecorated names bind to the legacy context entry point and fail
 * with CUDA_ERROR_INVALID_CONTEXT on a primary context. Prefer _v2. */
static void *dlsym2(void *handle, const char *v2, const char *v1) {
    void *p = dlsym(handle, v2);
    return p ? p : dlsym(handle, v1);
}

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static float rdf32(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static int fail(int code, const char *fmt, ...) {
    (void)fmt;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    return code;
}

/* ---- NVRTC + module loading ---- */

typedef int (*pfn_nvrtc_create)(void **, const char *, const char *, int,
                                const char **, const char **);
typedef int (*pfn_nvrtc_compile)(void *, int, const char **);
typedef int (*pfn_nvrtc_get_ptx_size)(void *, unsigned long long *);
typedef int (*pfn_nvrtc_get_ptx)(void *, char *);

static int engine_compile_kernels(simtssd_engine_t *e) {
    pfn_nvrtc_create nvrtcCreateProgram =
        (pfn_nvrtc_create)dlsym(e->libnvrtc, "nvrtcCreateProgram");
    pfn_nvrtc_compile nvrtcCompileProgram =
        (pfn_nvrtc_compile)dlsym(e->libnvrtc, "nvrtcCompileProgram");
    pfn_nvrtc_get_ptx_size nvrtcGetPTXSize =
        (pfn_nvrtc_get_ptx_size)dlsym(e->libnvrtc, "nvrtcGetPTXSize");
    pfn_nvrtc_get_ptx nvrtcGetPTX =
        (pfn_nvrtc_get_ptx)dlsym(e->libnvrtc, "nvrtcGetPTX");
    int (*cuModuleLoadData)(void *, const void *) =
        (int (*)(void *, const void *))dlsym(e->libcuda, "cuModuleLoadData");
    int (*cuModuleGetFunction)(void **, void *, const char *) =
        (int (*)(void **, void *, const char *))dlsym(e->libcuda,
                                                      "cuModuleGetFunction");
    if (!nvrtcCreateProgram || !nvrtcCompileProgram || !nvrtcGetPTXSize ||
        !nvrtcGetPTX || !cuModuleLoadData || !cuModuleGetFunction) {
        return ERR_SUPPORT;
    }

    void *prog = NULL;
    char name[] = "simtssd_hetgpu_kernels";
    char opt0[] = "--std=c++17";
    char opt1[] = "-arch=compute_80";
    char *opts[2] = {opt0, opt1};
    if (nvrtcCreateProgram(&prog, g_simtssd_kernels_src, name, 0, NULL,
                           NULL) != 0 ||
        nvrtcCompileProgram(prog, 2, (const char **)opts) != 0) {
        return ERR_CUDA;
    }
    unsigned long long ptx_size = 0;
    if (nvrtcGetPTXSize(prog, &ptx_size) != 0) {
        return ERR_CUDA;
    }
    char *ptx = (char *)malloc(ptx_size);
    if (!ptx || nvrtcGetPTX(prog, ptx) != 0) {
        free(ptx);
        return ERR_CUDA;
    }
    int rc = cuModuleLoadData(&e->module, ptx);
    free(ptx);
    if (rc != 0) {
        return ERR_CUDA;
    }
    if (cuModuleGetFunction(&e->fn_filter_merge, e->module,
                            "simtssd_filter_merge") != 0 ||
        cuModuleGetFunction(&e->fn_matmul, e->module, "simtssd_matmul") != 0 ||
        cuModuleGetFunction(&e->fn_softmax, e->module,
                            "simtssd_softmax_masked") != 0) {
        return ERR_CUDA;
    }
    return 0;
}

simtssd_engine_t *simtssd_engine_create(int device_index) {
    simtssd_engine_t *e = (simtssd_engine_t *)calloc(1, sizeof(*e));
    if (!e) {
        return NULL;
    }
    e->libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    e->libnvrtc = dlopen("libnvrtc.so.12", RTLD_NOW | RTLD_LOCAL);
    if (!e->libnvrtc) {
        e->libnvrtc = dlopen("libnvrtc.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!e->libcuda || !e->libnvrtc) {
        fail(ERR_SUPPORT, "simtssd: dlopen(libcuda/libnvrtc) failed");
        free(e);
        return NULL;
    }

    int (*cuInit)(unsigned) = (int (*)(unsigned))dlsym(e->libcuda, "cuInit");
    int (*cuDeviceGet)(void *, int) =
        (int (*)(void *, int))dlsym(e->libcuda, "cuDeviceGet");
    int (*cuCtxSetCurrent)(void *) =
        (int (*)(void *))dlsym(e->libcuda, "cuCtxSetCurrent");
    int (*cuDevicePrimaryCtxRetain)(void **, void *) =
        (int (*)(void **, void *))dlsym(e->libcuda,
                                        "cuDevicePrimaryCtxRetain");
    int (*cuStreamCreate)(void **, unsigned) =
        (int (*)(void **, unsigned))dlsym(e->libcuda, "cuStreamCreate");
    if (!cuInit || !cuDeviceGet || !cuCtxSetCurrent ||
        !cuDevicePrimaryCtxRetain || !cuStreamCreate) {
        fail(ERR_SUPPORT, "simtssd: driver symbols missing");
        free(e);
        return NULL;
    }
    void *dev = NULL;
    void *ctx = NULL;
    if (cuInit(0) != 0 || cuDeviceGet(&dev, device_index) != 0 ||
        cuDevicePrimaryCtxRetain(&ctx, dev) != 0 ||
        cuCtxSetCurrent(ctx) != 0 || cuStreamCreate(&e->stream, 0) != 0) {
        fail(ERR_CUDA, "simtssd: CUDA init failed");
        free(e);
        return NULL;
    }
    if (engine_compile_kernels(e) != 0) {
        fail(ERR_CUDA, "simtssd: kernel compile/load failed");
        free(e);
        return NULL;
    }
    return e;
}

void simtssd_engine_free(simtssd_engine_t *e) {
    if (!e) {
        return;
    }
    for (int i = 0; i < 64; i++) {
        free(e->programs[i].ops);
    }
    dlclose(e->libnvrtc);
    dlclose(e->libcuda);
    free(e);
}

/* ---- program parsing (program.py wire format) ---- */

int simtssd_engine_load_program(simtssd_engine_t *e, const uint8_t *blob,
                                uint32_t len) {
    /* Header: "SSDP" magic, u16 version, u16 num_ops, u16 num_ranges,
     * u32 reserved = 14 bytes, then 32-byte op records. */
    if (len < 14 || memcmp(blob, "SSDP", 4) != 0 ||
        (blob[4] | (blob[5] << 8)) != 1) {
        return -ERR_PROGRAM;
    }
    int num_ops = (int)(blob[6] | (blob[7] << 8));
    int num_ranges = (int)(blob[8] | (blob[9] << 8));
    if (num_ops <= 0 || num_ops > 256 || num_ranges <= 0 || num_ranges > 255 ||
        len < (uint32_t)(14 + num_ops * 32)) {
        return -ERR_PROGRAM;
    }
    simtssd_program_t *p = &e->programs[e->next_program_id % 64];
    free(p->ops);
    p->ops = (simtssd_op_t *)calloc((size_t)num_ops, sizeof(simtssd_op_t));
    if (!p->ops) {
        return -ERR_SUPPORT;
    }
    for (int i = 0; i < num_ops; i++) {
        const uint8_t *r = blob + 14 + (size_t)i * 32;
        p->ops[i].kind = r[0];
        p->ops[i].dst = r[1];
        p->ops[i].src_a = r[2];
        p->ops[i].src_b = r[3];
        p->ops[i].mask_range = r[4];
        p->ops[i].flags = r[6];
        p->ops[i].param = rdf32(r + 12);
    }
    p->num_ops = num_ops;
    p->num_ranges = num_ranges;
    p->activated = 0;
    int id = e->next_program_id++;
    p->id = id;
    return id;
}

int simtssd_engine_activate_program(simtssd_engine_t *e, int program_id) {
    if (program_id < 0 || program_id >= e->next_program_id) {
        return -ERR_PROGRAM;
    }
    e->programs[program_id % 64].activated = 1;
    return 0;
}

int simtssd_engine_delete_program(simtssd_engine_t *e, int program_id) {
    if (program_id < 0 || program_id >= e->next_program_id) {
        return -ERR_PROGRAM;
    }
    simtssd_program_t *p = &e->programs[program_id % 64];
    free(p->ops);
    p->ops = NULL;
    p->num_ops = 0;
    p->activated = 0;
    return 0;
}

/* ---- fused execution ---- */

static int launch1(simtssd_engine_t *e, void *fn, void **params,
                   unsigned long long blocks) {
    pfn_culaunch cuLaunchKernel =
        (pfn_culaunch)dlsym(e->libcuda, "cuLaunchKernel");
    if (!cuLaunchKernel) {
        return ERR_SUPPORT;
    }
    return cuLaunchKernel(fn, (unsigned)blocks, 1, 1, 256, 1, 1, 0, e->stream,
                          params, NULL)
               ? ERR_CUDA
               : 0;
}

static uint64_t *range_table(simtssd_engine_t *e, const simtssd_range_t *r,
                             const simtssd_callbacks_t *cb, int *n_entries) {
    (void)e;
    if (!(r->flags & SIMTSSD_RANGE_FLAG_PAGE_INDIRECT) || r->page_bytes == 0) {
        return NULL;
    }
    /* The page table rides at `addr` (a host pointer the glue resolves)
     * and carries ceil(length / page_bytes) u64 entries. */
    int n = (int)((r->length + r->page_bytes - 1) / r->page_bytes);
    void *tbl = cb->host_resolve(cb->ctx, r->addr,
                                 (uint64_t)n * sizeof(uint64_t));
    if (!tbl) {
        return NULL;
    }
    *n_entries = n;
    return (uint64_t *)tbl;

}

static int gather_nand(simtssd_engine_t *e, const simtssd_range_t *r,
                       const simtssd_callbacks_t *cb, uint8_t **out,
                       uint64_t *out_len) {
    if (r->flags & SIMTSSD_RANGE_FLAG_PAGE_INDIRECT) {
        int n = 0;
        uint64_t *tbl = range_table(e, r, cb, &n);
        if (!tbl || r->page_bytes == 0) {
            return -ERR_RANGE;
        }
        /* Entries cover ceil(length / page_bytes) pages; the callback
         * trims the final partial page against total_len. */
        int needed = (int)((r->length + r->page_bytes - 1) / r->page_bytes);
        if (needed > n) {
            return -ERR_RANGE;
        }
        uint8_t *buf = (uint8_t *)malloc(r->length);
        if (!buf ||
            cb->read_pages(cb->ctx, tbl, needed, r->page_bytes, buf,
                           r->length) != 0) {
            free(buf);
            return -ERR_RANGE;
        }
        *out = buf;
        *out_len = r->length;
    } else {
        /* Contiguous NAND window: the glue resolves it through its
         * flash model so reads still cost FEMU-modeled latency. */
        uint8_t *buf = (uint8_t *)malloc(r->length);
        if (!buf || cb->read_pages(cb->ctx, &r->addr, 1, (uint32_t)r->length,
                                   buf, r->length) != 0) {
            free(buf);
            return -ERR_RANGE;
        }
        *out = buf;
        *out_len = r->length;
    }
    return 0;
}

/* GPU buffers staging: host -> device copies ride dlsym'd memcpys. */
typedef int (*pfn_cudtoh)(void *, const void *, unsigned long long,
                          unsigned long long, void *);

static int engine_stage_in(simtssd_engine_t *e, pfn_cualloc cuMemAlloc,
                           pfn_curet cuMemcpyHtoD, const void *host,
                           uint64_t len, void **dev) {
    if (cuMemAlloc(dev, len ? len : 1) != 0) {
        return ERR_CUDA;
    }
    if (len && cuMemcpyHtoD(*dev, host, len, 0, e->stream) != 0) {
        return ERR_CUDA;
    }
    return 0;
}

int simtssd_engine_execute_fused(simtssd_engine_t *e, int program_id,
                                 const simtssd_range_t *ranges, int n_ranges,
                                 const simtssd_callbacks_t *cb) {
    if (program_id < 0 || program_id >= e->next_program_id) {
        return -ERR_PROGRAM;
    }
    simtssd_program_t *p = &e->programs[program_id % 64];
    if (!p->activated || n_ranges != p->num_ranges) {
        return -ERR_PROGRAM;
    }
    /* Validate the op sequence is the fused skeleton (2 merges, 2
     * matmuls, softmax, reduce) so the fixed dataflow below is safe. */
    static const uint8_t expect[] = {
        SIMTSSD_OP_FILTER_MERGE, SIMTSSD_OP_FILTER_MERGE,
        SIMTSSD_OP_MATMUL,       SIMTSSD_OP_SOFTMAX_TILE,
        SIMTSSD_OP_MATMUL,       SIMTSSD_OP_LSE_REDUCE,
    };
    if (p->num_ops != (int)(sizeof(expect) / sizeof(expect[0]))) {
        return -ERR_PROGRAM;
    }
    for (int i = 0; i < p->num_ops; i++) {
        if (p->ops[i].kind != expect[i]) {
            return -ERR_PROGRAM;
        }
    }

    pfn_cualloc cuMemAlloc_ =
        (pfn_cualloc)dlsym2(e->libcuda, "cuMemAlloc_v2", "cuMemAlloc");
    pfn_cufree cuMemFree_ =
        (pfn_cufree)dlsym2(e->libcuda, "cuMemFree_v2", "cuMemFree");
    pfn_curet cuMemcpyHtoD_ = (pfn_curet)dlsym2(
        e->libcuda, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    pfn_curet cuMemcpyDtoH_ = (pfn_curet)dlsym2(
        e->libcuda, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
    int (*cuStreamSync)(void *) =
        (int (*)(void *))dlsym(e->libcuda, "cuStreamSynchronize");
    if (!cuMemAlloc_ || !cuMemFree_ || !cuMemcpyHtoD_ || !cuMemcpyDtoH_ ||
        !cuStreamSync) {
        return ERR_SUPPORT;
    }

    /* Shapes come from the descriptors' dims (heads, T, d). */
    const simtssd_range_t *rk = &ranges[0];
    const simtssd_range_t *rv = &ranges[1];
    const simtssd_range_t *rapp = &ranges[2];
    const simtssd_range_t *rq = &ranges[4];
    const simtssd_range_t *rpos = &ranges[5];
    const simtssd_range_t *rmask = &ranges[6];
    const simtssd_range_t *rout = &ranges[12];

    int heads = (int)rk->dims[0];
    int n_ctx = (int)rk->dims[1];
    int d = (int)rk->dims[2];
    int n_app = (int)rapp->dims[1];
    int n_hkvd = (int)rpos->dims[0];
    int n_q = n_app - n_hkvd;
    int total = n_ctx + n_q;
    int q_rows = n_hkvd + n_q;
    float scale = p->ops[2].param;

    uint8_t *kbuf = NULL;
    uint8_t *vbuf = NULL;
    uint64_t klen = 0;
    uint64_t vlen = 0;
    CHECK(gather_nand(e, rk, cb, &kbuf, &klen));
    CHECK(gather_nand(e, rv, cb, &vbuf, &vlen));

    void *d_pre_k = NULL;
    void *d_pre_v = NULL;
    void *d_app_k = NULL;
    void *d_app_v = NULL;
    void *d_q = NULL;
    void *d_pos = NULL;
    void *d_mask = NULL;
    void *d_km = NULL;
    void *d_vm = NULL;
    void *d_scores = NULL;
    void *d_probs = NULL;
    void *d_opart = NULL;
    void *d_ofinal = NULL;

    void *h_km = cb->host_resolve(cb->ctx, ranges[7].addr,
                                  ranges[7].length);
    void *h_vm = cb->host_resolve(cb->ctx, ranges[8].addr,
                                  ranges[8].length);
    void *h_scores = cb->host_resolve(cb->ctx, ranges[9].addr,
                                      ranges[9].length);
    void *h_probs = cb->host_resolve(cb->ctx, ranges[10].addr,
                                     ranges[10].length);
    void *h_ofinal = cb->host_resolve(cb->ctx, rout->addr, rout->length);
    void *h_appk = cb->host_resolve(cb->ctx, rapp->addr, rapp->length);
    void *h_appv = cb->host_resolve(cb->ctx, ranges[3].addr, ranges[3].length);
    void *h_q = cb->host_resolve(cb->ctx, rq->addr, rq->length);
    void *h_pos = cb->host_resolve(cb->ctx, rpos->addr, rpos->length);
    void *h_mask = cb->host_resolve(cb->ctx, rmask->addr, rmask->length);
    if (!h_km || !h_vm || !h_scores || !h_probs || !h_ofinal || !h_appk ||
        !h_appv || !h_q || !h_pos || !h_mask) {
        free(kbuf);
        free(vbuf);
        return -ERR_RANGE;
    }

    /* Positions travel as INT32 per the protocol; the kernel reads
     * long long, so widen on the host before staging. */
    long long *pos64 = (long long *)malloc((size_t)n_hkvd * sizeof(long long));
    if (!pos64) {
        free(kbuf);
        free(vbuf);
        return ERR_SUPPORT;
    }
    if (rpos->dtype == SIMTSSD_DTYPE_INT32) {
        const int *p32 = (const int *)h_pos;
        for (int i = 0; i < n_hkvd; i++) {
            pos64[i] = p32[i];
        }
    } else {
        memcpy(pos64, h_pos, (size_t)n_hkvd * sizeof(long long));
    }

#define STAGE(dst, src, len) \
    CHECK(engine_stage_in(e, cuMemAlloc_, cuMemcpyHtoD_, src, len, &dst))

    /* Staging note: pre K/V already gathered (contiguous host copies);
     * the filter kernel substitutes app rows on device. */
    STAGE(d_pre_k, kbuf, klen);
    STAGE(d_pre_v, vbuf, vlen);
    STAGE(d_app_k, h_appk, rapp->length);
    STAGE(d_app_v, h_appv, ranges[3].length);
    STAGE(d_q, h_q, rq->length);
    STAGE(d_pos, pos64, (uint64_t)n_hkvd * sizeof(long long));
    STAGE(d_mask, h_mask, rmask->length);
    CHECK(cuMemAlloc_(&d_km, (unsigned long long)rapp->length / n_app * total));
    CHECK(cuMemAlloc_(&d_vm, (unsigned long long)rapp->length / n_app * total));
    CHECK(cuMemAlloc_(&d_scores, sizeof(float) * (unsigned long long)heads *
                                       q_rows * total));
    CHECK(cuMemAlloc_(&d_probs, sizeof(float) * (unsigned long long)heads *
                                    q_rows * total));
    CHECK(cuMemAlloc_(&d_opart, sizeof(float) * (unsigned long long)heads *
                                    q_rows * d));
    CHECK(cuMemAlloc_(&d_ofinal, sizeof(float) * (unsigned long long)heads *
                                     q_rows * d));

    /* 1-2: filter merges. Scalar params must match the kernel
     * declarations exactly (cuLaunchKernel reads sizes from the PTX). */
    {
        unsigned long long n = (unsigned long long)total * heads * d;
        unsigned long long blocks = (n + 255) / 256;
        void *a = d_pre_k;
        void *o = d_km;
        int hkvd = n_hkvd;
        int nqq = n_q;
        void *params_k[] = {&a, &d_app_k, &d_pos, &o, &n_ctx, &hkvd, &nqq,
                            &heads, &d};
        CHECK(launch1(e, e->fn_filter_merge, params_k, blocks));
        void *a2 = d_pre_v;
        void *o2 = d_vm;
        void *params_v[] = {&a2, &d_app_v, &d_pos, &o2, &n_ctx, &hkvd, &nqq,
                            &heads, &d};
        CHECK(launch1(e, e->fn_filter_merge, params_v, blocks));
    }
    /* 3: scores = Q @ K^T * scale */
    {
        unsigned long long n = (unsigned long long)heads * q_rows * total;
        int tb = 1;
        void *params[] = {&d_q, &d_km, &d_scores, &heads, &q_rows, &d, &total,
                          &tb, &scale};
        CHECK(launch1(e, e->fn_matmul, params, (n + 255) / 256));
    }
    /* 4: masked softmax */
    {
        void *params[] = {&d_scores, &d_mask, &d_probs, &heads, &q_rows,
                          &total};
        CHECK(launch1(e, e->fn_softmax, params,
                      ((unsigned long long)heads * q_rows + 255) / 256));
    }
    /* 5: O_part = P @ V */
    {
        unsigned long long n = (unsigned long long)heads * q_rows * d;
        int tb0 = 0;
        float one = 1.0f;
        void *params[] = {&d_probs, &d_vm, &d_opart, &heads, &q_rows, &total,
                          &d, &tb0, &one};
        CHECK(launch1(e, e->fn_matmul, params, (n + 255) / 256));
    }
    /* 6: LSE reduce — normalized probs make the partial sum the final
     * output (numerically identical to the LSE merge). */
    {
        unsigned long long bytes =
            sizeof(float) * (unsigned long long)heads * q_rows * d;
        if (cuMemcpyDtoH_(h_ofinal, d_opart, bytes, 0, e->stream) != 0) {
            free(kbuf);
            free(vbuf);
            return ERR_CUDA;
        }
    }
    if (cuStreamSync(e->stream) != 0) {
        free(kbuf);
        free(vbuf);
        return ERR_CUDA;
    }
    /* Multi-channel + DRAM/SRAM counters are owned by the FEMU SSD
     * model: the glue charges femu's channel stats from these calls. */

    void *devs[] = {d_pre_k,  d_pre_v,  d_app_k, d_app_v, d_q,
                    d_pos,    d_mask,   d_km,    d_vm,    d_scores,
                    d_probs,  d_opart,  d_ofinal};
    for (unsigned long long i = 0; i < sizeof(devs) / sizeof(devs[0]); i++) {
        cuMemFree_(devs[i]);
    }
    free(pos64);
    free(kbuf);
    free(vbuf);
    return 0;
}
