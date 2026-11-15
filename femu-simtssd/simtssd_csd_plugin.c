/* SPDX-License-Identifier: Apache-2.0
 *
 * SIMT SSD hetgpu engine as a FEMU CSD shared-library program.
 *
 * FEMU's CSD module (hw/femu/csd/) loads this .so through
 * g_module_open and calls the exported symbol with a FemuCsdArgs: the
 * memory ranges (an MRS the host registered) are already resolved to
 * host addresses, and the EXECUTE payload carries the SIMT SSD
 * descriptors. The plugin NVRTC-compiles the embedded kernels and
 * runs the fused attention on a real GPU — functional execution on
 * hardware, NAND/channel timing in FEMU's SSD model.
 *
 * Command contract (v1):
 * - With numr == 1 (the CSD path) every descriptor addresses the
 *   single AFDM: addr fields are byte offsets from its base, and
 *   cparam1 is that range's index (0). PAGE_INDIRECT table offsets are
 *   relative to the same base.
 */

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SIMTSSD_CSD_REAL_HEADERS
#include "csd.h"
#else
#include "csd_args_shim.h"
#endif

#include "simtssd_kernels_src.h"

#define N_RANGES 13

/* MemoryRange wire layout (protocol.py; page_bytes precedes flags so a
 * plain C struct needs no packing). */
typedef struct ssd_range {
    uint8_t kind;
    uint8_t dir;
    uint8_t ndim;
    uint8_t dtype;
    uint8_t _pad0[4];
    uint64_t addr;
    uint64_t length;
    uint32_t dims[8];
    uint32_t page_bytes;
    uint16_t flags;
    uint8_t _pad1[2];
} ssd_range_t;

#define FLAG_PAGE_INDIRECT 1
#define RANGE_KIND_NAND 0
#define RANGE_KIND_DRAM 1
#define RANGE_KIND_HOST 2

typedef int (*pfn_culaunch)(void *, unsigned, unsigned, unsigned, unsigned,
                            unsigned, unsigned, unsigned, void *, void **,
                            void **);
typedef int (*pfn_curet)(void *, const void *, unsigned long long,
                         unsigned long long, void *);
typedef int (*pfn_cualloc)(void **, unsigned long long);
typedef int (*pfn_cufree)(void *);

typedef struct ssd_cuda {
    void *libcuda;
    void *libnvrtc;
    void *module;
    void *ctx;
    void *fn_filter_merge;
    void *fn_matmul;
    void *fn_softmax;
    void *stream;
} ssd_cuda_t;

static ssd_cuda_t g_cuda;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_init_rc = -1;

/* CUDA 4.0 split 64-bit memory APIs into _v2 entry points; the
 * undecorated names bind to the legacy-context entry point and fail
 * with CUDA_ERROR_INVALID_CONTEXT on a primary context. Prefer _v2. */
static void *dlsym2(void *handle, const char *v2, const char *v1) {
    void *p = dlsym(handle, v2);
    return p ? p : dlsym(handle, v1);
}

static int cuda_init_locked(ssd_cuda_t *c) {
    int (*cuInit)(unsigned) = dlsym(c->libcuda, "cuInit");
    int (*cuDeviceGet)(void *, int) = dlsym(c->libcuda, "cuDeviceGet");
    int (*cuCtxSetCurrent)(void *) = dlsym(c->libcuda, "cuCtxSetCurrent");
    int (*cuDevicePrimaryCtxRetain)(void **, void *) =
        dlsym(c->libcuda, "cuDevicePrimaryCtxRetain");
    int (*cuStreamCreate)(void **, unsigned) =
        dlsym(c->libcuda, "cuStreamCreate");
    int (*cuModuleLoadData)(void **, const void *) =
        dlsym(c->libcuda, "cuModuleLoadData");
    int (*cuModuleGetFunction)(void **, void *, const char *) =
        dlsym(c->libcuda, "cuModuleGetFunction");
    int (*nvrtcCreateProgram)(void **, const char *, const char *, int,
                              const char **, const char **) =
        dlsym(c->libnvrtc, "nvrtcCreateProgram");
    int (*nvrtcCompileProgram)(void *, int, const char **) =
        dlsym(c->libnvrtc, "nvrtcCompileProgram");
    int (*nvrtcGetPTXSize)(void *, unsigned long long *) =
        dlsym(c->libnvrtc, "nvrtcGetPTXSize");
    int (*nvrtcGetPTX)(void *, char *) = dlsym(c->libnvrtc, "nvrtcGetPTX");
    if (!cuInit || !cuDeviceGet || !cuCtxSetCurrent ||
        !cuDevicePrimaryCtxRetain || !cuStreamCreate || !cuModuleLoadData ||
        !cuModuleGetFunction || !nvrtcCreateProgram || !nvrtcCompileProgram ||
        !nvrtcGetPTXSize || !nvrtcGetPTX) {
        return -1;
    }
    void *dev = NULL;
    void *ctx = NULL;
    int rc_init = cuInit(0);
    int rc_dev = rc_init ? -1 : cuDeviceGet(&dev, 0);
    int rc_ret = rc_dev ? -1 : cuDevicePrimaryCtxRetain(&ctx, dev);
    int rc_set = rc_ret ? -1 : cuCtxSetCurrent(ctx);
    c->ctx = ctx;
    fprintf(stderr, "simtssd: init thread=%p retain=%d setcur=%d\n",
            (void *)pthread_self(), rc_ret, rc_set);
    int rc_str = rc_set ? -1 : cuStreamCreate(&c->stream, 0);
    fprintf(stderr, "simtssd: cuInit=%d devGet=%d retain=%d setcur=%d "
            "stream=%d\n", rc_init, rc_dev, rc_ret, rc_set, rc_str);
    if (rc_init || rc_dev || rc_ret || rc_set || rc_str) {
        return -1;
    }
    void *prog = NULL;
    char name[] = "simtssd_hetgpu_kernels";
    char opt0[] = "--std=c++17";
    char opt1[] = "-arch=compute_80";
    char *opts[2] = {opt0, opt1};
    int nrc = nvrtcCreateProgram(&prog, g_simtssd_kernels_src, name, 0, NULL,
                                 NULL);
    int crc = nrc ? -1 : nvrtcCompileProgram(prog, 2, (const char **)opts);
    fprintf(stderr, "simtssd: nvrtc create=%d compile=%d\n", nrc, crc);
    if (crc) {
        unsigned long long log_size = 0;
        int (*nvrtcGetProgramLogSize)(void *, unsigned long long *) =
            dlsym(c->libnvrtc, "nvrtcGetProgramLogSize");
        char *log = NULL;
        int (*nvrtcGetProgramLog)(void *, char *) =
            dlsym(c->libnvrtc, "nvrtcGetProgramLog");
        if (nvrtcGetProgramLogSize) {
            nvrtcGetProgramLogSize(prog, &log_size);
            log = malloc(log_size ? log_size : 1);
            if (log && nvrtcGetProgramLog) {
                nvrtcGetProgramLog(prog, log);
                fprintf(stderr, "simtssd nvrtc log: %s\n", log);
            }
        }
        return -1;
    }
    unsigned long long ptx_size = 0;
    if (nvrtcGetPTXSize(prog, &ptx_size)) {
        return -1;
    }
    char *ptx = (char *)malloc(ptx_size);
    if (!ptx || nvrtcGetPTX(prog, ptx)) {
        free(ptx);
        return -1;
    }
    int rc = cuModuleLoadData(&c->module, ptx);
    free(ptx);
    if (rc || cuModuleGetFunction(&c->fn_filter_merge, c->module,
                                  "simtssd_filter_merge") ||
        cuModuleGetFunction(&c->fn_matmul, c->module, "simtssd_matmul") ||
        cuModuleGetFunction(&c->fn_softmax, c->module,
                            "simtssd_softmax_masked")) {
        return -1;
    }
    return 0;
}

static void cuda_once(void) {
    g_cuda.libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    g_cuda.libnvrtc = dlopen("libnvrtc.so.12", RTLD_NOW | RTLD_LOCAL);
    if (!g_cuda.libnvrtc) {
        g_cuda.libnvrtc = dlopen("libnvrtc.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_cuda.libcuda || !g_cuda.libnvrtc) {
        fprintf(stderr, "simtssd: dlopen failed: libcuda=%p libnvrtc=%p "
                "(%s / %s)\n", g_cuda.libcuda, g_cuda.libnvrtc,
                dlerror() ? dlerror() : "?", dlerror() ? dlerror() : "?");
        g_init_rc = -1;
        return;
    }
    g_init_rc = cuda_init_locked(&g_cuda);
}

/* The exported CSD entry point: int64_t fn(FemuCsdArgs *args);
 * return 0 on success, negative on failure (lands in the CQE status). */
static void cuda_lazy_init(void) {
    pthread_once(&g_once, cuda_once);
}



static int launch1(ssd_cuda_t *c, void *fn, const char *name,
                   void **params, unsigned long long blocks) {
    pfn_culaunch cuLaunchKernel =
        (pfn_culaunch)dlsym(c->libcuda, "cuLaunchKernel");
    const char *errname = NULL;
    int (*cuGetErrorName)(int, const char **) =
        dlsym(c->libcuda, "cuGetErrorName");
    if (!cuLaunchKernel) {
        return -1;
    }
    int rc = cuLaunchKernel(fn, (unsigned)blocks, 1, 1, 256, 1, 1, 0,
                            c->stream, params, NULL);
    if (rc && cuGetErrorName) {
        cuGetErrorName(rc, &errname);
        fprintf(stderr, "simtssd: launch %s failed: %s (blocks=%llu)\n",
                name, errname ? errname : "?", blocks);
    }
    return rc ? -1 : 0;
}

static int stage_in(ssd_cuda_t *c, pfn_cualloc cuMemAlloc,
                    pfn_curet cuMemcpyHtoD, const void *host, uint64_t len,
                    void **dev) {
    int arc = cuMemAlloc(dev, len ? len : 1);
    if (arc != 0) {
        const char *e = NULL;
        int (*cuGetErrorName)(int, const char **) =
            dlsym(c->libcuda, "cuGetErrorName");
        if (cuGetErrorName) cuGetErrorName(arc, &e);
        fprintf(stderr, "simtssd: stage alloc failed rc=%d (%s) len=%llu\n",
                arc, e ? e : "?", (unsigned long long)len);
        return -1;
    }
    if (len && cuMemcpyHtoD(*dev, host, len, 0, c->stream) != 0) {
        fprintf(stderr, "simtssd: stage H2D failed (len=%llu)\n",
                (unsigned long long)len);
        return -1;
    }
    return 0;
}

int64_t simtssd_fused_main(FemuCsdArgs *args) {
    /* No CUDA in this process: gather operands from the AFDM and ship
     * them to the GPU compute server (SIMTSSD_GPU_SOCK, default
     * /tmp/simtssd-gpu.sock), which returns O_final for the AFDM. */
    int kv_mr = (int)args->cparam1;
    uint64_t desc_off = (uint64_t)args->cparam2;
    const char *sock_path = getenv("SIMTSSD_GPU_SOCK");
    if (!sock_path || !*sock_path) {
        sock_path = "/tmp/simtssd-gpu.sock";
    }
    if (kv_mr < 0 || kv_mr >= args->numr || !args->mr_addr[kv_mr]) {
        fprintf(stderr, "simtssd: bad kv_mr %d (numr=%d)\n", kv_mr,
                args->numr);
        return -1;
    }
    uint8_t *kv_base = (uint8_t *)args->mr_addr[kv_mr];
    ssd_range_t r[N_RANGES];
    memcpy(r, kv_base + desc_off, sizeof(r));

    /* Gather operands into one request body:
     * header(28) + pre_k + pre_v + app_k + app_v + q + pos + mask. */
    int heads = (int)r[0].dims[0];
    int n_ctx = (int)r[0].dims[1];
    int d = (int)r[0].dims[2];
    int n_app = (int)r[2].dims[1];
    int n_hkvd = (int)r[5].dims[0];
    int n_q = n_app - n_hkvd;
    size_t kv_len = (size_t)r[0].length;
    size_t rows_len = (size_t)r[2].length;
    size_t q_len = (size_t)r[4].length;
    size_t pos_len = (size_t)r[5].length;
    size_t mask_len = (size_t)r[6].length;
    size_t body_len = 28 + kv_len * 2 + rows_len * 2 + q_len + pos_len +
                      mask_len;
    uint8_t *body = (uint8_t *)malloc(body_len);
    if (!body) {
        return -1;
    }
    uint8_t *cur = body;
    uint32_t h32 = (uint32_t)heads;
    uint32_t ctx32 = (uint32_t)n_ctx;
    uint32_t hk32 = (uint32_t)n_hkvd;
    uint32_t nq32 = (uint32_t)n_q;
    uint32_t dd32 = (uint32_t)d;
    uint32_t zero = 0;
    float scale = 1.0f / sqrtf((float)d);
    memcpy(cur, &h32, 4); cur += 4;
    memcpy(cur, &ctx32, 4); cur += 4;
    memcpy(cur, &hk32, 4); cur += 4;
    memcpy(cur, &nq32, 4); cur += 4;
    memcpy(cur, &dd32, 4); cur += 4;
    memcpy(cur, &zero, 4); cur += 4;
    memcpy(cur, &scale, 4); cur += 4;

    /* pre K/V: PAGE_INDIRECT gather or a contiguous window. */
    for (int i = 0; i < 2; i++) {
        ssd_range_t *rp = &r[i];
        if (rp->flags & FLAG_PAGE_INDIRECT) {
            int n = (int)((rp->length + rp->page_bytes - 1) / rp->page_bytes);
            const uint64_t *tbl = (const uint64_t *)(kv_base + rp->addr);
            for (int j = 0; j < n; j++) {
                size_t chunk = rp->page_bytes;
                if ((uint64_t)(j + 1) * rp->page_bytes > rp->length) {
                    chunk = rp->length - (uint64_t)j * rp->page_bytes;
                }
                memcpy(cur + (size_t)i * kv_len +
                           (size_t)j * rp->page_bytes,
                       kv_base + tbl[j], chunk);
            }
        } else {
            memcpy(cur + (size_t)i * kv_len, kv_base + rp->addr,
                   rp->length);
        }
    }
    cur += kv_len * 2;
    memcpy(cur, kv_base + r[2].addr, r[2].length); cur += rows_len;
    memcpy(cur, kv_base + r[3].addr, r[3].length); cur += rows_len;
    memcpy(cur, kv_base + r[4].addr, r[4].length); cur += q_len;
    memcpy(cur, kv_base + r[5].addr, pos_len); cur += pos_len;
    memcpy(cur, kv_base + r[6].addr, mask_len);

    /* Ship to the GPU server; O_final lands at r[12].addr in the AFDM. */
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        perror("simtssd: socket");
        free(body);
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "simtssd: connect to %s failed\n", sock_path);
        close(fd);
        free(body);
        return -1;
    }
    uint32_t net_len = (uint32_t)body_len;
    if (write(fd, &net_len, 4) != 4 ||
        write(fd, body, body_len) != (ssize_t)body_len) {
        fprintf(stderr, "simtssd: request send failed\n");
        close(fd);
        free(body);
        return -1;
    }
    uint32_t status = 1;
    if (read(fd, &status, 4) != 4 || status != 0) {
        fprintf(stderr, "simtssd: server status %u\n", status);
        close(fd);
        free(body);
        return -1;
    }
    size_t ofinal_len = (size_t)r[12].length;
    size_t got = 0;
    while (got < ofinal_len) {
        ssize_t n = read(fd, kv_base + r[12].addr + got, ofinal_len - got);
        if (n <= 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fd);
    free(body);
    return got == ofinal_len ? 0 : -1;
}
