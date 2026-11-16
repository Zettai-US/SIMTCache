/* SPDX-License-Identifier: Apache-2.0
 * Out-of-process SIMT SSD compute server. SIMTSSD_CUDA_LIBRARY selects
 * hetGPU's libnvcuda.so (or a native CUDA driver for comparison). NVRTC
 * compiles the canonical kernels once; no CUDA state enters QEMU.
 * Wire ABI and size limits are defined in gpu_protocol.h.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "gpu_protocol.h"
#include "simtssd_kernels_src.h"

/* CUDA driver ABI: CUdevice is int, CUdeviceptr is a 64-bit address.
 * Keep these declarations aligned with cuda.h, including copy arities. */
static struct {
  void *lib, *nvrtc, *context, *module;
  void *filter, *matmul, *softmax;
  int device;
  int (*init)(unsigned);
  int (*device_get)(int*, int);
  int (*create_context)(void**, unsigned, int);
  int (*destroy_context)(void*);
  int (*set_current)(void*);
  int (*load)(void**, const void*);
  int (*unload)(void*);
  int (*function)(void**, void*, const char*);
  int (*alloc)(uint64_t*, size_t);
  int (*free)(uint64_t);
  int (*htod)(uint64_t, const void*, size_t);
  int (*dtoh)(void*, uint64_t, size_t);
  int (*sync)(void);
  int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned,
                unsigned, unsigned, void*, void**, void**);
  int (*create_program)(void**, const char*, const char*, int,
                        const char* const*, const char* const*);
  int (*compile_program)(void*, int, const char* const*);
  int (*ptx_size)(void*, size_t*);
  int (*ptx)(void*, char*);
  int (*log_size)(void*, size_t*);
  int (*log)(void*, char*);
  int (*destroy_program)(void**);
} gpu;

enum { PRE, APP, Q, POS, MASK, KM, VM, SCORES, PROBS, OUT, COUNT };
/* The server handles one request at a time. Each buffer retains its largest
 * validated size (at most SIMTSSD_MAX_BODY) until shutdown, across geometries.
 */
static uint64_t mem[COUNT];
static size_t capacities[COUNT];

static volatile sig_atomic_t stopping;
static void stop_server(int signal_number) {
  (void)signal_number;
  stopping = 1;
}

static void cuda_close(void) {
  for (int i = 0; i < COUNT; i++)
    if (mem[i]) gpu.free(mem[i]);
  if (gpu.module) gpu.unload(gpu.module);
  if (gpu.context) gpu.destroy_context(gpu.context);
  if (gpu.nvrtc) dlclose(gpu.nvrtc);
  if (gpu.lib) dlclose(gpu.lib);
}

static int cuda_init(void) {
  const char* driver = getenv("SIMTSSD_CUDA_LIBRARY");
  if (!driver || !*driver) driver = "libcuda.so.1";
  gpu.lib = dlopen(driver, RTLD_NOW | RTLD_LOCAL);
  if (!gpu.lib) {
    fprintf(stderr, "gpu-server: cannot load %s: %s\n", driver, dlerror());
    return -1;
  }
  const char* compiler = getenv("SIMTSSD_NVRTC_LIBRARY");
  if (!compiler || !*compiler) compiler = "libnvrtc.so";
  gpu.nvrtc = dlopen(compiler, RTLD_NOW | RTLD_LOCAL);
  if (!gpu.nvrtc) {
    fprintf(stderr, "gpu-server: cannot load %s: %s\n", compiler, dlerror());
    return -1;
  }
#define LOAD(handle, field, symbol)                                       \
  do {                                                                    \
    *(void**)(&gpu.field) = dlsym(gpu.handle, symbol);                    \
    if (!gpu.field) {                                                     \
      fprintf(stderr, "gpu-server: missing %s: %s\n", symbol, dlerror()); \
      return -1;                                                          \
    }                                                                     \
  } while (0)
  LOAD(lib, init, "cuInit");
  LOAD(lib, device_get, "cuDeviceGet");
  LOAD(lib, create_context, "cuCtxCreate_v2");
  LOAD(lib, destroy_context, "cuCtxDestroy_v2");
  LOAD(lib, set_current, "cuCtxSetCurrent");
  LOAD(lib, load, "cuModuleLoadData");
  LOAD(lib, unload, "cuModuleUnload");
  LOAD(lib, function, "cuModuleGetFunction");
  LOAD(lib, alloc, "cuMemAlloc_v2");
  LOAD(lib, free, "cuMemFree_v2");
  LOAD(lib, htod, "cuMemcpyHtoD_v2");
  LOAD(lib, dtoh, "cuMemcpyDtoH_v2");
  LOAD(lib, sync, "cuCtxSynchronize");
  LOAD(lib, launch, "cuLaunchKernel");
  LOAD(nvrtc, create_program, "nvrtcCreateProgram");
  LOAD(nvrtc, compile_program, "nvrtcCompileProgram");
  LOAD(nvrtc, ptx_size, "nvrtcGetPTXSize");
  LOAD(nvrtc, ptx, "nvrtcGetPTX");
  LOAD(nvrtc, log_size, "nvrtcGetProgramLogSize");
  LOAD(nvrtc, log, "nvrtcGetProgramLog");
  LOAD(nvrtc, destroy_program, "nvrtcDestroyProgram");
#undef LOAD
  Dl_info info;
  if (dladdr((void*)gpu.init, &info))
    fprintf(stderr, "gpu-server: driver=%s\n", info.dli_fname);
  if (gpu.init(0) || gpu.device_get(&gpu.device, 0) ||
      gpu.create_context(&gpu.context, 0, gpu.device) ||
      gpu.set_current(gpu.context)) {
    fprintf(stderr, "gpu-server: driver initialization failed\n");
    return -1;
  }
  void* program = NULL;
  const char* options[] = {"--std=c++17", "--gpu-architecture=compute_80"};
  if (gpu.create_program(&program, g_simtssd_kernels_src, "simtssd.cu", 0, NULL,
                         NULL))
    return -1;
  int rc = gpu.compile_program(program, 2, options);
  if (rc) {
    size_t len = 0;
    if (!gpu.log_size(program, &len)) {
      char* log = malloc(len);
      if (log) {
        if (!gpu.log(program, log)) fprintf(stderr, "NVRTC: %s\n", log);
        free(log);
      }
    }
    gpu.destroy_program(&program);
    return -1;
  }
  size_t len = 0;
  rc = gpu.ptx_size(program, &len);
  char* ptx = rc ? NULL : malloc(len);
  if (!ptx || gpu.ptx(program, ptx)) rc = -1;
  if (!rc) rc = gpu.load(&gpu.module, ptx);
  free(ptx);
  gpu.destroy_program(&program);
  if (rc || gpu.function(&gpu.filter, gpu.module, "simtssd_filter_merge") ||
      gpu.function(&gpu.matmul, gpu.module, "simtssd_matmul") ||
      gpu.function(&gpu.softmax, gpu.module, "simtssd_softmax_masked")) {
    fprintf(stderr, "gpu-server: kernel module initialization failed (%d)\n",
            rc);
    return -1;
  }
  return 0;
}

static int launch(void* fn, void** args, size_t elements) {
  return gpu.launch(fn, (unsigned)((elements + 255) / 256), 1, 1, 256, 1, 1, 0,
                    NULL, args, NULL);
}

static int reserve(int index, size_t length) {
  if (capacities[index] >= length) return 0;
  /* Earlier work is synchronized before returning from compute, so resizing
   * never frees memory still used by a previous request's kernel. */
  if (mem[index]) {
    if (gpu.free(mem[index])) return -1;
    mem[index] = 0;
    capacities[index] = 0;
  }
  uint64_t ptr = 0;
  if (gpu.alloc(&ptr, length)) return -1;
  mem[index] = ptr;
  capacities[index] = length;
  return 0;
}

static int compute(const uint8_t* body, const simtssd_request_t* h,
                   const simtssd_sizes_t* s, float* out) {
  const uint8_t* pre = body + sizeof(*h);
  const uint8_t* app = pre + 2 * s->kv;
  const uint8_t* q = app + 2 * s->rows;
  const uint8_t* positions = q + s->rows;
  const uint8_t* mask = positions + s->positions;
  /* The public wire format is int32; the shared PTX ABI takes int64. */
  int64_t* pos64 = malloc(h->n_hkvd ? (size_t)h->n_hkvd * 8 : 8);
  if (!pos64) return -1;
  for (uint32_t i = 0; i < h->n_hkvd; i++) {
    int32_t pos;
    memcpy(&pos, positions + i * 4, 4);
    if (pos < 0 || (uint32_t)pos >= h->n_ctx || (i && pos <= pos64[i - 1])) {
      free(pos64);
      return -1;
    }
    pos64[i] = pos;
  }
  size_t lengths[COUNT] = {
      2 * s->kv, 2 * s->rows, s->rows,   h->n_hkvd ? (size_t)h->n_hkvd * 8 : 8,
      s->mask,   s->merged,   s->merged, s->scores,
      s->scores, s->rows};
  int rc = -1;
  for (int i = 0; i < COUNT; i++)
    if (reserve(i, lengths[i])) goto done;
  if (gpu.htod(mem[PRE], pre, lengths[PRE]) ||
      gpu.htod(mem[APP], app, lengths[APP]) || gpu.htod(mem[Q], q, s->rows) ||
      (h->n_hkvd && gpu.htod(mem[POS], pos64, lengths[POS])) ||
      gpu.htod(mem[MASK], mask, s->mask))
    goto done;
  int heads = h->heads, ctx = h->n_ctx, hkvd = h->n_hkvd, nq = h->n_q;
  int d = h->d, rows = hkvd + nq, total = ctx + nq, trans = 1, no_trans = 0;
  float scale = h->scale, one = 1.0f;
  uint64_t pre_v = mem[PRE] + s->kv, app_v = mem[APP] + s->rows;
  void* pk[] = {&mem[PRE], &mem[APP], &mem[POS], &mem[KM], &ctx,
                &hkvd,     &nq,       &heads,    &d};
  void* pv[] = {&pre_v, &app_v, &mem[POS], &mem[VM], &ctx,
                &hkvd,  &nq,    &heads,    &d};
  void* score[] = {&mem[Q], &mem[KM], &mem[SCORES], &heads, &rows,
                   &d,      &total,   &trans,       &scale};
  void* soft[] = {&mem[SCORES], &mem[MASK], &mem[PROBS], &heads, &rows, &total};
  void* output[] = {&mem[PROBS], &mem[VM], &mem[OUT], &heads, &rows,
                    &total,      &d,       &no_trans, &one};
  if (launch(gpu.filter, pk, s->merged / 4) ||
      launch(gpu.filter, pv, s->merged / 4) ||
      launch(gpu.matmul, score, s->scores / 4) ||
      launch(gpu.softmax, soft, (size_t)heads * rows) ||
      launch(gpu.matmul, output, s->rows / 4) || gpu.sync() ||
      gpu.dtoh(out, mem[OUT], s->rows))
    goto done;
  rc = 0;
done:
  /* A failed later launch can leave earlier launches in flight. */
  if (rc) gpu.sync();
  free(pos64);
  return rc;
}

static void serve(int fd) {
  uint32_t length, status = 1;
  if (simtssd_socket_timeout(fd) ||
      simtssd_recv_all(fd, &length, sizeof(length)))
    return;
  if (length < sizeof(simtssd_request_t) || length > SIMTSSD_MAX_BODY) {
    simtssd_send_all(fd, &status, sizeof(status));
    return;
  }
  uint8_t* body = malloc(length);
  if (!body || simtssd_recv_all(fd, body, length)) {
    free(body);
    return;
  }
  simtssd_request_t h;
  simtssd_sizes_t s = {0};
  memcpy(&h, body, sizeof(h));
  float* out = NULL;
  if (!simtssd_sizes(&h, &s) && s.body == length) {
    out = malloc(s.rows);
    if (out && !compute(body, &h, &s, out)) status = 0;
  }
  if (!simtssd_send_all(fd, &status, sizeof(status)) && !status)
    simtssd_send_all(fd, out, s.rows);
  free(out);
  free(body);
}

int main(void) {
  struct sigaction action = {.sa_handler = stop_server};
  sigemptyset(&action.sa_mask);
  sigaction(SIGTERM, &action, NULL);
  sigaction(SIGINT, &action, NULL);
  if (cuda_init()) {
    cuda_close();
    return 1;
  }
  const char* path = getenv("SIMTSSD_GPU_SOCK");
  if (!path || !*path) path = SIMTSSD_SOCKET_DEFAULT;
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  if (strlen(path) >= sizeof(addr.sun_path)) {
    fprintf(stderr, "gpu-server: socket path is too long\n");
    cuda_close();
    return 1;
  }
  memcpy(addr.sun_path, path, strlen(path) + 1);
  int srv = socket(AF_UNIX, SOCK_STREAM, 0);
  /* Never unlink a socket that might belong to another running server. */
  if (srv < 0 || bind(srv, (struct sockaddr*)&addr, sizeof(addr))) {
    perror("gpu-server: bind");
    if (srv >= 0) close(srv);
    cuda_close();
    return 1;
  }
  int rc = 0;
  if (listen(srv, 4)) {
    perror("gpu-server: listen");
    rc = 1;
  } else {
    fprintf(stderr, "gpu-server: ready on %s\n", path);
    while (!stopping) {
      int fd = accept(srv, NULL, NULL);
      if (fd < 0) {
        if (errno == EINTR) continue;
        perror("gpu-server: accept");
        rc = 1;
        break;
      }
      serve(fd);
      close(fd);
    }
  }
  close(srv);
  unlink(path);
  cuda_close();
  return rc;
}
