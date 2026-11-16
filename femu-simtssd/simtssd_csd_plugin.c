/* SPDX-License-Identifier: Apache-2.0
 * FEMU CSD/CP program: gather one resolved AFDM or SLM memory range and
 * execute attention in the out-of-process hetGPU server. cparam1 selects
 * the MRS entry; cparam2 is the offset of 13 MemoryRange descriptors.
 * Every descriptor and page-table entry is relative to that MRS entry.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef SIMTSSD_CSD_REAL_HEADERS
#include "csd.h"
#else
#include "csd_args_shim.h"
#endif
#include "gpu_protocol.h"
#include "simtssd_engine.h"

#define N_RANGES 13
_Static_assert(sizeof(simtssd_range_t) == 64, "range ABI");

static int window(uint64_t addr, uint64_t len, uint64_t capacity) {
  return addr <= capacity && len <= capacity - addr;
}

static int shape(const simtssd_range_t* r, uint8_t kind, uint8_t dir,
                 uint8_t dtype, size_t len, uint8_t ndim, uint32_t a,
                 uint32_t b, uint32_t c) {
  return r->kind == kind && r->dir == dir && r->dtype == dtype &&
         r->length == len && r->ndim == ndim && r->dims[0] == a &&
         (ndim < 2 || r->dims[1] == b) && (ndim < 3 || r->dims[2] == c);
}

static int gather(const uint8_t* base, uint64_t capacity,
                  const simtssd_range_t* r, uint8_t* out) {
  if (!r->flags) {
    if (!window(r->addr, r->length, capacity)) return -1;
    memcpy(out, base + r->addr, r->length);
    return 0;
  }
  if (r->flags != SIMTSSD_RANGE_FLAG_PAGE_INDIRECT || !r->page_bytes) return -1;
  size_t pages = (r->length - 1) / r->page_bytes + 1;
  if (!window(r->addr, pages * sizeof(uint64_t), capacity)) return -1;
  size_t copied = 0;
  for (size_t i = 0; i < pages; i++) {
    uint64_t offset;
    memcpy(&offset, base + r->addr + i * sizeof(offset), sizeof(offset));
    size_t bytes = r->length - copied;
    if (bytes > r->page_bytes) bytes = r->page_bytes;
    if (!window(offset, bytes, capacity)) return -1;
    memcpy(out + copied, base + offset, bytes);
    copied += bytes;
  }
  return 0;
}

/* Returns zero only after the complete result has been copied back. A
 * failed/short server reply leaves the guest's output region unchanged. */
int64_t simtssd_fused_main(FemuCsdArgs* args) {
  if (!args || args->cparam1 < 0 || args->cparam1 >= args->numr ||
      !args->mr_addr || !args->mr_len || args->cparam2 < 0)
    return -1;
  int index = (int)args->cparam1;
  if (!args->mr_addr[index] || args->mr_len[index] <= 0) return -1;
  uint8_t* base = args->mr_addr[index];
  uint64_t capacity = (uint64_t)args->mr_len[index];
  simtssd_range_t r[N_RANGES];
  if (!window(args->cparam2, sizeof(r), capacity)) return -1;
  memcpy(r, base + args->cparam2, sizeof(r));
  if (r[2].dims[1] < r[5].dims[0]) return -1;
  simtssd_request_t h = {.heads = r[0].dims[0],
                         .n_ctx = r[0].dims[1],
                         .n_hkvd = r[5].dims[0],
                         .n_q = r[2].dims[1] - r[5].dims[0],
                         .d = r[0].dims[2]};
  h.scale = 1.0f / sqrtf((float)h.d);
  simtssd_sizes_t s;
  if (simtssd_sizes(&h, &s)) return -1;
  uint32_t rows = h.n_hkvd + h.n_q, total = h.n_ctx + h.n_q;
  for (int i = 0; i < 2; i++)
    if (!shape(&r[i], SIMTSSD_RANGE_KIND_NAND, 1, SIMTSSD_DTYPE_FP32, s.kv, 3,
               h.heads, h.n_ctx, h.d))
      return -1;
  for (int i = 2; i <= 4; i++)
    if (!shape(&r[i], SIMTSSD_RANGE_KIND_HOST, 1, SIMTSSD_DTYPE_FP32, s.rows, 3,
               h.heads, rows, h.d))
      return -1;
  if (!shape(&r[5], SIMTSSD_RANGE_KIND_HOST, 1, SIMTSSD_DTYPE_INT32,
             s.positions, 1, h.n_hkvd, 0, 0) ||
      !shape(&r[6], SIMTSSD_RANGE_KIND_HOST, 1, SIMTSSD_DTYPE_BOOL, s.mask, 2,
             rows, total, 0) ||
      !shape(&r[12], SIMTSSD_RANGE_KIND_HOST, 2, SIMTSSD_DTYPE_FP32, s.rows, 3,
             h.heads, rows, h.d))
    return -1;
  for (int i = 2; i <= 12; i++) {
    if (i >= 7 && i <= 11) continue; /* Scratch lives in the server. */
    if (r[i].flags || !window(r[i].addr, r[i].length, capacity)) return -1;
  }
  uint8_t *body = malloc(s.body), *output = malloc(s.rows);
  if (!body || !output) {
    free(body);
    free(output);
    return -1;
  }
  int rc = -1, fd = -1;
  memcpy(body, &h, sizeof(h));
  uint8_t* cur = body + sizeof(h);
  for (int i = 0; i < 7; i++) {
    if (gather(base, capacity, &r[i], cur)) goto done;
    cur += r[i].length;
  }
  const char* path = getenv("SIMTSSD_GPU_SOCK");
  if (!path || !*path) path = SIMTSSD_SOCKET_DEFAULT;
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  if (strlen(path) >= sizeof(addr.sun_path)) goto done;
  memcpy(addr.sun_path, path, strlen(path) + 1);
  fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0 || simtssd_socket_timeout(fd) ||
      connect(fd, (struct sockaddr*)&addr, sizeof(addr)))
    goto done;
  uint32_t len = (uint32_t)s.body, status;
  if (simtssd_send_all(fd, &len, sizeof(len)) ||
      simtssd_send_all(fd, body, s.body) ||
      simtssd_recv_all(fd, &status, sizeof(status)) || status ||
      simtssd_recv_all(fd, output, s.rows))
    goto done;
  memcpy(base + r[12].addr, output, s.rows);
  rc = 0;
done:
  if (fd >= 0) close(fd);
  free(output);
  free(body);
  return rc;
}
