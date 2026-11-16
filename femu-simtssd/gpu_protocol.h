/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SIMTSSD_GPU_PROTOCOL_H
#define SIMTSSD_GPU_PROTOCOL_H

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>

/* Local little-endian wire ABI. Positions are int32 on the wire, int64
 * in the canonical PTX kernels. No process pointers cross this socket. */
#define SIMTSSD_MAX_BODY (64u * 1024 * 1024)
#define SIMTSSD_SOCKET_DEFAULT "/tmp/simtssd-gpu.sock"
typedef struct {
  uint32_t heads, n_ctx, n_hkvd, n_q, d, reserved;
  float scale;
} simtssd_request_t;
_Static_assert(sizeof(simtssd_request_t) == 28, "request ABI");

typedef struct {
  size_t kv, rows, positions, mask, merged, scores, body;
} simtssd_sizes_t;

/* Bound each product before multiplying: geometry originates in a guest. */
static inline int simtssd_product(size_t a, size_t b, size_t* out) {
  if (a > SIMTSSD_MAX_BODY || (b && a > SIMTSSD_MAX_BODY / b)) return -1;
  *out = a * b;
  return 0;
}

static inline int simtssd_sizes(const simtssd_request_t* h,
                                simtssd_sizes_t* s) {
  if (!h->heads || !h->n_ctx || !h->d || h->n_hkvd > h->n_ctx ||
      h->n_ctx > INT_MAX || h->n_q > INT_MAX - h->n_ctx || h->heads > INT_MAX ||
      h->d > INT_MAX || h->reserved || !isfinite(h->scale))
    return -1;
  size_t rows = (size_t)h->n_hkvd + h->n_q;
  size_t total = (size_t)h->n_ctx + h->n_q, hd;
  if (!rows || simtssd_product(h->heads, h->d, &hd) ||
      simtssd_product(hd, 4, &hd) || simtssd_product(hd, h->n_ctx, &s->kv) ||
      simtssd_product(hd, rows, &s->rows) ||
      simtssd_product(h->n_hkvd, 4, &s->positions) ||
      simtssd_product(rows, total, &s->mask) ||
      simtssd_product(hd, total, &s->merged) ||
      simtssd_product(h->heads, s->mask, &s->scores) ||
      simtssd_product(s->scores, 4, &s->scores))
    return -1;
  s->body = sizeof(*h) + 2 * s->kv + 3 * s->rows + s->positions + s->mask;
  return s->body <= SIMTSSD_MAX_BODY ? 0 : -1;
}

static inline int simtssd_recv_all(int fd, void* buf, size_t len) {
  unsigned char* p = buf;
  while (len) {
    ssize_t n = recv(fd, p, len, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

static inline int simtssd_send_all(int fd, const void* buf, size_t len) {
  const unsigned char* p = buf;
  while (len) {
    ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

/* A stalled or disconnected compute peer must not hang a FEMU worker. */
static inline int simtssd_socket_timeout(int fd) {
  struct timeval timeout = {.tv_sec = 30};
  return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
         setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}
#endif
