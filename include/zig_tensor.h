/*
 * zig-tensor C99 ABI.
 *
 * Every exported symbol carries a _v1 version suffix. Structs begin with `size` so fields can be
 * appended cleanly without breaking binary compatibility.
 */
#ifndef ZIG_TENSOR_H
#define ZIG_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum zt_status_t {
  ZT_OK = 0,
  ZT_INVALID_ARGUMENT = 1,
  ZT_INVALID_FORMAT = 2,
  ZT_OUT_OF_MEMORY = 3
} zt_status_t;

typedef struct zt_capabilities_t {
  uint32_t size;
  uint8_t use_accelerate;
  uint8_t use_metal;
  uint8_t cpu_variant;
  uint8_t _pad0;
  uint32_t max_workers;
} zt_capabilities_t;

uint32_t zt_version_v1(void);
zt_status_t zt_capabilities_v1(zt_capabilities_t *out);
uint32_t zt_detect_format_v1(const uint8_t *data, size_t len);
zt_status_t zt_sgemm_v1(
    size_t m,
    size_t n,
    size_t k,
    float alpha,
    const float *a,
    const float *b,
    float beta,
    float *c);

#ifdef __cplusplus
}
#endif

#endif /* ZIG_TENSOR_H */
