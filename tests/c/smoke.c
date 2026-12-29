/* Strict C99 ABI smoke test for libzig-tensor. */
#include <math.h>
#include <string.h>

#include "zig_tensor.h"

int main(void) {
  zt_capabilities_t caps;
  memset(&caps, 0, sizeof caps);
  caps.size = sizeof caps;

  if (zt_version_v1() == 0) return 1;
  if (zt_capabilities_v1(&caps) != ZT_OK) return 2;
  if (caps.max_workers == 0) return 3;

  const uint8_t gguf_hdr[8] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
  if (zt_detect_format_v1(gguf_hdr, sizeof gguf_hdr) != 2) return 4;

  const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (zt_sgemm_v1(2, 2, 2, 1.0f, a, b, 0.0f, c) != ZT_OK) return 5;
  if (fabsf(c[0] - 19.0f) > 1e-4f || fabsf(c[3] - 50.0f) > 1e-4f) return 6;
  if (zt_sgemm_v1(2, 2, 2, 1.0f, NULL, b, 0.0f, c) != ZT_INVALID_ARGUMENT) return 7;
  return 0;
}
