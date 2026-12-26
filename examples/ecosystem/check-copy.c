// Host-only check of the generated wrapper ABI. This is not a GPU runtime.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  float *allocated, *aligned;
  int64_t offset, size[2], stride[2];
} Matrix;

extern void _mlir_ciface_roundtrip(Matrix *, Matrix *, Matrix *);

static float input[21], scratch[21], output[21];
static int stage;

void *gpuCreateStream(void *device, void *context) {
  assert(!device && !context && stage == 0);
  stage = 1;
  return &stage;
}

void gpuMemCopy(void *stream, void *dst, void *src, uint64_t bytes) {
  assert(stream == &stage && bytes == sizeof(input));
  assert((stage == 1 && src == input && dst == scratch) ||
         (stage == 2 && src == scratch && dst == output));
  memcpy(dst, src, bytes);
  ++stage;
}

void gpuStreamDestroy(void *stream) {
  assert(stream == &stage && stage == 3);
  stage = 4;
}

static Matrix matrix(float *buffer) {
  return (Matrix){buffer, buffer, 0, {3, 7}, {7, 1}};
}

int main(void) {
  for (int i = 0; i < 21; ++i)
    input[i] = (float)(i + 1);
  Matrix a = matrix(input), b = matrix(scratch), c = matrix(output);
  _mlir_ciface_roundtrip(&a, &b, &c);
  assert(stage == 4 && memcmp(input, output, sizeof(input)) == 0);
  puts("1 stream, 2 copies of 84 bytes, 21 matching values");
  return 0;
}
