// Exercise the SDFG-to-MLIR route on the pinned 64-bit host ABI.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
  int32_t *allocated, *aligned;
  int64_t offset, size, stride;
} Vector;

extern void _mlir_ciface_sdfg(Vector *, Vector *, Vector *);

static Vector vector(int32_t *storage) {
  return (Vector){storage, storage + 1, 0, 4, 1};
}

int main(void) {
  int32_t x[] = {0, 2, 5, 8, 11, 0};
  int32_t y[] = {0, 1, 4, 7, 10, 0};
  int32_t z[] = {-1, 0, 0, 0, 0, -1};
  Vector a = vector(x), b = vector(y), c = vector(z);
  _mlir_ciface_sdfg(&a, &b, &c);
  for (int i = 1; i <= 4; ++i)
    assert(z[i] == x[i] + y[i]);
  assert(z[0] == -1 && z[5] == -1);
  printf("%d %d %d %d; guards intact\n", z[1], z[2], z[3], z[4]);
  return 0;
}
