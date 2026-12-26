#include <cstddef>
#include <cstdint>
#include <cstdio>

extern "C" int32_t record(int32_t *, int32_t *, int64_t, int64_t, int64_t,
                          int64_t, int32_t);
uint32_t deposit(uint32_t *, size_t, uint32_t);

int main() {
  int32_t a[] = {3, 10, 2, 6};
  uint32_t b[] = {3, 10, 2, 6};
  const auto oldA = record(a, a, 0, 4, 1, 1, 7);
  const auto oldB = deposit(b, 1, 7);
  std::printf("record: %d -> %d; deposit: %u -> %u\n", oldA, a[1], oldB, b[1]);
  return !(oldA == 10 && oldB == 10 && a[1] == 17 && b[1] == 17 &&
           a[0] == 3 && a[2] == 2 && a[3] == 6 &&
           b[0] == 3 && b[2] == 2 && b[3] == 6);
}
