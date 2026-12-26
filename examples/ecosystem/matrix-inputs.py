"""Small exact-integer reference for the f32 matrix multiplication example."""

import numpy as np

a = np.arange(128 * 64, dtype=np.int32).reshape(128, 64) % 7 - 3
b = np.arange(64 * 96, dtype=np.int32).reshape(64, 96) % 11 - 5
for name, array in (("a", a), ("b", b), ("answer", a @ b)):
    np.save(name, array.astype(np.float32))
