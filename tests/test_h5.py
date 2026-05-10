import h5py
import numpy as np
with h5py.File("data/h5_cache/train.h5", "r") as f:
    table = f["table/table"]
    print("Column names:", table.dtype.names)
