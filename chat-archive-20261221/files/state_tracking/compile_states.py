"""Compile the trained hard decoder without using any permutation labels.
The raw .bin is a row-major uint8 table indexed [input_id, previous_output_id].
The last column is the initial state. IDs are local to each task and seed.
"""
from pathlib import Path
import numpy as np


def compile_network(c, w):
    # W4, one scale per operation, same rounding as stress.py.
    step = np.maximum(1,(abs(w).max((1,2),keepdims=True)+6)//7)
    quantized = np.rint(w/step).astype(np.int64)*step
    scores = (c @ quantized) @ c[:-1].T
    return np.argmax(scores,axis=-1).astype(np.uint8)


def predict(table, tokens):
    state = table.shape[1]-1
    for token in tokens:
        state = int(table[token,state])
        yield state


def main():
    root=Path(__file__).resolve().parent/"runs"
    paths=sorted(root.glob("*.npz"))
    for ck in paths:
        with np.load(ck,allow_pickle=False) as f:
            table=compile_network(f["c"], f["w"])
        name=ck.with_suffix(".bin")
        table.tofile(name)
        assert np.array_equal(table, np.fromfile(name,dtype=np.uint8).reshape(table.shape))
    print(len(paths),"compiled models")
    # Keep the compiler independent from evaluation. Only now load test metadata.
    from verify import setup
    for ck in paths:
        task,seed=ck.stem.split("_")
        ground=setup(int(seed),task)
        artifact=np.fromfile(ck.with_suffix(".bin"),dtype=np.uint8).reshape(ground.shape)
        assert np.array_equal(ground,artifact)
    print("All compiled transitions agree with ground truth.")


if __name__=="__main__":
    main()
