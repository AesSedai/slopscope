"""Gemma 4 text decoder settings."""


def flex_options(capability: tuple[int, int]) -> dict:
    # Triton's default tiles for 512-wide global heads exceed SM120 shared memory.
    if capability == (12, 0):
        return {"kernel_options": {"BLOCK_M": 32, "BLOCK_N": 16, "num_stages": 1}}
    return {}
