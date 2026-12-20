import struct


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def write_gguf(file, state, architecture, f16=False):
    def half(name, tensor):
        return f16 and name.endswith(".weight") and tensor.ndim in (2, 4)

    file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(state), 1))
    file.write(
        string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    )
    offset = 0
    for name, tensor in state.items():
        if not 1 <= tensor.ndim <= 4 or len(name.encode()) >= 64:
            raise ValueError(f"Unsupported tensor: {name}")
        file.write(string(name) + struct.pack("<I", tensor.ndim))
        dtype = int(half(name, tensor))
        file.write(
            struct.pack(f"<{tensor.ndim}QIQ", *reversed(tensor.shape), dtype, offset)
        )
        offset = (offset + tensor.numel() * (2 if dtype else 4) + 31) & ~31
    file.write(bytes(-file.tell() % 32))
    for name, tensor in state.items():
        dtype = "<f2" if half(name, tensor) else "<f4"
        data = tensor.detach().float().contiguous().numpy().astype(dtype, copy=False)
        file.write(memoryview(data).cast("B"))
        file.write(bytes(-file.tell() % 32))


def save_gguf(path, state, architecture, f16=False):
    file = path.open("xb")
    try:
        with file:
            write_gguf(file, state, architecture, f16)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
