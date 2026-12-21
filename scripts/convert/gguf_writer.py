import struct


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def write_gguf(file, state, architecture, f16=False, metadata=None):
    def half(name, tensor):
        return f16 and name.endswith(".weight") and tensor.ndim in (2, 4)

    metadata = metadata or {}
    file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(state), 1 + len(metadata)))
    file.write(
        string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    )
    for key, value in metadata.items():
        file.write(string(key))
        if isinstance(value, int):
            file.write(struct.pack("<II", 4, value))
        elif isinstance(value, float):
            file.write(struct.pack("<If", 6, value))
        elif isinstance(value, list):
            file.write(struct.pack("<IIQ", 9, 8, len(value)))
            for item in value:
                file.write(string(item))
        else:
            data = value.astype("<u4", copy=False)
            file.write(struct.pack("<IIQ", 9, 4, data.size))
            file.write(data.tobytes())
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


def save_gguf(path, state, architecture, f16=False, metadata=None):
    file = path.open("xb")
    try:
        with file:
            write_gguf(file, state, architecture, f16, metadata)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
