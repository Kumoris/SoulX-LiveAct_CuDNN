"""Complete raw-video writes: dropping even one byte loses RGB alignment."""


def write_all(stream, data):
    """Write a contiguous bytes-like payload completely to a blocking stream.

    Raw FileIO.write may return fewer bytes than requested, including after an
    interrupted pipe write. Never advance to the next video chunk in that case.
    """
    view = memoryview(data).cast('B')
    offset = 0
    while offset < len(view):
        try:
            count = stream.write(view[offset:])
        except InterruptedError:
            continue
        if count is None or count <= 0:
            raise BrokenPipeError('Raw-video pipe made no write progress')
        if count > len(view) - offset:
            raise IOError('Raw-video writer reported an invalid byte count')
        offset += count
    stream.flush()
    return offset
