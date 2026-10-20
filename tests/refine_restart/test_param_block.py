import io

import pytest

from tigris_tools.refine_restart.param_block import (
    MAX_PARAMETER_BYTES,
    PAR_END,
    parse_parameter_text,
    read_parameter_block,
)


def test_parse_and_patch_parameter_block():
    text = """<mesh>
nx1 = 64
nx2 = 64
nx3 = 512

<meshblock>
nx1 = 32
nx2 = 32
nx3 = 32
<par_end>
"""
    params = parse_parameter_text(text)
    assert params.get_int("mesh", "nx3") == 512

    patched = params.patched(
        {
            ("mesh", "nx1"): 128,
            ("mesh", "nx2"): 128,
            ("mesh", "nx3"): 1024,
            ("meshblock", "nx1"): 64,
        }
    )
    reparsed = parse_parameter_text(patched)
    assert reparsed.get_int("mesh", "nx1") == 128
    assert reparsed.get_int("mesh", "nx2") == 128
    assert reparsed.get_int("mesh", "nx3") == 1024
    assert reparsed.get_int("meshblock", "nx1") == 64
    assert patched.endswith("<par_end>\n")



def _block_with_par_end_at(end: int) -> bytes:
    head = b"<comment>\nk = 1\n"
    filler = b"# " + b"x" * (end - len(head) - len(PAR_END) - 3) + b"\n"
    return head + filler + PAR_END.encode("ascii") + b"\n"


def test_read_parameter_block_accepts_par_end_within_native_limit():
    data = _block_with_par_end_at(MAX_PARAMETER_BYTES)
    assert data.index(PAR_END.encode("ascii")) + len(PAR_END) == MAX_PARAMETER_BYTES
    params = read_parameter_block(io.BytesIO(data + b"\x00binary"))
    assert params.get_int("comment", "k") == 1


def test_read_parameter_block_rejects_par_end_beyond_native_limit():
    data = _block_with_par_end_at(MAX_PARAMETER_BYTES + 1)
    with pytest.raises(ValueError, match="exceeds"):
        read_parameter_block(io.BytesIO(data))


def test_patched_rejects_output_beyond_native_limit():
    params = parse_parameter_text(_block_with_par_end_at(MAX_PARAMETER_BYTES).decode("ascii"))
    with pytest.raises(ValueError, match="native"):
        params.patched({("comment", "k"): 1000000})
