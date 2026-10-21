from io import BytesIO

import pytest

from tigris_tools.refine_restart.param_block import (
    MAX_PARAMETER_BYTES,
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


def test_read_parameter_block_accepts_blocks_over_40_kib():
    # TIGRESS-NCR checkpoints carry ~41.7 KB of parameter text
    lines = "".join(f"key{i:05d} = {i}  # Default value added at run time\n" for i in range(1500))
    text = f"<problem>\n{lines}<par_end>\n"
    assert len(text) > 40 * 1024

    params = read_parameter_block(BytesIO(text.encode("ascii") + b"binary payload"))

    assert params.get_int("problem", "key01499") == 1499


def test_read_parameter_block_rejects_a_file_without_par_end():
    stream = BytesIO(b"x = 1\n" * (MAX_PARAMETER_BYTES // 6 + 2))

    with pytest.raises(ValueError, match="before <par_end>"):
        read_parameter_block(stream)
