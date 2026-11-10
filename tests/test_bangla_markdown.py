"""Markdown structure of the English->Bengali answer translation.

The frontend renders the Bengali answer with the same markdown renderer as the
English one, so translate_en_to_bn must emit well-formed markdown: bold header
lines, bullets and bold-led bullets survive, and the bold span never starts or
ends with whitespace (CommonMark would then show the raw "**").

No model is loaded: _translate_block is replaced by a fake that pads its
output with spaces, the way a real decode can.
"""
from agribot.translation.bangla_t5 import BanglaTranslator


def _translator():
    t = BanglaTranslator.__new__(BanglaTranslator)  # skip model loading
    t._translate_block = lambda text, max_length, num_beams: f"  বাং[{text}] "
    return t


def test_markdown_structure_survives_translation():
    src = (
        "**Symptoms:**\n"
        "- Brown spots on leaves.\n"
        "- **Cause:** a fungus.\n"
        "\n"
        "**Management**\n"
        "Plain closing line."
    )
    out = _translator().translate_en_to_bn(src).split("\n")
    assert out[0] == "**বাং[Symptoms]:**"
    assert out[1] == "- " + "  বাং[Brown spots on leaves.] "
    assert out[2] == "- **বাং[Cause]:**   বাং[a fungus.] "
    assert out[3] == ""
    assert out[4] == "**বাং[Management]**"


def test_bold_spans_have_no_inner_whitespace():
    out = _translator().translate_en_to_bn("**Symptoms:**\n- **Cause:** text")
    for line in out.split("\n"):
        start = line.find("**")
        if start == -1:
            continue
        end = line.find("**", start + 2)
        inner = line[start + 2:end]
        assert inner == inner.strip(), line


def test_unbalanced_marker_is_dropped():
    out = _translator().translate_en_to_bn("- **Moisture levels high")
    assert "**" not in out
