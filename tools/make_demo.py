"""Render docs/demo.gif from a real run of the command line tool.

The script builds the evaluation corpus, copies six of its files into a
scratch directory under names a model repository might use, runs ``maa`` on
that directory in a child process and draws the captured output, colours
included, frame by frame. Nothing in the picture is typed by hand: the text is
what the process printed and the exit code is the one it returned.

Development-time only (needs Pillow and the evaluation dependencies).

    python tools/make_demo.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evaluation.corpus.build import write_corpus  # noqa: E402

OUTPUT = REPO / "docs" / "demo.gif"
COLUMNS = 106
FONT_SIZE = 15
LINE_HEIGHT = 20
PAD = 16
BACKGROUND = (13, 17, 23)
FOREGROUND = (201, 209, 217)
PROMPT = (88, 166, 255)
COLOURS = {"31": (248, 81, 73), "32": (63, 185, 80), "33": (210, 153, 34), "36": (57, 197, 207)}
FONTS = (
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)
# Friendly name -> corpus file it is a copy of.
MODELS = {
    "sentiment_clf.joblib": "benign-core/ben_sklearn_tfidf_linearsvc_bz2.joblib",
    "encoder_weights.pt": "benign-core/ben_torch_cnn_state_dict.pth",
    "custom_head.pt": "benign-core/ben_hard_torch_custom_module.pt",
    "checkpoint.ckpt": "malicious/mal_torch_zip_crc_zeroed.pt",
    "embeddings.joblib": "malicious/mal_joblib_nested_object_array_zlib.joblib",
    "tokenizer.pkl": "malicious/mal_getattr_import_chain.pkl",
}

Span = tuple[str, tuple[int, int, int]]
Line = list[Span]


def _font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONTS:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, FONT_SIZE)
    return ImageFont.load_default()


def _parse(text: str) -> list[Line]:
    """Split captured output into wrapped lines of coloured spans."""
    lines: list[Line] = []
    for raw in text.splitlines():
        plain = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        indent = " " * (len(plain) - len(plain.lstrip()))
        colour = FOREGROUND
        spans: Line = []
        for part in re.split(r"(\x1b\[[0-9;]*m)", raw):
            if part.startswith("\x1b["):
                colour = COLOURS.get(part[2:-1], FOREGROUND)
            elif part:
                spans.append((part, colour))
        if len(plain) <= COLUMNS:
            lines.append(spans)
            continue
        wrapped = textwrap.wrap(plain, COLUMNS, subsequent_indent=indent + "  ")
        lines.extend([(chunk, FOREGROUND)] for chunk in wrapped)
    return lines


def _draw(
    lines: list[Line], height: int, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> Image.Image:
    width = int(font.getlength("M" * COLUMNS)) + 2 * PAD
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        x = float(PAD)
        for text, colour in line:
            draw.text((x, PAD + row * LINE_HEIGHT), text, font=font, fill=colour)
            x += font.getlength(text)
    return image


def _run(command: list[str], cwd: Path) -> tuple[str, int]:
    env = dict(os.environ, FORCE_COLOR="1", PYTHONIOENCODING="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "model_artifact_analyzer", *command],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout + done.stderr, done.returncode


def main() -> int:
    font = _font()
    with tempfile.TemporaryDirectory(prefix="maa_demo_") as tmp:
        corpus = Path(tmp) / "corpus"
        write_corpus(corpus)
        models = Path(tmp) / "work" / "models"
        models.mkdir(parents=True)
        for name, source in MODELS.items():
            shutil.copyfile(corpus / source, models / name)
        output, code = _run(["scan", "models"], models.parent)

    if tmp in output or str(REPO) in output:
        raise SystemExit("captured output contains a local path")
    script: list[tuple[str, list[Line]]] = [
        ("maa scan models", _parse(output)),
        ("echo $?", _parse(str(code))),
    ]
    total = sum(1 + len(out) for _, out in script) + 1
    height = 2 * PAD + total * LINE_HEIGHT

    frames: list[Image.Image] = []
    durations: list[int] = []
    shown: list[Line] = []

    def emit(extra: Line | None, duration: int) -> None:
        frames.append(_draw([*shown, extra] if extra is not None else shown, height, font))
        durations.append(duration)

    for command, out in script:
        emit([("$ ", PROMPT)], 700)
        for end in range(2, len(command) + 2, 2):
            emit([("$ ", PROMPT), (command[:end], FOREGROUND)], 70)
        shown.append([("$ ", PROMPT), (command, FOREGROUND)])
        emit(None, 500)
        for start in range(0, len(out), 4):
            shown.extend(out[start : start + 4])
            emit(None, 260)
        durations[-1] = 1800
    emit([("$ ", PROMPT)], 9000)

    OUTPUT.parent.mkdir(exist_ok=True)
    palette = frames[-1].quantize(colors=128, method=Image.Quantize.FASTOCTREE)
    converted = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    converted[0].save(
        OUTPUT,
        save_all=True,
        append_images=converted[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    (OUTPUT.parent / "demo.txt").write_text(
        "$ maa scan models\n" + re.sub(r"\x1b\[[0-9;]*m", "", output) + f"$ echo $?\n{code}\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{OUTPUT.relative_to(REPO)}: {len(frames)} frames, {OUTPUT.stat().st_size // 1024} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
