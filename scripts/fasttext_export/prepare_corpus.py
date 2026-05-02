#!/usr/bin/env python3
"""
将 Project Gutenberg 纯文本电子书整理成单行语料，供 FastText 训练。

只保留「START OF … GUTENBERG EBOOK」与「END OF …」之间的正文（大小写不敏感）；
去掉过短行，并可过滤希腊字母过多的行；输出 UTF-8，一行一段逻辑（已压成单行词序列）。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# 非字母数字视作空白分界，便于统一成小写拉丁词序列
NON_ALNUM = re.compile(r"[^a-z0-9]+", re.IGNORECASE)

def _strip_pg_boilerplate(text: str) -> str:
    """裁掉许可证头尾，仅保留电子书正文区间。"""
    lines = text.splitlines()
    start = None
    end = None
    upper_lines = [(i, ln) for i, ln in enumerate(lines)]
    for i, ln in upper_lines:
        u = ln.upper()
        if "START OF THE PROJECT GUTENBERG EBOOK" in u or (
            "*** START OF" in u and "PROJECT GUTENBERG EBOOK" in u
        ):
            start = i + 1
            break
    if start is None:
        return ""
    for j in range(start, len(lines)):
        u = lines[j].upper()
        if "END OF THE PROJECT GUTENBERG EBOOK" in u or (
            "*** END OF" in u and "PROJECT GUTENBERG EBOOK" in u
        ):
            end = j
            break
    if end is None:
        return "\n".join(lines[start:])
    return "\n".join(lines[start:end])


def _normalize_piece(text: str | None) -> list[str]:
    """小写化并按非字母数字切分；太短舍弃；可选丢弃希腊字母占比过高的行。"""
    if not text:
        return []
    out: list[str] = []
    for raw in text.splitlines():
        s = raw.lower()
        s = NON_ALNUM.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) < 3:
            continue
        # 希腊字母过多时多半是另一语种注释，跳过
        if sum(1 for c in raw if ord(c) >= 0x0370 and ord(c) <= 0x03FF) > len(raw) // 3 and len(
            raw.strip(),
        ) > 10:
            continue
        out.append(s)
    return out


def prepare_corpus(
    input_glob_parent: Path,
    output_path: Path,
    *,
    pattern: str = "*.txt",
) -> dict[str, int]:
    """遍历目录下匹配 ``pattern`` 的 txt，合并写入 ``output_path``。"""
    paths = sorted(input_glob_parent.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} under {input_glob_parent}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    line_count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fout:
        for p in paths:
            raw = p.read_text(encoding="utf-8", errors="replace")
            body = _strip_pg_boilerplate(raw)
            for line in _normalize_piece(body):
                fout.write(line + "\n")
                line_count += 1
    return {"files": len(paths), "lines": line_count, "written": str(output_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path("resources/g"), help="电子书 txt 目录")
    ap.add_argument("--output", type=Path, default=Path("resources/build/corpus.txt"), help="合并后的单行语料")
    ap.add_argument("--pattern", default="*.txt", help="在 input-dir 下使用的 glob")
    args = ap.parse_args()
    meta = prepare_corpus(args.input_dir, args.output, pattern=args.pattern)
    print(meta)


if __name__ == "__main__":
    main()
