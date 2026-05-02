#!/usr/bin/env python3
"""
流水线：数据清洗 → 词条合并 → gensim FastText → 写出 ``embeddings.w2v``

词表仅由 ``resources/*.txt`` 三份清单合并。

最终产物为 ``backend/data/embeddings.w2v``。调色投影子空间矩阵在
``backend/config/embedding.color-projection.json``（与引擎配置同目录，可用 ``COLOR_PROJECTION_PATH`` 覆盖），详见该文件 ``notes``。
中间产物（语料、词表、模型）置于 ``resources/build/``。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _find_repo(start: Path) -> Path:
    """从脚本所在路径向上查找，直到出现 ``backend/config/engine.config.json`` 作为仓库根。"""
    for base in [start, *start.parents]:
        if (base / "backend" / "config" / "engine.config.json").is_file():
            return base
    raise SystemExit(
        "Could not locate repo root (missing backend/config/engine.config.json). Run from the Thaumaturgy tree.",
    )


def _normalize_lex_tok(tok: str) -> str:
    return tok.strip().lower()


def _read_token_list_file(path: Path | None) -> list[str]:
    """读词条文件：跳过空行与 ``#`` 注释；保序；文件内去重。"""
    if path is None or not path.is_file():
        return []
    seen: set[str] = set()
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split("#", 1)[0].strip()
        if not t:
            continue
        n = _normalize_lex_tok(t)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _write_export_lexicon(
    *,
    necessary: Path,
    maybe: Path,
    everyday: Path,
    lexicon_out: Path,
) -> None:
    """必选 → 备选 → 日常名词，写出一行一词的导出词表。"""
    merged: list[str] = []
    seen: set[str] = set()

    def extend(items: list[str]) -> None:
        for tok in items:
            if tok and tok not in seen:
                seen.add(tok)
                merged.append(tok)

    extend(_read_token_list_file(necessary))
    extend(_read_token_list_file(maybe))
    extend(_read_token_list_file(everyday))

    lexicon_out.parent.mkdir(parents=True, exist_ok=True)
    lexicon_out.write_text("\n".join(merged) + "\n", encoding="utf-8")


def _run_step(cwd: Path, script: Path, args: list[str]) -> None:
    """在目录 ``cwd`` 下用当前 Python 解释器执行子脚本，失败则抛异常。"""
    subprocess.run([sys.executable, str(script), *args], cwd=cwd, check=True)


def _train_gensim_fasttext(
    corpus: Path,
    model_out: Path,
    *,
    dim: int,
    epoch: int,
    min_count: int,
    lr: float,
    thread: int,
) -> None:
    """用一行一句的语料训练 skip-gram FastText；子词范围 min_n ~ max_n，负采样等按下面固定。"""
    from gensim.models import FastText
    from gensim.models.word2vec import LineSentence

    model_out.parent.mkdir(parents=True, exist_ok=True)
    # 按行迭代，适合一行一段的预处理结果
    sentences = LineSentence(str(corpus))
    model = FastText(
        sentences=sentences,
        vector_size=int(dim),
        window=5,
        min_count=int(min_count),
        sg=1, # 1 = skip-gram
        workers=1 if os.name == "nt" else max(1, int(thread)),
        negative=5,
        epochs=int(epoch),
        alpha=float(lr),
        min_alpha=1e-4,
        min_n=3,
        max_n=6,
        seed=42,
    )
    model.save(str(model_out))


def _read_canonical_dim(engine_config: Path) -> int:
    """读取引擎配置里的 ``embedding.canonicalDim``，缺失或非法时用 128。"""
    import json

    if not engine_config.is_file():
        return 128
    raw = json.loads(engine_config.read_text(encoding="utf-8"))
    embedding = raw.get("embedding") or {}
    dim = embedding.get("canonicalDim")
    if isinstance(dim, (int, float)) and int(dim) == dim:
        return max(1, int(dim))
    return 128


def main() -> None:
    here = Path(__file__).resolve().parent
    repo = _find_repo(here)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path("resources/g"), help="原始电子书 txt 目录")
    ap.add_argument("--corpus-out", type=Path, default=Path("resources/build/corpus.txt"), help="合并后的训练语料输出路径")
    ap.add_argument("--necessary-tokens", type=Path, default=Path("resources/necessary_tokens.txt"), help="必选词条表")
    ap.add_argument("--maybe-tokens", type=Path, default=Path("resources/maybe_tokens.txt"), help="备选词条表")
    ap.add_argument("--everyday-nouns", type=Path, default=Path("resources/everyday_nouns.txt"), help="日常名词表")
    ap.add_argument("--lexicon-out", type=Path, default=Path("resources/build/export_lexicon.txt"), help="导出用词表路径")
    ap.add_argument("--model-out", type=Path, default=Path("resources/build/gensim_fasttext.model"), help="gensim 模型保存路径")
    ap.add_argument("--compact-dir", type=Path, default=Path("backend/data"), help="embeddings.w2v 输出目录")
    ap.add_argument("--engine-config", type=Path, default=Path("backend/config/engine.config.json"), help="引擎配置（canonicalDim 等）")
    ap.add_argument("--dim", type=int, default=None, help="词向量维度；默认从引擎配置读取")
    ap.add_argument("--epoch", type=int, default=25, help="训练轮数")
    ap.add_argument("--min-count", type=int, default=2, help="词频下限，低于则丢弃")
    ap.add_argument("--lr", type=float, default=0.05, help="初始学习率")
    ap.add_argument("--thread", type=int, default=4, help="训练线程数（非 Windows 生效）")
    ap.add_argument("--skip-corpus", action="store_true", help="跳过语料准备")
    ap.add_argument("--skip-lexicon", action="store_true", help="跳过词表合并")
    ap.add_argument("--skip-train", action="store_true", help="跳过模型训练")
    ap.add_argument("--skip-export", action="store_true", help="跳过导出紧凑文件")
    args = ap.parse_args()

    if not args.necessary_tokens.is_file():
        raise SystemExit(f"Missing required token list: {args.necessary_tokens}")

    prepare_script = here / "prepare_corpus.py"
    export_script = here / "export_word_vectors.py"

    # 1) 古腾堡正文抽取 + 规范化 → corpus.txt
    if not args.skip_corpus:
        _run_step(
            repo,
            prepare_script,
            [
                "--input-dir",
                str(args.input_dir),
                "--output",
                str(args.corpus_out),
            ],
        )

    # 2) 三份词条清单合并 → export_lexicon.txt
    if not args.skip_lexicon:
        _write_export_lexicon(
            necessary=args.necessary_tokens,
            maybe=args.maybe_tokens,
            everyday=args.everyday_nouns,
            lexicon_out=repo / args.lexicon_out,
        )

    # 训练维度与引擎一致，便于运行时直接载入
    dim = args.dim
    if dim is None:
        dim = _read_canonical_dim(repo / args.engine_config)

    # 3) FastText 训练 → *.model
    if not args.skip_train:
        if not args.corpus_out.is_file():
            raise SystemExit(f"Corpus missing: {args.corpus_out} (run without --skip-corpus)")
        _train_gensim_fasttext(
            repo / args.corpus_out,
            repo / args.model_out,
            dim=int(dim),
            epoch=args.epoch,
            min_count=args.min_count,
            lr=args.lr,
            thread=args.thread,
        )

    # 4) 按词表从模型取向量 → embeddings.w2v（投影子空间矩阵见 embedding.color-projection.json）
    if not args.skip_export:
        if not args.model_out.is_file():
            raise SystemExit(f"Model missing: {args.model_out}")
        ex_args = [
            "--model",
            str(args.model_out),
            "--lexicon",
            str(args.lexicon_out),
            "--engine-config",
            str(args.engine_config),
            "--compact-dir",
            str(args.compact_dir),
            "--strict",
        ]
        _run_step(repo, export_script, ex_args)

    print(
        {
            "ok": True,
            "corpus": str(args.corpus_out),
            "lexicon": str(args.lexicon_out),
            "model": str(args.model_out),
            "compact_dir": str(args.compact_dir),
        },
    )


if __name__ == "__main__":
    main()
