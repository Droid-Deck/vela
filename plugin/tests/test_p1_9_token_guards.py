#!/usr/bin/env python3
"""Regression test for P1-9: fg_tokens_stale and sr_tokens_stale must use
independent one-time per-appid guards (fgTokensFixed vs srTokensFixed) so
when both are stale on the same game they cannot overwrite each other or
ping-pong on failure / re-render.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_TSX = os.path.join(HERE, "..", "src", "index.tsx")


def test_independent_fg_and_sr_token_guards():
    with open(INDEX_TSX, encoding="utf-8") as f:
        src = f.read()

    # Both module-level guards must be declared independently.
    assert re.search(r"\blet\s+srTokensFixed\s*=\s*\"\"\s*;", src), "srTokensFixed declaration missing"
    assert re.search(r"\blet\s+fgTokensFixed\s*=\s*\"\"\s*;", src), "fgTokensFixed declaration missing"

    # Legacy shared-guard suffix pattern must be gone.
    assert "${game.appid}:fg" not in src, "fg_tokens_stale still shares srTokensFixed via :fg suffix"

    # fg_tokens_stale branch must read and write fgTokensFixed keyed by game.appid.
    fg_match = re.search(
        r"if\s*\([^)]*gs\.npu_extra\.fg_tokens_stale[^)]*fgTokensFixed\s*!==\s*game\.appid\)\s*\{\s*fgTokensFixed\s*=\s*game\.appid\s*;",
        src,
    )
    assert fg_match, "fg_tokens_stale branch does not guard/update fgTokensFixed = game.appid"

    # sr_tokens_stale branch must read and write srTokensFixed keyed by game.appid.
    sr_match = re.search(
        r"if\s*\([^)]*gs\.npu_extra\.sr_tokens_stale[^)]*srTokensFixed\s*!==\s*game\.appid\)\s*\{\s*srTokensFixed\s*=\s*game\.appid\s*;",
        src,
    )
    assert sr_match, "sr_tokens_stale branch does not guard/update srTokensFixed = game.appid"

    # Neither branch may touch the other branch's guard variable.
    fg_block_start = fg_match.start()
    sr_block_start = sr_match.start()
    assert fg_block_start < sr_block_start
    fg_block = src[fg_block_start:sr_block_start]
    assert "srTokensFixed" not in fg_block, "fg_tokens_stale branch references srTokensFixed"


if __name__ == "__main__":
    test_independent_fg_and_sr_token_guards()
    print("test_p1_9_token_guards OK")
