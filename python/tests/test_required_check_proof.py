"""Deliberately failing test: proves a red ci-gate blocks the merge. DO NOT MERGE."""


def test_required_check_blocks_merge() -> None:
    assert False, "This PR exists to show a failing test blocks merging."  # noqa: B011, PT015
