"""The recorded run on the "How it works" map must match the sample database it comes from."""

import json
import sqlite3

import pytest

from scripts.build_how_it_works_data import OUTPUT, SOURCE, build


@pytest.fixture(scope="module")
def rebuilt() -> dict:
    connection = sqlite3.connect(f"file:{SOURCE}?immutable=1", uri=True)
    try:
        return build(connection)
    finally:
        connection.close()


def test_committed_data_matches_sample_database(rebuilt):
    assert json.loads(OUTPUT.read_text(encoding="utf-8")) == rebuilt


def test_frames_cover_the_followed_agents_life(rebuilt):
    frames = rebuilt["frames"]
    assert [frames[0]["t"], frames[-1]["t"]] == [0, 424]
    for frame in frames:
        assert len(frame["h"]) == 3
        assert 1 + (len(frame["k"]) + len(frame["o"])) // 2 == frame["n"]
        assert len(frame["r"]) == len(rebuilt["patches"])
