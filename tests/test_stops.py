"""StopWatch: OpenAI stop-sequence semantics, including streaming hold-back."""

from server.stops import StopWatch


def _stream(stops, pieces):
    """Feed a growing text piece by piece; return (released pieces, final)."""
    w = StopWatch(stops)
    full, out = "", []
    for p in pieces:
        full += p
        d = w.feed(full)
        if d:
            out.append(d)
        if w.hit is not None:
            break
    tail = w.flush(full)
    if tail:
        out.append(tail)
    return out, w.cut(full), w


def test_no_stops_releases_everything_as_it_arrives():
    out, final, w = _stream([], ["Hel", "lo", " world"])
    assert out == ["Hel", "lo", " world"] and final == "Hello world"
    assert w.hit is None


def test_stop_in_the_middle_cuts_and_never_releases_past_it():
    out, final, w = _stream(["\n\n"], ["First", " line", "\n\nSecond", " line"])
    assert final == "First line"
    assert "".join(out) == "First line"
    assert w.hit == len("First line")


def test_partial_match_is_held_back_until_resolved():
    # "###" arriving one char at a time: nothing released until it is clear
    out, final, w = _stream(["###"], ["a", "#", "#", "#", "b"])
    assert out == ["a"] and final == "a"
    # the same prefix that turns out NOT to be a stop is released afterwards
    out, final, w = _stream(["###"], ["a", "#", "#", "x", "y"])
    assert "".join(out) == "a##xy" and final == "a##xy"
    # held-back text is flushed when the request ends without a match
    out, final, w = _stream(["###"], ["a", "#", "#"])
    assert "".join(out) == "a##" and final == "a##"


def test_earliest_of_several_stops_wins():
    out, final, w = _stream(["STOP", "END"], ["one END two STOP"])
    assert final == "one " and "".join(out) == "one "


def test_stop_spanning_two_pieces():
    out, final, w = _stream(["ab"], ["xxa", "byy"])
    assert final == "xx" and "".join(out) == "xx"


def test_stop_at_the_very_start_releases_nothing():
    out, final, w = _stream(["x"], ["x", "yz"])
    assert out == [] and final == ""


def test_released_text_is_never_part_of_a_later_match():
    # "ab" released as "a" then "b"? No: "a" is a prefix of "ab" so it is
    # held; once "ac" arrives it is clear and both are released
    w = StopWatch(["ab"])
    assert w.feed("a") == ""
    assert w.feed("ac") == "ac"
    assert w.feed("acab") == ""
    assert w.hit == 2 and w.cut("acab") == "ac"


def test_feed_after_hit_is_inert():
    w = StopWatch(["!"])
    assert w.feed("hi!") == "hi"
    assert w.feed("hi! more") == ""
    assert w.flush("hi! more") == ""
    assert w.cut("hi! more") == "hi"
