"""The weekly shadow comparison: the auto fit's court of each span against the court the match has now."""

import cv2
import numpy as np

from yp_video.court import shadow
from yp_video.court.geometry import LANDMARKS

SIZE = (1920, 1080)
# Court (m) to image (px): the four corners where a corner camera would see them.
H = cv2.getPerspectiveTransform(
    np.float32([(0, 0), (18, 0), (18, 9), (0, 9)]),
    np.float32([(200, 950), (1750, 930), (1350, 420), (560, 430)]),
)


def points(dx_px=0.0):
    names = list(LANDMARKS)
    px = cv2.perspectiveTransform(np.float64([LANDMARKS[n] for n in names]).reshape(-1, 1, 2), H).reshape(-1, 2)
    return {n: [float((x + dx_px) / SIZE[0]), float(y / SIZE[1])] for n, (x, y) in zip(names, px)}


def position(decision, pts, reason_code=None):
    return {"decision": decision, "reason_code": reason_code, "points": pts}


def auto(positions, spans):
    return {"frame_size": list(SIZE), "positions": positions, "spans": [{"start": s, "position": p} for s, p in spans],
            "main": 0}


#: Rallies through every span the tests below cut the video into.
PLAY = [(10, 20), (70, 80), (110, 120), (210, 220)]


def segment(start, pts, source=None):
    calibration = {"net_height_m": 2.43, "frame_size": list(SIZE), "points": pts, "guides": []}
    if source:
        calibration["source"] = source
    return {"start": start, "calibration": calibration}


def test_shadow_table_counts_wrong_over_20px():
    """An accepted court the person confirmed within 20 px is right; one they moved further is wrong."""
    near = shadow.compare("m1", auto([position("accept", points())], [(0, 0)]), [segment(0, points(5))], [], PLAY)
    far = shadow.compare("m2", auto([position("accept", points())], [(0, 0)]), [segment(0, points(30))], [], PLAY)
    assert [r.verdict for r in near + far] == ["right", "wrong"]
    assert abs(near[0].apart - 5) < 0.5 and abs(far[0].apart - 30) < 0.5
    table = shadow.table(near + far)
    assert "對 1" in table and "錯 1" in table
    assert "m2" in table


def test_auto_segments_are_not_confirmed():
    rows = shadow.compare("m", auto([position("accept", points())], [(0, 0)]), [segment(0, points(), "auto")], [], PLAY)
    assert [r.verdict for r in rows] == ["unconfirmed"]


def test_each_span_meets_the_persons_segment_it_shares_play_with():
    """A→B→A: the third span is A's again, compared with the person's segment from its start on."""
    rows = shadow.compare(
        "m",
        auto([position("accept", points()), position("ask", {}, "paint_missing")], [(0, 0), (60, 1), (200, 0)]),
        [segment(0, points(2)), segment(60, points()), segment(200, points(40))],
        [],
        PLAY,
    )
    assert [(r.start, r.verdict, r.reason_code) for r in rows] == [
        (0, "right", None), (60, "asked", "paint_missing"), (200, "wrong", None)]


def test_asked_positions_count_what_the_folder_could_lend():
    """An asked position the person marked: whether a court of the folder was there to lend, and how far
    it lies from the person's answer."""
    rows = shadow.compare("m", auto([position("ask", {}, "no_net")], [(0, 0)]), [segment(0, points())],
                          [points(12), points(50)], PLAY)
    assert rows[0].verdict == "asked" and rows[0].lendable
    assert abs(rows[0].lend_apart - 12) < 0.5
    alone = shadow.compare("m", auto([position("ask", {}, "no_net")], [(0, 0)]), [segment(0, points())], [], PLAY)
    assert not alone[0].lendable and alone[0].lend_apart is None
    assert "no_net 2" in shadow.table(rows + alone)


def test_too_few_marks_cannot_be_told():
    few = {k: v for k, v in list(points().items())[:3]}
    rows = shadow.compare("m", auto([position("accept", points())], [(0, 0)]), [segment(0, few)], [], PLAY)
    assert rows[0].verdict == "cant_tell" and rows[0].apart is None


def test_distances_are_measured_at_1920_wide():
    """The 20 px is the regression's, at 1920 wide: a 960-wide video's 15 px shift is 30 there."""
    small = auto([position("accept", points())], [(0, 0)])
    small["frame_size"] = [960, 540]
    rows = shadow.compare("m", small, [segment(0, points(30))], [], PLAY)
    assert rows[0].verdict == "wrong" and abs(rows[0].apart - 30) < 0.5


def test_listing_compares_matches_with_an_auto_court_and_lends_from_the_owners_folder():
    """From the admin listing: matches without a reid blob or a court_auto are left out; a folder lends
    its other matches' person-confirmed courts, never an auto one, another folder's or another owner's."""
    one = auto([position("ask", {}, "no_net")], [(0, 0)])
    listing = [
        {"id": "m", "user_id": "u", "folder_id": "f", "reid_r2_key": "reid/m.json", "court_segments": [segment(0, points())]},
        {"id": "lend", "user_id": "u", "folder_id": "f", "reid_r2_key": None, "court_segments": [segment(0, points(12))]},
        {"id": "auto", "user_id": "u", "folder_id": "f", "reid_r2_key": None,
         "court_segments": [segment(0, points(1), "auto")]},
        {"id": "other-folder", "user_id": "u", "folder_id": "g", "reid_r2_key": None,
         "court_segments": [segment(0, points(2))]},
        {"id": "other-owner", "user_id": "v", "folder_id": "f", "reid_r2_key": None,
         "court_segments": [segment(0, points(3))]},
        {"id": "old", "user_id": "u", "folder_id": None, "reid_r2_key": "reid/old.json", "court_segments": [segment(0, points())]},
    ]
    blobs = {"reid/m.json": {"court_auto": one}, "reid/old.json": {"court_auto": None}}
    rows, skipped = shadow.rows_for(listing, blobs.__getitem__, lambda m: PLAY)
    assert [r.match for r in rows] == ["m"]
    assert abs(rows[0].lend_apart - 12) < 0.5
    assert skipped == 1  # a reid blob from before court_auto


def test_one_court_of_the_person_across_a_camera_move_is_split_differs():
    """The person kept one court where the auto fit saw the camera move: the position their court fits is
    right, the other is split_differs (whose court holds there takes a look), not wrong."""
    rows = shadow.compare("m", auto([position("accept", points()), position("accept", points(60))], [(0, 0), (100, 1)]),
                          [segment(0, points())], [], PLAY)
    assert [r.verdict for r in rows] == ["right", "split_differs"]
    assert abs(rows[1].apart - 60) < 0.5


def test_a_move_the_person_split_and_the_auto_fit_missed_is_wrong():
    rows = shadow.compare("m", auto([position("accept", points())], [(0, 0)]),
                          [segment(0, points()), segment(100, points(40))], [], PLAY)
    assert [r.verdict for r in rows] == ["wrong"] and abs(rows[0].apart - 40) < 0.5


def test_cuts_apart_in_dead_time_still_agree():
    """The person cut at 90 s and the auto fit at 100 s with no rally between: each court meets only its
    own position in play."""
    rows = shadow.compare("m", auto([position("accept", points()), position("accept", points(40))], [(0, 0), (100, 1)]),
                          [segment(0, points()), segment(90, points(40))], [], [(10, 20), (110, 120)])
    assert [r.verdict for r in rows] == ["right", "right"]


def test_a_cut_inside_a_rally_meets_both_courts():
    """A rally the person's cut runs through has both their courts in force: the later one, 40 px off the
    auto fit's, makes the span wrong."""
    rows = shadow.compare("m", auto([position("accept", points())], [(0, 0)]),
                          [segment(0, points()), segment(15, points(40))], [], [(10, 20)])
    assert [r.verdict for r in rows] == ["wrong"]


def test_a_span_without_a_rally_is_not_judged():
    rows = shadow.compare("m", auto([position("accept", points()), position("accept", points(40))], [(0, 0), (100, 1)]),
                          [segment(0, points())], [], [(10, 20)])
    assert [r.verdict for r in rows] == ["right", "no_play"]
    assert rows[1].apart is None


def test_table_lists_split_differs_to_look_at():
    rows = shadow.compare("m9", auto([position("accept", points()), position("accept", points(60))], [(0, 0), (100, 1)]),
                          [segment(0, points())], [], PLAY)
    table = shadow.table(rows)
    assert "切段不同 1" in table and "切段不同：m9 自 100 秒起" in table


def test_an_asked_span_without_a_rally_is_still_asked():
    """Being asked is the auto fit's own answer, rally or not; only the lend, measured against the person's
    court in play, needs one."""
    rows = shadow.compare("m", auto([position("accept", points()), position("ask", {}, "no_net")], [(0, 0), (100, 1)]),
                          [segment(0, points())], [points(12)], [(10, 20)])
    assert [(r.verdict, r.reason_code, r.lend_apart) for r in rows][1] == ("asked", "no_net", None)
