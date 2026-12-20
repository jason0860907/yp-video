"""The decision: courts that contradict the scene are struck, and two courts apart that score
alike are asked about."""

import numpy as np

from fixtures.court_scene import look_at
from yp_video.court import judge, pinhole
from yp_video.court.fit import Fit
from yp_video.court.net import NL

SIZE = (1920, 1080)
THETA = look_at((-4.0, -5.0, 2.4))
NO_FEET = np.empty((0, 2))


def _fit(theta, score):
    info = {"per": {0: 1.0, 1: 1.0, NL: 1.0}, "len": {0: 600.0, 1: 600.0, NL: 500.0}, "feet_on": None, "feet_all": None,
            "net_contig": None, "posts": [], "stage": "as is", "src": "test"}
    return Fit(score, theta, 2.24, info)


def test_ambiguous_runner_up_asks():
    other = look_at((-6.0, -2.0, 2.4))
    assert judge.apart(pinhole.hom_of(THETA, SIZE), pinhole.hom_of(other, SIZE), SIZE, 400) > judge.FAR_PX
    d = judge.decide([_fit(THETA, 1000.0), _fit(other, 860.0)], SIZE, 400, NO_FEET)
    assert d.decision == "ASK" and d.why.startswith("ambiguous")
    assert d.pick.score == 1000.0 and d.alts[0]["fit"].score == 860.0
    assert np.allclose(d.rival, pinhole.hom_of(other, SIZE))


def test_rival_is_never_a_struck_court():
    inside = look_at((9.0, 4.0, 2.0), target=(17.0, 4.5, 0.0))     # the camera inside the court: struck
    other = look_at((-6.0, -2.0, 2.4))
    d = judge.decide([_fit(THETA, 1000.0), _fit(inside, 950.0), _fit(other, 870.0)], SIZE, 400, NO_FEET)
    assert d.why.startswith("ambiguous") and np.allclose(d.rival, pinhole.hom_of(other, SIZE))


def test_clear_winner_accepts():
    d = judge.decide([_fit(THETA, 1000.0), _fit(look_at((-6.0, -2.0, 2.4)), 800.0)], SIZE, 400, NO_FEET)
    assert d.decision == "ACCEPT"


def test_camera_inside_court_is_impossible():
    assert judge.impossible(_fit(look_at((9.0, 4.0, 2.0), target=(17.0, 4.5, 0.0)), 1.0), SIZE, NO_FEET).startswith("camera")
    assert judge.impossible(_fit(THETA, 1.0), SIZE, NO_FEET) is None


def test_half_empty_is_impossible():
    court = np.array([[x, y, 0.0] for x in np.linspace(1, 8, 6) for y in np.linspace(1, 8, 5)])
    feet = pinhole.project(THETA, court, SIZE) / SIZE           # everyone stands in one half
    assert judge.impossible(_fit(THETA, 1.0), SIZE, feet).startswith("one half empty")


def test_positions_that_disagree_are_asked_about():
    own = judge.decide([_fit(THETA, 1000.0)], SIZE, 400, NO_FEET)
    assert own.decision == "ACCEPT"
    other = pinhole.hom_of(look_at((-6.0, -2.0, 2.4)), SIZE)
    d = judge.agree(own, own, [own.pick], [("p1", other, 1.0, None)], SIZE, 400, NO_FEET)
    assert d.decision == "ASK" and d.why.startswith("positions disagree")
    assert np.allclose(d.rival, other)


def test_positions_that_agree_keep_the_court():
    own = judge.decide([_fit(THETA, 1000.0)], SIZE, 400, NO_FEET)
    d = judge.agree(own, own, [own.pick], [("p1", pinhole.hom_of(THETA, SIZE), 1.0, None)], SIZE, 400, NO_FEET)
    assert d.decision == "ACCEPT" and d.why.startswith("positions agree (own, p1)")


def test_one_tripod_takes_this_views_best_of_both():
    """Another accepted position on the same tripod whose court settles here 39 px from this view's
    own answer: one court, so this view keeps whichever of the two its own evidence scores higher."""
    turned = look_at((-4.0, -5.0, 2.4), target=(9.7, 4.5, 0.0))
    assert judge.FAR_PX < judge.apart(pinhole.hom_of(THETA, SIZE), pinhole.hom_of(turned, SIZE), SIZE, 400) < 2 * judge.FAR_PX
    vote = [("p1", pinhole.hom_of(turned, SIZE), 1.0, judge.center(turned))]
    own = judge.decide([_fit(THETA, 1000.0)], SIZE, 400, NO_FEET)
    better = _fit(turned, 1200.0)
    d = judge.agree(own, own, [own.pick, better], vote, SIZE, 400, NO_FEET)
    assert d.decision == "ACCEPT" and d.why.startswith("positions agree (own, p1)")
    assert d.pick is better
    worse = _fit(turned, 800.0)
    assert judge.agree(own, own, [own.pick, worse], vote, SIZE, 400, NO_FEET).pick is own.pick
