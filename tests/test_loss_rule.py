"""The loss rule's sandbox: rallies written from volleyball, not copied from
the data — one per way a point can end, then the detector's typical errors on
top (wrong side, wrong kind, missed touch, duplicate event, estimated path,
ball-net contact), then the match-level checks of winner and server, then the
blobs' corrections. The expected cause is what happened on court.
"""

import copy

import pytest

from yp_video.contracts import InvalidInputError
from yp_video.court import loss_rule
from yp_video.court.loss_rule import decide, settle

W, L = "near", "far"   # winner, loser in every single-rally case


def T(kind, team, to=None, seen=True, **kw):
    t = dict(kind=kind, team=team, seen=seen, **{k: v for k, v in kw.items() if v is not None})
    if to:
        t["to"] = list(to)
    return t


IN = dict(landing_zone=5)           # came down in the other court
OUT = dict(off_court=True)          # came down out
srv = lambda team, to=(4, 7), **kw: T("serve", team, to, **({**IN, **kw}))
rcv = lambda team, to=(4, -2), **kw: T("receive", team, to, **kw)
st = lambda team, to=(1, -1), **kw: T("set", team, to, **kw)
atk = lambda team, to=(5, 6), **kw: T("spike", team, to, **kw)
blk = lambda team, to=(4, 3), **kw: T("block", team, to, **kw)
build_up = lambda team: [rcv(team), st(team)]   # a side's first two touches


def rally(touches, server=W, net_height=None):
    return dict(index=0, set=1, by_user=False, sided=True, server=server, winner=W, loser=L, net_height=net_height, touches=touches)


CASES = [
    # (name, rally, loss reason)
    # ---- serve ----
    ("發球出界", rally([srv(L, (4, 10), off_court=True, landing_zone=None)], server=L), 'serve_error'),
    ("發球掛網", rally([T("serve", L, (4, -0.3), net_clear=-0.3)], server=L), 'serve_error'),
    ("發球擦網後掉在自己場內（推算過網、高度在網下）", rally([srv(L, (4, 0.4), seen=False, net_clear=-0.4, landing_zone=3)], server=L), 'serve_error'),
    ("發球觸網沒過（偵測到球觸網）", rally([T("serve", L, (4, -0.5), seen=False), T("net", None)], server=L), 'serve_error'),
    ("Ace", rally([srv(W)]), 'receive_error'),
    ("Ace，發球被標成對方", rally([srv(L, seen=False)], server=W), 'receive_error'),
    ("接發噴出場外", rally([srv(W), rcv(L, (8, -9.6))]), 'receive_error'),
    ("發球沒偵測到，接發被標成對方", rally([rcv(W, (9.5, -7), seen=False)]), 'receive_error'),
    ("發球沒偵測到，接發被追蹤到在得分方那側（追蹤的位置被推翻）", rally([rcv(W, (9.5, -7))]), 'receive_error'),
    ("沒有任何觸球，對方發球：接發失誤（低）", rally([], server=W), 'receive_error'),
    ("沒有任何觸球，自己發球：發球失誤（低）（12-08 人工 1116-C-04 R45）", rally([], server=L), 'serve_error'),
    ("沒有任何觸球，不知道誰發球", rally([], server=None), None),
    ("發球被偵測兩次（相鄰畫格）", rally([srv(W, frame=100, seen=False), srv(W, frame=101)]), 'receive_error'),
    # ---- attack ----
    ("扣球出界", rally([srv(W), *build_up(L), atk(L, (3, 10), **OUT)]), 'spike_error'),
    ("扣球掛網", rally([srv(W), *build_up(L), atk(L, (3, -0.2), net_clear=-0.2)]), 'spike_error'),
    ("扣球觸網沒過（偵測到球觸網）", rally([srv(W), *build_up(L), atk(L, (3, -0.4), seen=False), T("net", None)]), 'spike_error'),
    ("扣球擦網過去落地", rally([srv(L), *build_up(W), atk(W, (5, 3), net_clear=-0.03, landing_zone=8), T("net", None)], server=L), 'defense_error'),
    ("扣球出界後被撿球", rally([srv(W), *build_up(L), atk(L, (3, 10), **OUT), rcv(W, (2, -9.5))]), 'spike_error'),
    ("扣球推算出界、之後自己人又碰（死球）", rally([srv(W), *build_up(L), atk(L, (3, 10), seen=False, off_court=True), rcv(L, (5, -8), seen=False)]), 'spike_error'),
    ("扣球沒有落點資料", rally([srv(W), *build_up(L), T("spike", L)]), 'spike_error'),
    ("舉球後的第三觸是墊球（擊球點 1.2 公尺），送過去掛網：送嗆失誤", rally([srv(W), *build_up(L), rcv(L, (4, -0.2), net_clear=-0.5, contact_h=1.2)]), 'chance_ball_send_error'),
    ("舉球後的第三觸標成接球、沒有擊球高度，打掛網：標籤不夠，當攻擊", rally([srv(W), *build_up(L), rcv(L, (4, -0.2), net_clear=-0.5)]), 'spike_error'),
    ("舉球後的第三觸標成舉球，沒有資料：當攻擊（12-08 人工 1116-C-02 R4 是扣球）", rally([srv(W), *build_up(L), T("set", L, seen=False)]), 'spike_error'),
    ("舉球後的第三觸托過網出界：送嗆失誤（12-08 定義：故意送過網的非攻擊球）",
     rally([srv(W), *build_up(L), st(L, (4, 10), contact_h=1.3, **OUT)]), 'chance_ball_send_error'),
    ("舉球後的第三觸在網上被標成接球、打出界：當成攻擊", rally([srv(W), *build_up(L), rcv(L, (4, 10), contact_h=2.8, **OUT)], net_height=2.24), 'spike_error'),
    ("對方第三觸墊過來（擊球點 1.0 公尺），失分方沒接好：接嗆失誤", rally([srv(L), *build_up(W), rcv(W, (4, 5), contact_h=1.0, **IN)], server=L), 'chance_ball_error'),
    ("對方第三觸托過來，失分方沒接好：接嗆失誤", rally([srv(L), *build_up(W), st(W, (4, 5), contact_h=1.3, **IN)], server=L), 'chance_ball_error'),
    ("對方第三觸托過來，失分方接了一下沒起：接嗆失誤", rally([srv(L), *build_up(W), st(W, (4, 5), contact_h=1.3, **IN), rcv(L, (3, -7))], server=L), 'chance_ball_error'),
    ("對方第二觸（舉球）直接吊過來：攻擊，防守失誤", rally([srv(L), rcv(W), st(W, (2, 1), **IN)], server=L), 'defense_error'),
    ("對方扣球落地", rally([srv(L), *build_up(W), atk(W, **IN)], server=L), 'defense_error'),
    ("對方扣球沒防起", rally([srv(L), *build_up(W), atk(W, **IN), rcv(L)], server=L), 'defense_error'),
    ("對方扣球沒有球路", rally([srv(L), *build_up(W), T("spike", W)], server=L), 'defense_error'),
    ("對方扣球推算出界（推算不推翻比分）", rally([srv(L), *build_up(W), atk(W, (-0.5, 7), seen=False, off_court=True)], server=L), 'defense_error'),
    ("對方扣球被追蹤到出界卻得分：判斷誤差或失分方碰到球，算防守失誤", rally([srv(L), *build_up(W), atk(W, (3, 10), **OUT)], server=L), 'defense_error'),
    ("防守被標成對方", rally([srv(L), *build_up(W), atk(W, **IN), rcv(W, (6, -3), seen=False)], server=L), 'defense_error'),
    ("防守起來後亂救失分", rally([srv(L), *build_up(W), atk(W, **IN), rcv(L), rcv(L, (7, -6))], server=L), 'defense_error'),
    ("防守被標成攻擊，球往後場走", rally([srv(L), *build_up(W), atk(W, **IN), T("spike", L, (4, -8), attack=dict(result="失誤"))], server=L), 'defense_error'),
    ("失分方防守被標成攻擊，球飛出邊線", rally([srv(L), *build_up(W), atk(W, **IN), T("spike", L, (-1, -5), seen=False)], server=L), 'defense_error'),
    ("二次球過網", rally([srv(L), rcv(W), st(W, (5, 2), **IN), rcv(L)], server=L), 'defense_error'),
    ("接發被追蹤到剛過網 0.4 公尺，其實是網前的舉球員直接吊過去（12-05 人工 1116-C-04 R12）",
     rally([srv(L), rcv(W, (2.7, 0.4), landing_zone=2), T("set", W)], server=L), 'defense_error'),
    # ---- set ----
    ("舉球出界", rally([srv(W), rcv(L), st(L, (9.8, -3))]), 'set_error'),
    ("舉球被追蹤到送到攻擊的位置，之後沒有資料：攻擊沒偵測到", rally([srv(W), rcv(L), st(L, (2, -1))]), 'spike_error'),
    ("舉球被追蹤到送到後場深處，之後沒有資料：舉球失誤", rally([srv(W), rcv(L), st(L, (4, -7))]), 'set_error'),
    ("舉球沒有球路，之後沒有資料：舉球失誤", rally([srv(W), rcv(L), T("set", L)]), 'set_error'),
    ("對方第一觸被標成舉球、在網子以下直接送過來：失分方接的是機會球",
     rally([srv(L), T("set", W, (3, 2), contact_h=1.5, **IN), rcv(L, (4, -3))], server=L, net_height=2.24), 'chance_ball_error'),
    ("失分方第一觸被標成舉球，被追蹤到過網落在對方場內（與比分不符）：接的是對方送過來的機會球",
     rally([srv(L), rcv(W), st(W), T("receive", W, (3, 3), contact_h=1.5, **IN), T("set", L, (2, 4), contact_h=1.4, **IN)],
           server=L, net_height=2.24), 'chance_ball_error'),
    ("舉球過網出界", rally([srv(W), rcv(L), st(L, (4, 10), off_court=True)]), 'set_error'),
    ("第一觸被標成舉球（機會球沒處理好）", rally([srv(L), rcv(W, (4, 4), **IN), T("set", L, seen=False)], server=L), 'chance_ball_error'),
    ("舉球後的一觸墊過網得分（墊過來的是機會球）", rally([srv(L), *build_up(W), rcv(W, (4, 4), **IN)], server=L), 'chance_ball_error'),
    ("發球掛網，對方在網前碰了一下（死球）", rally([srv(L, (4, 0.3), net_clear=-0.5, landing_zone=3), T("spike", W, (5, -0.3), attack=dict(result="失誤"))], server=L), 'serve_error'),
    # ---- free ball ----
    ("機會球沒接好", rally([srv(L), rcv(W, (4, 5), **IN), rcv(L)], server=L), 'chance_ball_error'),
    ("機會球過網被對方直接扣下", rally([srv(W), *build_up(L), atk(L, **IN), rcv(W, (3, 1), landing_zone=3), st(L, (6, 3), landing_zone=8),
                                atk(W, (5, 5), landing_zone=8)]), 'defense_error'),
    ("機會球過來，第一觸被標成攻擊卻留在自己場內", rally([srv(L), *build_up(W), atk(W, **IN), rcv(L, (7, -1)), rcv(W, (5, 1), landing_zone=3),
                                       T("spike", L, (3, -3), attack=dict(result="失誤"))], server=L), 'chance_ball_error'),
    # ---- block ----
    ("被攔死", rally([srv(W), *build_up(L), atk(L, (4, -1), blocked=True, attack=dict(result="被攔死")), blk(W, (4, 2), **IN)]), 'blocked'),
    # A path is written from the side the flight began on: a block labeled
    # with the attacker has its path in the attacker's view.
    ("被攔網，攔網被標成攻擊方（球被攔回攻擊方場內）", rally([srv(W), *build_up(L), atk(L, (4, -1), blocked=True), blk(L, (4, -2))]), 'blocked'),
    ("攔網被標成攻擊方，球被追蹤到落在攔網方場內（沒攔住）",
     rally([srv(L), *build_up(W), atk(W, (4, -1), blocked=True), blk(W, (4, 2), **IN)], server=L), 'defense_error'),
    ("被攔回後補救失敗", rally([srv(W), *build_up(L), atk(L, (4, -1), blocked=True), blk(W, (4, 2), **IN), rcv(L)]), 'blocked'),
    ("被攔回，攔網沒偵測到，補救失敗", rally([srv(W), *build_up(L), atk(L, (4, -2), seen=False, speed=60, at=(3, -1), t=10.0),
                                     rcv(L, (3, -3), at=(4, -3), t=10.6)]), 'blocked'),
    ("攻擊沒過網、自己又碰球，下一觸沒有位置，但攻擊的終點離網太遠，來不及被攔回",
     rally([srv(W), *build_up(L), atk(L, (4, -6), seen=False, speed=30, at=(3, -2), t=10.0), rcv(L, None, t=10.6)]),
     "spike_error"),
    ("攻擊被攔，攔網沒偵測到，攔網方被標成攻擊（追蹤到沒過網）", rally([srv(W), *build_up(L), atk(L, (4, -1)), T("spike", W, (4, 3), landing_zone=8)]), 'blocked'),
    ("攔網被標成攻擊方，攔網後球落在場外（攔網碰出界）",
     rally([srv(L), *build_up(W), atk(W, (4, -1), blocked=True), blk(W, (11, 2), off_court=True)], server=L), 'defense_error'),
    ("對方二次球的終點落在網線上但有落點區域（過網），失分方在網前碰回自己場內",
     rally([srv(W), *build_up(L), atk(L, **IN), rcv(W), st(W, (7, 0.0), landing_zone=4), atk(L, (4, -7))]), 'defense_error'),
    ("發球被標成攻擊：第一觸被追蹤到從發球方那側過網", rally([atk(W, **IN), rcv(L, (9.5, -3))], server=W), 'receive_error'),
    ("失分方舉球後，沒有位置的「對方攻擊」接著對方標籤的攔網：攻擊其實是失分方的，被攔下",
     rally([srv(W), rcv(L), st(L, (3, -1)), T("spike", W), blk(W, (4, 2), **IN)]), 'blocked'),
    ("失分方的球推算撞網，得分方之後的觸球被追蹤到出界：死球後的處理",
     rally([srv(L), *build_up(W), atk(W, **IN), rcv(L), st(L), atk(L, seen=False, net_clear=-0.5, landing_zone=3), rcv(W, (2, 10), **OUT)], server=L),
     "spike_error"),
    ("得分方第二觸在網子上緣以上推過網（攻擊）",
     rally([srv(L), rcv(W), T("receive", W, (3, 2), contact_h=2.5, **IN)], server=L, net_height=2.24), 'defense_error'),
    ("得分方第三觸在網子以下墊過網（機會球）",
     rally([srv(L), *build_up(W), T("receive", W, (3, 4), contact_h=1.6, **IN)], server=L, net_height=2.24), 'chance_ball_error'),
    ("自己舉球後的「攔網」標籤：其實是自己的第三觸，在網子以上打過去",
     rally([srv(L), *build_up(W), T("block", W, (4, 3), contact_h=2.6, **IN)], server=L, net_height=2.24), 'defense_error'),
    ("得分方用完三次觸球仍沒過網的紀錄：無法判斷",
     rally([srv(L), rcv(W), st(W), T("receive", W, (4, -1))], server=L), None),
    ("失分方舉球後的第三觸在網子以下送過去失敗：送嗆失誤",
     rally([srv(W), *build_up(L), T("receive", L, (3, 1), seen=False, net_clear=-0.4, contact_h=1.5)], net_height=2.24), 'chance_ball_send_error'),
    ("對方舉球被追蹤到送到攻擊的位置，失分方之後的觸球沒有資料：對方攻擊沒偵測到",
     rally([srv(W), rcv(L), st(L), T("receive", L, (3, 3), contact_h=1.5, **IN), rcv(W), st(W, (8.5, -0.6)), T("receive", L)], server=W, net_height=2.24),
     "defense_error"),
    ("失分方攔網觸球後，球被追蹤到落在自己這側的場外：打手出界，防守失誤（12-08 定義）",
     rally([srv(L), *build_up(W), atk(W, (3, 1), seen=False), blk(L, (9.4, -0.5))], server=L), 'defense_error'),
    ("失分方攔網觸網：其他", rally([srv(L), *build_up(W), atk(W, (3, 1), seen=False), blk(L, (4, 1), net_touch=True)], server=L), 'other'),
    ("失分方攔網觸球後，球被追蹤到落在自己場內：防守失誤",
     rally([srv(L), *build_up(W), atk(W, (3, 1), seen=False), blk(L, (5, -3))], server=L), 'defense_error'),
    ("對方舉球到攻擊位置沒過網，接著沒有位置的「失分方攻擊」：是防守對方沒偵測到的攻擊",
     rally([srv(W), rcv(L), st(L), atk(L, **IN), rcv(W), st(W, (1.3, -1.2)), T("spike", L)], server=W), 'defense_error'),
    ("攔網被標成攻擊方（改給失分方），球被追蹤到飛出邊線 0.1 公尺：打手出界，防守失誤",
     rally([srv(L), *build_up(W), atk(W, (3, 1), seen=False), blk(W, (9.1, -0.9))], server=L), 'defense_error'),
    ("攔網碰出界（打手出界）：防守失誤", rally([srv(L), *build_up(W), atk(W, (4, -1), blocked=True), blk(L, (4, 10), **OUT)], server=L), 'defense_error'),
    ("攔網觸球後球落在攔網方場內", rally([srv(L), *build_up(W), atk(W, (5, 1), blocked=True), blk(L, (1, -4))], server=L), 'defense_error'),
    ("攔網觸球後沒有資料", rally([srv(L), *build_up(W), atk(W, (5, 1), blocked=True), T("block", L)], server=L), 'defense_error'),
    # ---- the detector's errors around the end ----
    ("第三觸在相鄰畫格被偵測成攻擊又是接球：一個觸球，取後者（影片 霖度C-03 R40 是沒扣、摸一下碰網），不是攔回",
     rally([srv(W), *build_up(L), atk(L, (4, -2), seen=False, frame=500),
            rcv(L, (3, 1), seen=False, net_clear=-1.0, landing_zone=2, frame=501, contact_h=1.4)]), 'chance_ball_send_error'),
    ("攻擊後自己人碰球，時間短到不可能被攔回", rally([srv(W), *build_up(L), atk(L, (4, -3), seen=False, speed=40, at=(4, -2), t=10.0),
                                         rcv(L, (4, -4), at=(4, -3), t=10.1)]), 'spike_error'),
    ("攻擊沒有球路，自己人又碰（不能當成被攔回）", rally([srv(W), *build_up(L), T("spike", L), rcv(L, (4, -4))]), 'spike_error'),
    ("攻擊掛網，自己人又碰（掛網不是被攔）", rally([srv(W), *build_up(L), atk(L, (3, -0.3), net_clear=-0.2), rcv(L, (4, -3))]), 'spike_error'),
    ("攻擊後中途出現發球標籤", rally([srv(W), *build_up(L), atk(L, (3, 10), **OUT), T("serve", L, (4, 6))]), 'spike_error'),
    ("第三觸被標成發球", rally([srv(W), *build_up(L), T("serve", L, (4, -0.2), net_clear=-0.3)]), 'spike_error'),
    ("得分方最後一觸被追蹤到留在自己這邊", rally([srv(L), *build_up(W), atk(W, (4, -3))], server=L), None),
    ("得分方發球被追蹤到沒過網卻得分", rally([T("serve", W, (4, -1))]), None),
    ("得分方防起後資料中斷：還有觸球次數，最常見是進攻得分", rally([srv(L), *build_up(W), atk(W, **IN), rcv(L), st(L), atk(L, **IN), rcv(W)], server=L), 'defense_error'),
    ("失分方扣球被追蹤到落在對方場內（資料矛盾）", rally([srv(W), *build_up(L), atk(L, **IN)]), 'spike_error'),
    ("失分方接發停在網前被對方直接扣下", rally([srv(W), st(L, (3, -0.5)), T("spike", W)]), 'receive_error'),
    ("失分方舉球貼網被對方直接扣下", rally([srv(W), rcv(L), st(L, (3, -0.3)), T("spike", W)]), 'set_error'),
    ("隊伍不明的觸球，球被追蹤到過網後", rally([srv(L), *build_up(W), atk(W, **IN), rcv(None, (4, -3))], server=L), 'defense_error'),
    ("唯一觸球是得分方的接發，對方發球（缺結尾）：還有觸球次數，最常見是進攻得分", rally([rcv(W, (4, -2))], server=L), 'defense_error'),
]



@pytest.mark.parametrize("name,r,cause", CASES, ids=[c[0] for c in CASES])
def test_cause(name, r, cause):
    assert decide(r).reason == cause


# ---- the touch that decided the point ----

def touches(*ts):
    """`ts` with ids, as detected events carry them: e1, e2, ..."""
    return [dict(t, id=f"e{n}") for n, t in enumerate(ts, 1)]


DECIDING = [
    # (name, rally, the deciding event, its effect on the point)
    ("扣球出界：失分方的扣球", rally(touches(srv(W), *build_up(L), atk(L, (3, 10), **OUT))), "e4", "lost"),
    ("發球出界：失分方的發球", rally(touches(srv(L, (4, 10), off_court=True, landing_zone=None)), server=L), "e1", "lost"),
    ("接發噴出場外：失分方的接發", rally(touches(srv(W), rcv(L, (8, -9.6)))), "e2", "lost"),
    ("扣球出界後自己人又碰：那記扣球", rally(touches(srv(W), *build_up(L), atk(L, (3, 10), **OUT), rcv(L, (4, -4)))), "e4", "lost"),
    ("接發停在網前被對方直接扣下：失分方的接發", rally(touches(srv(W), st(L, (3, -0.5)), T("spike", W))), "e2", "lost"),
    ("Ace：得分方的發球", rally(touches(srv(W))), "e1", "won"),
    ("扣球得分：得分方的扣球", rally(touches(srv(L), *build_up(W), atk(W, **IN)), server=L), "e4", "won"),
    ("被攔死：得分方的攔網", rally(touches(srv(W), *build_up(L), atk(L, (4, -1), blocked=True), blk(W, (4, 2), **IN))), "e5", "won"),
    ("被攔回後補救失敗：失分方被攔的扣球", rally(touches(srv(W), *build_up(L), atk(L, (4, -1), blocked=True), blk(W, (4, 2), **IN), rcv(L))), "e4", "lost"),
]


@pytest.mark.parametrize("name,r,event,effect", DECIDING, ids=[c[0] for c in DECIDING])
def test_deciding_touch(name, r, event, effect):
    assert decide(r).deciding == {"event_id": event, "effect": effect}


# ---- each touch's line on the stat sheet ----

def sheet(r):
    return {s["event_id"]: s["stat"] for s in loss_rule.touch_stats(r, decide(r))}


STATS = [
    # (name, rally, event id -> stat)
    ("Ace", rally(touches(srv(W))), {"e1": "serve.ace"}),
    ("發球出界", rally(touches(srv(L, (4, 10), off_court=True, landing_zone=None)), server=L), {"e1": "serve.error"}),
    # The loser's failed touch that answered the winner's strike directly:
    # the strike is credited as it is scored, touched or not.
    ("接發噴出場外：碰到的 Ace", rally(touches(srv(W), rcv(L, (8, -9.6)))), {"e1": "serve.ace", "e2": "receive.lost"}),
    ("扣球出界：接發、舉球都有進攻",
     rally(touches(srv(W), rcv(L), st(L), atk(L, (3, 10), **OUT))),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.error"}),
    ("扣球得分", rally(touches(srv(L), rcv(W), st(W), atk(W, **IN)), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.kill"}),
    ("被攔死：扣球貼底、攔網得分",
     rally(touches(srv(W), rcv(L), st(L), atk(L, (4, -1), blocked=True), blk(W, (4, 2), **IN))),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.blocked", "e5": "block.kill"}),
    ("對方扣球沒防起：碰到的扣球得分", rally(touches(srv(L), rcv(W), st(W), atk(W, **IN), rcv(L)), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.kill", "e5": "dig.lost"}),
    ("對方扣球打在攔網上、後排沒防起：仍是扣球得分",
     rally(touches(srv(L), rcv(W), st(W), atk(W, (3, 1), seen=False), blk(L, (4, -2)), rcv(L)), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.kill", "e5": "block.touch", "e6": "dig.lost"}),
    ("被攔回後補救失敗：攔網得分、扣球被攔，補救不算失誤",
     rally(touches(srv(W), rcv(L), st(L), atk(L, (4, -1), blocked=True), blk(W, (4, 2), **IN), rcv(L))),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.blocked", "e5": "block.kill", "e6": "dig.no_attack"}),
    ("對方扣球被直接打回出界：仍是打回方的扣球失誤",
     rally(touches(srv(L), rcv(W), st(W), atk(W, **IN), atk(L, (3, 10), **OUT)), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.in", "e5": "attack.error"}),
    ("舉球貼網被對方直接扣下：舉球失分",
     rally(touches(srv(W), rcv(L), st(L, (3, -0.3)), T("spike", W))),
     {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.lost", "e4": "attack.in"}),
    ("對方沒進攻、墊過來嗆司，接起後進攻；第三觸送過去不是攻擊也算攻擊欄",
     rally(touches(srv(L), rcv(W), st(W), rcv(W, (4, 5), contact_h=1.0, **IN),
                   rcv(L), st(L), atk(L, (3, 10), **OUT)), server=L),
     {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.bad", "e4": "attack.in",
      "e5": "free.attack", "e6": "set.good", "e7": "attack.error"}),
]


STATS += [
    ("接發直接過網、對方沒接到：機會球失誤，送過網的球不算攻擊得分",
     rally(touches(srv(L), rcv(W, (4, 5), **IN)), server=L), {"e1": "serve.in", "e2": "attack.in"}),
    # The deciding touch and the winner's credit follow the loss reason,
    # whatever place the failing touch has among its side's detected touches.
    ("接發沒偵測到、第二個偵測到的觸球失誤：仍是接發失誤，發球 Ace",
     rally(touches(srv(W), rcv(L), rcv(L, (8, -9.6)))),
     {"e1": "serve.ace", "e2": "receive.no_attack", "e3": "receive.lost"}),
    ("防守的第二觸失誤：仍是防守失誤，扣球得分",
     rally(touches(srv(L), rcv(W), st(W), atk(W, **IN), rcv(L), rcv(L, (8, -9.6))), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.kill",
      "e5": "dig.no_attack", "e6": "dig.lost"}),
    ("送嗆過網、對方沒接好：機會球失誤，送過網的球不算攻擊得分",
     rally(touches(srv(L), rcv(W), st(W), rcv(W, (4, 5), contact_h=1.0, **IN), rcv(L, (8, -9.6))), server=L),
     {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.bad", "e4": "attack.in", "e5": "free.lost"}),
    ("舉到可扣的位置、扣球沒偵測到：扣球失誤，沒有失分觸球，舉球算好球",
     rally(touches(srv(W), rcv(L), st(L))),
     {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.good"}),
    ("發球沒偵測到、接發失誤：接發失分，沒有 Ace 可記",
     rally(touches(rcv(L, (8, -9.6)))), {"e1": "receive.lost"}),
    ("對方舉到可扣的位置、扣球沒偵測到、防守失誤：防守失分，舉球不記扣球得分",
     rally(touches(srv(L), rcv(W), st(W), st(W), rcv(L, (8, -9.6))), server=L),
     {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.bad", "e4": "attack.in", "e5": "dig.lost"}),
    ("攔網沒偵測到（推得）、補救失敗：扣球被攔，沒有攔網得分可記",
     rally(touches(srv(W), rcv(L), st(L), atk(L, (4, -1)), rcv(L, (4, -4)))),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.blocked", "e5": "dig.no_attack"}),
    ("扣球打在對方攔網上出界：攔網失分，扣球得分",
     rally(touches(srv(L), rcv(W), st(W), atk(W, (3, 1), seen=False), blk(L, (4, -2), **OUT)), server=L),
     {"e1": "serve.in", "e2": "receive.attack", "e3": "set.good", "e4": "attack.kill", "e5": "block.lost"}),
]


def test_a_failed_cover_off_an_undetected_attacks_block_names_no_deciding_touch():
    r = rally(touches(srv(W), rcv(L), st(L), blk(W, (4, 2), **IN), rcv(L)))
    assert decide(r) == ("blocked", None)
    assert sheet(r) == {"e1": "serve.in", "e2": "receive.no_attack", "e3": "set.bad", "e4": "block.touch", "e5": "dig.no_attack"}


def test_an_undetected_hit_names_no_deciding_touch():
    assert decide(rally(touches(srv(W), rcv(L), st(L)))) == ("spike_error", None)


@pytest.mark.parametrize("name,r,stats", STATS, ids=[c[0] for c in STATS])
def test_touch_stats(name, r, stats):
    assert sheet(r) == stats


def test_a_point_with_no_winner_grades_nothing():
    r = rally(touches(srv(W))) | {"winner": None}
    assert loss_rule.touch_stats(r, decide(r)) == []


def test_no_deciding_touch_when_the_rule_cannot_tell():
    stayed = rally(touches(srv(L), *build_up(W), atk(W, (4, -3))), server=L)
    assert decide(stayed) == (None, None)
    assert decide(rally([], server=W)).deciding is None  # nothing detected



# ---- the match: winners and servers ----

N, F = "near", "far"


def match(winners, serves, sets=None):
    """Rallies with the given recorded winners and each rally's tracked
    serving side (None: not tracked). Each rally ends on an ace or a serve
    into the net, as the winner says."""
    rs = []
    for n, (w, s) in enumerate(zip(winners, serves), 1):
        ts = ([srv(s, frame=n * 1000)] if s == w else [T("serve", s, (4, -0.3), net_clear=-0.3, frame=n * 1000)]) if s else []
        rs.append(dict(index=n, set=(sets or {}).get(n, 1), by_user=False, sided=True, server=None, winner=w,
                       loser=F if w == N else N, touches=ts))
    return rs


def ending(r, touches, **kw):
    return dict(r, touches=touches, **kw)


def judged(rallies, i):
    r = settle(rallies)[i]
    return r["winner"], decide(r).reason


def test_next_tracked_serve_changes_the_winner():
    m = match([N, F, N], [N, N, N])
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, (3, 10), **OUT)])   # its end agrees
    assert judged(m, 1) == (N, "spike_error")
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, **IN)])             # its end disagrees
    assert judged(m, 1) == (N, "spike_error")


def test_only_a_tracked_serve_changes_the_winner():
    m = match([N, F, N], [N, N, None])
    m[2] = dict(m[2], server=N)                                           # detected serving, not tracked
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, **IN)])
    assert judged(m, 1) == (F, "defense_error")


def test_own_strike_out_keeps_the_winner():
    m = match([N, F], [N, None])
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, (10, 5), **OUT)])   # the winner's own attack tracked out
    assert judged(m, 1) == (F, "defense_error")


def test_the_end_alone_keeps_the_winner():
    m = match([N, F, F], [N, N, F])
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, (3, 10), **OUT)])
    assert judged(m, 1) == (F, "defense_error")


def test_users_winner_is_kept_and_the_server_is_the_tracked_serve():
    m = match([N, N], [N, F])
    m[0] = dict(m[0], by_user=True)
    assert judged(m, 0) == (N, "receive_error")
    assert settle(m)[1]["server"] == F
    assert judged(m, 1) == (N, "serve_error")


def test_disagreeing_serve_evidence_is_settled_by_the_previous_winner():
    m = match([F, F], [F, None])
    m[1] = dict(m[1], server=N, touches=[T("serve", F, (4, 7), seen=False, landing_zone=5), rcv(N, seen=False),
                                         st(N, seen=False), T("spike", N)])
    assert settle(m)[1]["server"] == F
    assert judged(m, 1) == (F, "spike_error")


def test_a_new_sets_first_serve_says_nothing_of_the_rally_before():
    m = match([N, F, N], [N, N, N], sets={1: 1, 2: 1, 3: 2})
    m[1] = ending(m[1], [srv(N), *build_up(F), atk(F, **IN)])
    assert judged(m, 1) == (F, "defense_error")
    m = match([F, F], [F, None], sets={1: 1, 2: 2})
    m[1] = dict(m[1], server=N, touches=[T("serve", F, (4, 7), seen=False, landing_zone=5)])
    assert settle(m)[1]["server"] is None


def test_a_warm_up_rally_is_not_changed():
    m = match([N, F], [N, N], sets={1: None, 2: 1})
    assert judged(m, 0)[0] == N


# ---- the blobs: corrections, sides, camera positions ----

FLOOR = {"left_near": [100, 950], "left_far": [300, 450], "right_near": [1800, 900], "right_far": [1600, 400]}
SWAPPED = {"left_near": [100, 400], "left_far": [300, 900], "right_near": [1800, 450], "right_far": [1600, 950]}


def blobs(winners=("near", "far")):
    """Two rallies, each an ace: rally 1 served from the court's left end
    (x 0-9), rally 2 from its right end, both tracked."""
    def serve(eid, t, x0, x1, rally_id):
        event = {"id": eid, "time": t, "label": "serve", "rally_id": rally_id, "court_xy": [x0, 4.0], "ball_3d": [x0, 4.0, 2.5]}
        arc = {"label": "serve", "from": eid, "to": None, "start": t, "end": t + 1.0, "source": "ball",
               "points": [[x0, 4.0, 2.5], [x1, 4.0, 0.2]]}
        return event, arc

    e1, a1 = serve("f30", 1.0, 1.0, 14.0, 1)
    e2, a2 = serve("f330", 11.0, 17.0, 4.0, 2)
    court = {"segments": [{"start": 0.0, "calibration": {"net_height_m": 2.24, "points": FLOOR}}],
             "events": [e1, e2], "arcs": [a1, a2]}
    rallies = [{"id": "r1", "index": 1, "start": 0.0, "end": 5.0, "winner": winners[0]},
               {"id": "r2", "index": 2, "start": 10.0, "end": 15.0, "winner": winners[1]}]
    return {"rally_outcomes": []}, court, rallies


def corrections(**kw):
    return {"actions": [], "scores": [], "rally_winner_overrides": {}, **kw}


def test_judge_changes_a_winner_by_the_next_tracked_serve():
    analysis, court, rallies = blobs()
    assert loss_rule.judge(analysis, court, None, rallies) == [
        {"rally_index": 1, "winner": "far", "loss_reason": "serve_error",
         "deciding": {"event_id": "f30", "effect": "lost"},
         "stats": [{"event_id": "f30", "stat": "serve.error"}]},
        {"rally_index": 2, "winner": "far", "loss_reason": "receive_error",
         "deciding": {"event_id": "f330", "effect": "won"},
         "stats": [{"event_id": "f330", "stat": "serve.ace"}]},
    ]


def test_judge_keeps_the_users_winner():
    analysis, court, rallies = blobs()
    got = loss_rule.judge(analysis, court, corrections(rally_winner_overrides={"1": "near"}), rallies)
    assert got[0] == {"rally_index": 1, "winner": "near", "loss_reason": "receive_error",
                      "deciding": {"event_id": "f30", "effect": "won"},
                      "stats": [{"event_id": "f30", "stat": "serve.ace"}]}


def test_judge_drops_removed_touches():
    analysis, court, rallies = blobs()
    got = loss_rule.judge(analysis, court, corrections(actions=[{"key": "11.000", "removed": True}]), rallies)
    assert got[0]["winner"] == "near"            # rally 2's serve is gone: nothing changes rally 1


def test_judge_still_judges_a_point_whose_score_clip_is_hidden():
    # Three aces served from near, far, near; the detector names each server
    # the winner. Hiding a Score clip only hides the clip: the point still
    # counts in the App, and its serve still tells who won the rally before.
    analysis, court, rallies = blobs()
    e3 = {"id": "f630", "time": 21.0, "label": "serve", "rally_id": 3, "court_xy": [1.0, 4.0], "ball_3d": [1.0, 4.0, 2.5]}
    court = dict(court, events=[*court["events"], e3], arcs=[*court["arcs"], {
        "label": "serve", "from": "f630", "to": None, "start": 21.0, "end": 22.0, "source": "ball",
        "points": [[1.0, 4.0, 2.5], [14.0, 4.0, 0.2]]}])
    rallies = [dict(rallies[0], winner="near"), dict(rallies[1], winner="far"),
               {"id": "r3", "index": 3, "start": 20.0, "end": 25.0, "winner": "near"}]
    shown = loss_rule.judge(analysis, court, None, rallies)
    assert [(p["rally_index"], p["winner"]) for p in shown] == [(1, "far"), (2, "near"), (3, "near")]
    hidden = loss_rule.judge(analysis, court, corrections(scores=[{"key": "rally-R2", "removed": True}]), rallies)
    assert hidden == shown


def test_judge_names_no_touch_where_the_user_marked_another_reason():
    analysis, court, rallies = blobs()
    ace = {"rally_index": 2, "winner": "far", "loss_reason": "receive_error",
           "deciding": {"event_id": "f330", "effect": "won"},
           "stats": [{"event_id": "f330", "stat": "serve.ace"}]}
    # The user's reason stands over the rule's: the touch and the sheet the
    # rule read off its own reason are not the user's point.
    marked = corrections(scores=[{"key": "rally-R2", "removed": False, "loss_reason": "spike_error"}])
    assert loss_rule.judge(analysis, court, marked, rallies)[1] == dict(ace, deciding=None, stats=[])
    agreed = corrections(scores=[{"key": "rally-R2", "removed": False, "loss_reason": "receive_error"}])
    assert loss_rule.judge(analysis, court, agreed, rallies)[1] == ace
    # A rally with a whistle: its Score clip is keyed by the whistle's time.
    court = dict(court, events=[*court["events"], {"id": "f390", "time": 13.0, "label": "score", "rally_id": 2}])
    marked = corrections(scores=[{"key": "13.000", "removed": False, "loss_reason": "spike_error"}])
    assert loss_rule.judge(analysis, court, marked, rallies)[1] == dict(ace, deciding=None, stats=[])


def test_judge_reads_the_sets():
    analysis, court, rallies = blobs()
    got = loss_rule.judge(analysis, court, corrections(sets={"starts": [2], "ends": []}), rallies)
    assert got[0]["winner"] == "near"            # rally 1 is a warm-up


def test_judge_names_sides_on_the_matchs_axis():
    analysis, court, rallies = blobs(winners=("left", "right"))
    assert [p["winner"] for p in loss_rule.judge(analysis, court, None, rallies)] == ["right", "right"]


def test_judge_reads_each_camera_positions_ends():
    analysis, court, rallies = blobs()
    court = copy.deepcopy(court)
    court["segments"].append({"start": 8.0, "calibration": {"net_height_m": 2.24, "points": SWAPPED}})
    # From the second position the court's right end is the near one: rally 2
    # was served from the near side, as rally 1's winner.
    assert [p["winner"] for p in loss_rule.judge(analysis, court, None, rallies)] == ["near", "far"]


def test_judge_leaves_a_camera_position_with_one_end_placed_unjudged():
    # From the second position only the left end's lines were placed: which
    # end is near cannot be told, so no touch there has a side.
    analysis, court, rallies = blobs()
    court = copy.deepcopy(court)
    one_end = {k: v for k, v in FLOOR.items() if k.startswith("left")}
    court["segments"].append({"start": 8.0, "calibration": {"net_height_m": 2.24, "points": one_end}})
    got = loss_rule.judge(analysis, court, None, rallies)
    assert got[1] == {"rally_index": 2, "winner": "far", "loss_reason": None, "deciding": None, "stats": []}
    assert got[0]["winner"] == "near"            # nor does its serve say who won rally 1
    # Rally 1 under the one-ended position: rally 2's tracked serve from far
    # does not change its winner either.
    court["segments"] = [{"start": 0.0, "calibration": {"net_height_m": 2.24, "points": one_end}},
                         {"start": 8.0, "calibration": {"net_height_m": 2.24, "points": FLOOR}}]
    got = loss_rule.judge(analysis, court, None, rallies)
    assert got[0] == {"rally_index": 1, "winner": "near", "loss_reason": None, "deciding": None, "stats": []}
    assert got[1]["winner"] == "far"


def test_judge_reads_a_turned_flight_as_one():
    # Rally 2's ace split where the ball turned (positions.py C4): the
    # first arc stays on the server's side, the turn takes it on over —
    # both on to the touch after, listed in any order.
    analysis, court, rallies = blobs()
    expected = loss_rule.judge(analysis, court, None, rallies)
    court = copy.deepcopy(court)
    serve = court["arcs"][1]
    serve |= {"end": 11.4, "to": "f400", "points": [[17.0, 4.0, 2.5], [12.0, 4.0, 3.0]]}
    turn = serve | {"start": 11.4, "end": 12.0, "turn": True, "points": [[12.0, 4.0, 3.0], [4.0, 4.0, 0.2]]}
    court["arcs"].insert(0, turn)
    assert loss_rule.judge(analysis, court, None, rallies) == expected


def test_a_turn_with_no_flight_before_it_is_ignored():
    analysis, court, rallies = blobs()
    expected = loss_rule.judge(analysis, court, None, rallies)
    court = copy.deepcopy(court)
    court["arcs"].append(court["arcs"][1] | {"from": "f999", "start": 11.4, "turn": True})
    assert loss_rule.judge(analysis, court, None, rallies) == expected


def test_judge_rejects_an_unreadable_blob():
    analysis, court, rallies = blobs()
    with pytest.raises(InvalidInputError):
        loss_rule.judge(analysis, {"segments": court["segments"]}, None, rallies)


def test_judge_reads_touches_flights_and_servers_from_the_action_fix():
    # The analysis says rally 1 was served by far, and the court blob tracks
    # rally 2's serve (which makes far rally 1's winner). The fix dropped
    # every touch and says near served rally 1: only the fix is read.
    analysis, court, rallies = blobs()
    analysis = {"rally_outcomes": [{"rally_index": 1, "serving_side": "far"}]}
    fix = {"version": 1, "action_events": [], "attacks": [], "events": [], "arcs": [],
           "rally_outcomes": [{"rally_index": 1, "serving_side": "near"}]}
    without = loss_rule.judge(analysis, court, None, rallies)
    with_fix = loss_rule.judge(analysis, court, None, rallies, action_fix=fix)
    assert without[0]["winner"] == "far"
    assert with_fix[0] == {"rally_index": 1, "winner": "near", "loss_reason": "receive_error",
                           "deciding": None, "stats": []}
