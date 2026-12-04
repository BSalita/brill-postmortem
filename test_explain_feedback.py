"""Tests of explain_feedback.py: the records it builds pass the store's checks (morty-book feedback.py), the route
and parameters come back from a card's link, and an unreachable store is reported, not raised.

    python -m pytest test_explain_feedback.py -q
"""
import os
import sys
import tempfile

import explain_feedback as F

import pytest

# morty-book's feedback.py (the store): beside this repo in the dev tree, or MORTY_BOOK; skipped elsewhere
BOOK = os.environ.get('MORTY_BOOK') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'morty-book')


def _store():
    if not os.path.exists(os.path.join(BOOK, 'feedback.py')):
        pytest.skip('morty-book feedback.py not found (set MORTY_BOOK)')
    sys.path.insert(0, BOOK)
    import feedback
    return feedback


def test_route_params():
    route, params = F.route_params('/play/explain?hand=AK.QJ.T9.8765432&seat=S&played=C2+C5&board=7')
    assert route == '/play/explain'
    assert params == {'hand': 'AK.QJ.T9.8765432', 'seat': 'S', 'played': 'C2 C5', 'board': '7'}


def test_key_play_record_is_accepted():
    feedback = _store()
    rec = F.record('card', 'wrong', '/play/key_plays', {'tournament': 't-1', 'board': 12, 'entrant': 'someone'},
                   {'title': 'Double squeeze (declarer, T11)', 'version': None}, 'abc123',
                   statement='There is no squeeze: the threat in clubs is gone by trick 9',
                   tags=['squeeze'], deal_ref={'event': 't-1', 'board': 12})
    assert 'version' not in rec['shown'] or rec['shown']['version'] is None
    store = feedback.Store(tempfile.mkdtemp())
    out = store.add(rec, client='test')
    assert out['stored']
    got = store.read()[0]
    assert got['source'] == F.SOURCE and got['route'] == '/play/key_plays' and got['who'] == 'abc123'
    assert 'someone@' not in str(got)


def test_explained_card_record_is_accepted():
    feedback = _store()
    route, params = F.route_params('/play/explain?hand=AK.QJ.T9.8765432&seat=S')
    md = '## Why ♦3?\nBecause ...'
    rec = F.record('card', 'unclear', route, params, {'title': 'Why ♦3?', 'digest': F.digest(md), 'card_played': 'D3'},
                   'abc123', reason='call me on +44 20 7946 0958')
    store = feedback.Store(tempfile.mkdtemp())
    store.add(rec, client='test')
    got = store.read()[0]
    assert '7946' not in got['reason']           # the store removes phone numbers


def test_unreachable_store():
    status, answer = F.send({'kind': 'card'}, url='http://127.0.0.1:9/feedback', timeout=2)
    assert status == 0 and 'could not be reached' in answer['error']
