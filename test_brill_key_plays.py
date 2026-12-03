"""Tests of brill_key_plays.py: the Key_Play column, the summary line and the API being down.

    python -m pytest test_brill_key_plays.py -q
"""
import polars as pl

import brill_key_plays as kp


def _answer():
    def play(name, trick, decider, missed=False, who='declarer'):
        return dict(name=name, cell=f'{name} ({who}, T{trick})', trick=trick, decider=decider, missed=missed)
    return dict(indexed=True, tables_in_index=6, tables_with_key_play=3, tables=[
        dict(board=7, entrant_name='Pat Example', seat='S', key_play='Simple squeeze (declarer, T11)',
             key_plays=[play('Simple squeeze', 11, 'S')]),
        dict(board=19, entrant_name='Pat Example', seat='S', key_play='Missed throw-in (declarer, T9) +1',
             key_plays=[play('Missed throw-in', 9, 'S', missed=True),
                        play('Trump coup', 4, 'W', who='defender')]),
        dict(board=7, entrant_name='Lia', seat='S', key_play='Double squeeze (declarer, T10)',
             key_plays=[play('Double squeeze', 10, 'N')]),
    ])


def _df():
    return pl.DataFrame({'Board': [7, 7, 19, 19], 'Entrant': ['Pat Example', 'Lia', 'Pat Example', 'Lia'],
                         'Contract': ['4SS', '6NN', '3NS', '3NS']},
                        schema={'Board': pl.UInt8, 'Entrant': pl.String, 'Contract': pl.String})


def test_column_joined_on_board_and_entrant():
    out = kp.add_key_play_column(_df(), _answer())
    assert out.schema['Board'] == pl.UInt8 and len(out) == 4
    got = dict(zip(zip(out['Board'], out['Entrant']), out['Key_Play']))
    assert got[(7, 'Pat Example')] == 'Simple squeeze (declarer, T11)'
    assert got[(19, 'Pat Example')] == 'Missed throw-in (declarer, T9) +1'
    assert got[(7, 'Lia')] == 'Double squeeze (declarer, T10)'
    assert got[(19, 'Lia')] is None
    # joined twice (an entrant change re-applies): still one column
    assert kp.add_key_play_column(out, _answer()).columns.count('Key_Play') == 1


def test_no_column_without_labels():
    df = _df()
    assert kp.add_key_play_column(df, None) is df                       # API down
    assert kp.add_key_play_column(df, dict(indexed=False, tables=[])) is df   # event not in the index


def test_summary_line():
    a = _answer()
    assert kp.summary_line(a, 'Pat Example') == ('2 key plays this session: you executed a simple squeeze on '
                                                'board 7; missed a throw-in on board 19.')
    # Lia's double squeeze was made by North (partner): not "you"
    assert kp.summary_line(a, 'Lia') is None
    assert kp.summary_line(a, 'Nobody') is None                          # an empty session says nothing
    assert kp.summary_line(None, 'Pat Example') is None
    assert kp.field_line(a) == '3 tables of this event had a key play.'


def test_articles():
    assert kp._article('automatic simple squeeze') == 'an automatic simple squeeze'
    assert kp._lower('Bath coup') == 'Bath coup' and kp._lower('Dummy reversal') == 'dummy reversal'


def test_api_unreachable(monkeypatch):
    monkeypatch.setattr(kp, 'PLAY_EXPLAIN_API_BASE_URL', 'http://127.0.0.1:9')   # nothing listens on port 9
    assert kp.fetch_event('54c5a87a-3446-4215-9bb2-e470b8eacae0') is None
    assert kp.fetch_board('54c5a87a-3446-4215-9bb2-e470b8eacae0', 7) is None
    assert 'error' in kp.fetch_call({'url': '/play/explain?hand=x'})


def test_cards_frame():
    t = dict(cards=[dict(trick=5, seat='S', card='D8', card_played='D8', play='Finesse', key=False,
                         text='leading toward the ♦KJ tenace'),
                    dict(trick=11, seat='S', card='D6', card_played='S4', play='Missed throw-in', key=True,
                         text='available, not played: ♦6 instead of ♠4')])
    f = kp.cards_frame(t)
    assert f.columns == ['Trick', 'Seat', 'Card', 'Play', 'Reason']
    assert f.row(0) == (5, 'S', '♦8', 'Finesse', 'Leading toward the ♦KJ tenace.')
    assert f.row(1)[2:4] == ('♦6 (played ♠4)', '★ Missed throw-in')


def test_demote_headings():
    assert kp.demote_headings('## Why ♦3?\n- a\n### More') == '#### Why ♦3?\n- a\n##### More'
