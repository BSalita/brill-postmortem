"""Tests of brill_book_rules (the Book_Rule column and the Book rules section), with the seat router faked.

    python -m pytest test_brill_book_rules.py
"""
import polars as pl

import brill_book_rules as br

# Board 1 of a Daily IMP: our Novel entrant South, dealer North; the router's /cite answer for it.
ROW = {'Board': 1, 'Entrant': 'MortyAINovel', 'Dealer': 'N', 'Vul': 'None', 'Scoring': 'IMP',
       'PBN': 'N:AK4.KQ872.A6.K93 T962.T43.KJ94.A2 QJ85.AJ5.8753.75 73.96.QT2.QJT864',
       'bid_type': ['Contract', 'Penalty', 'Contract', 'Penalty', 'Contract', 'Penalty', 'Contract', 'Penalty',
                    'Contract', 'Penalty', 'Penalty', 'Penalty'],
       'bid_denom': ['hearts', None, 'hearts', None, 'nt', None, 'clubs', None, 'hearts', None, None, None],
       'bid_level': [1, None, 2, None, 2, None, 3, None, 4, None, None, None],
       'bid_penalty': [None, 'passed', None, 'passed', None, 'passed', None, 'passed', None, 'passed', 'passed',
                       'passed']}
OTHER = dict(ROW, Entrant='Pat Example')
ANSWER = {'entrant': 'novel', 'seat': 'S', 'bookCommit': 'c3b-efd996df', 'calls': [
    {'index': 2, 'call': '2H', 'source': 'recomputed', 'chapter': '02-responses.md', 'section': '2.2 Example section',
     'table': 'responses', 'row': 'M.11', 'rule': '0000aaaa', 'bookCall': '2H', 'when': 'HCP 6+, 3+ hearts',
     'terms': {'HCP': 'high-card points'}, 'decidedBy': 'book+search', 'who': 'Simulation'},
    {'index': 6, 'call': '3C', 'source': 'log', 'chapter': '09-resp2.md', 'row': 'RM.1', 'rule': '0000bbbb',
     'bookCall': '4H', 'when': 'partner bid notrump', 'decidedBy': 'search', 'lookaheadDiff': 1.5},
    {'index': 10, 'call': 'PASS', 'decidedBy': 'none'},
]}


def test_inputs_from_the_dataframe():
    assert br.auction_of(ROW) == ['1H', 'P', '2H', 'P', '2N', 'P', '3C', 'P', '4H', 'P', 'P', 'P']
    assert br.hand_of(ROW['PBN']) == 'QJ85.AJ5.8753.75'
    assert br.hand_of('E:' + ' '.join(ROW['PBN'][2:].split()[1:] + ROW['PBN'][2:].split()[:1])) == 'QJ85.AJ5.8753.75'
    p = br.cite_params(ROW)
    assert p == {'dealer': 'N', 'vul': 'None', 'hand': 'QJ85.AJ5.8753.75',
                 'auction': '1H,P,2H,P,2N,P,3C,P,4H,P,P,P', 'matchtype': 'IMP', 'board': 1, 'seat': 'S'}
    assert br.cite_params(dict(ROW, Vul='N_S', Scoring='MP'))['vul'] == 'NS'
    assert br.cite_params(dict(ROW, Vul='Both', Scoring='MP'))['matchtype'] == 'MP'
    assert br.cite_params(dict(ROW, bid_type=['Contract'], bid_denom=['bananas'], bid_level=[1],
                               bid_penalty=[None])) is None


def test_fetch_event_asks_only_for_novel_tables(monkeypatch):
    asked = []

    def fake_get(path, params, timeout=20.0):
        asked.append((path, params['board']))
        return dict(ANSWER)

    monkeypatch.setattr(br, '_get', fake_get)
    monkeypatch.setattr(br, 'SEAT_API_BASE_URL', 'http://127.0.0.1:8560/seat')
    df = pl.DataFrame([ROW, OTHER])
    answers = br.fetch_event(df, 'tid-1')
    assert asked == [('/novel/cite', 1)]
    assert list(answers) == [(1, 'MortyAINovel')]
    assert answers[(1, 'MortyAINovel')]['auction'][:3] == ['1H', 'P', '2H']
    assert br.fetch_event(pl.DataFrame([OTHER]), 'tid-2') is None


def test_off_in_the_public_app(monkeypatch):
    asked = []
    monkeypatch.setattr(br, '_get', lambda *a, **k: asked.append(a) or dict(ANSWER))
    monkeypatch.setattr(br, 'SEAT_API_BASE_URL', '')
    df = pl.DataFrame([ROW, OTHER])
    assert br.fetch_event(df, 'tid-4') is None and asked == []
    assert br.add_book_rule_column(df, None).columns == df.columns


def test_router_down_leaves_the_report_alone(monkeypatch):
    monkeypatch.setattr(br, '_get', lambda *a, **k: None)
    monkeypatch.setattr(br, 'SEAT_API_BASE_URL', 'http://127.0.0.1:8560/seat')
    df = pl.DataFrame([ROW, OTHER])
    answers = br.fetch_event(df, 'tid-3')
    assert answers is None
    assert br.add_book_rule_column(df, answers).columns == df.columns


def test_column_and_cell_text():
    df = pl.DataFrame([ROW, OTHER]).with_columns(pl.col('Board').cast(pl.UInt8))
    out = br.add_book_rule_column(df, {(1, 'MortyAINovel'): ANSWER})
    assert out.height == 2 and out.schema['Board'] == pl.UInt8
    cell = out.filter(pl.col('Entrant') == 'MortyAINovel')[br.COLUMN][0]
    assert cell == ('2♥ book+search 02-responses M.11 "HCP 6+, 3+ hearts" | '
                    '3♣ search 09-resp2 RM.1 (book 4♥) "partner bid notrump" | Pass none')
    assert out.filter(pl.col('Entrant') == 'Pat Example')[br.COLUMN][0] is None


def test_section_rows_and_summary():
    answers = {(1, 'MortyAINovel'): dict(ANSWER, auction=br.auction_of(ROW))}
    frame = br.calls_frame(answers, 'MortyAINovel')
    assert frame['Call'].to_list() == ['2♥', '3♣', 'Pass']
    assert frame['Auction_Before'].to_list()[:2] == ['1♥ Pass', '1♥ Pass 2♥ Pass 2NT Pass']
    assert frame['Decided_By'].to_list() == ['book+search', 'search', 'none']
    assert frame['Rule_Id'].to_list() == ['0000aaaa', '0000bbbb', None]
    assert frame['Book_Call'].to_list()[:2] == ['2♥', '4♥']
    assert frame['Search_Margin'].to_list()[1] == 1.5
    assert frame['Terms'][0] == 'HCP: high-card points'
    assert frame['Source'].to_list()[:2] == ['recomputed', 'at the table']
    assert br.summary_line(answers, 'MortyAINovel') == (
        "MortyAINovel's 3 calls: 1 by the book with the search agreeing, 1 by the search over the book, "
        "1 with no book row.")
    assert br.summary_line(answers, 'Pat Example') is None
