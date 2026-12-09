"""Book rule: the book row behind each call our Novel entrant made at the Brill tables, shown in the postmortem.

Morty AI Novel GIB (Brill name MortyAINovel) bids from a book (morty-book) with Morty's search. For each of its
calls the seat router answers who decided it and which row of the book it comes from:

    decidedBy   book          the book's call, no search
                book+search   the search ran and kept the book's call
                search        the search overruled the book: the cited row is the overruled one, bookCall its call
                none          no row of the book applies (or a fallback bid without the book)

INTERNAL ONLY. The book's rules stay off public pages (the user, 2026-11-27, kept 2026-12-08: "Keep them hidden"),
so this is OFF unless SEAT_API_BASE_URL is set, which only an internal (tailnet) instance of the app does. The seat
router answers its GET /seat/<entrant>/cite only to callers that do not come through the Cloudflare tunnel.

The answers come from the seat router's GET /seat/<entrant>/cite, one request a board. The router reads its own call
log: calls made since 2026-12-08 20:33 CET carry the citation the bidder gave at the table; older ones are recomputed
from the same book. This module only asks and shows. When it is off or the router cannot be reached, every function
returns None or an empty result and the postmortem looks as before (no Book_Rule column).

    answers = fetch_event(df, tournament_id)       # {(board, entrant): router answer}, cached per session
    df = add_book_rule_column(df, answers)          # Book_Rule: '1N book+search 01-openings 1.10 "..."' or null
    summary_line(answers, 'MortyAINovel')           # "Morty AI Novel GIB's 21 calls: book 5, ..."
    render_section(df, answers, entrant)            # one row per call: chapter, section, row, condition, rule id

Network robots (2026-12-09; the user: "yes, do the citations on the network robots"): Morty AI (Brill name MortyAI)
bids with networks and search, not from a book, and Brill reaches it on prod BEN's own API. Its calls never change;
the router's /seat/morty/cite matches each one against the GIB book's row for the hand there (cite server), and the
call gets an agreement instead of decidedBy:

    book_agrees   the book's row gives the robot's call
    book_differs  a specific row of the book says another call (Book call)
    no_rule       only the table's catch-all "otherwise" row matched: the book has no specific rule here
    none          no row of the book applies
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import polars as pl

# The seat router's internal address (e.g. http://127.0.0.1:8560/seat); unset (the public app) = Book rules off.
SEAT_API_BASE_URL = (os.environ.get('SEAT_API_BASE_URL') or '').rstrip('/')
# Brill entrant name -> the seat router's entrant path. Only book-driven (Novel) entrants cite a book.
NOVEL_ENTRANTS: Dict[str, str] = json.loads(os.environ.get('BRILL_NOVEL_ENTRANTS') or '{"MortyAINovel": "novel"}')
# Network robots whose calls are matched against their system's book (router /seat/<path>/cite, agreement). They
# join NOVEL_ENTRANTS, which the app reads as "every entrant whose calls are cited" (the name is the app's).
NETWORK_ENTRANTS: Dict[str, str] = json.loads(os.environ.get('BRILL_NETWORK_ENTRANTS') or '{"MortyAI": "morty"}')
NOVEL_ENTRANTS = {**NETWORK_ENTRANTS, **NOVEL_ENTRANTS}
AGREEMENT = {'book_agrees': 'agrees with the book', 'book_differs': 'differs from the book',
             'no_rule': 'no specific rule', 'none': 'no book row'}
WHO = {'NN': 'network', 'Simulation': 'search'}
HEADERS = {'User-Agent': 'brill-postmortem/1.0'}
COLUMN = 'Book_Rule'
_SESSION_KEY = 'brill_book_rules_cache'
DENOM = {'clubs': 'C', 'diamonds': 'D', 'hearts': 'H', 'spades': 'S', 'nt': 'N'}
PENALTY = {'passed': 'P', 'doubled': 'X', 'redoubled': 'XX'}
VUL = {'None': 'None', 'N_S': 'NS', 'E_W': 'EW', 'Both': 'All', 'NS': 'NS', 'EW': 'EW', 'All': 'All'}
SYM = {'S': '♠', 'H': '♥', 'D': '♦', 'C': '♣', 'N': 'NT'}
DECIDED = {'book': 'book', 'book+search': 'book+search', 'search': 'search', 'none': 'none'}


# ---- inputs from the postmortem dataframe

def auction_of(row: Dict[str, Any]) -> Optional[List[str]]:
    """The table's auction from the bid_* list columns: ['1D', 'P', '1N', 'X', ...]; None when it cannot be read."""
    types, denoms = row.get('bid_type') or [], row.get('bid_denom') or []
    levels, penalties = row.get('bid_level') or [], row.get('bid_penalty') or []
    out = []
    for t, d, lv, p in zip(types, denoms, levels, penalties):
        if t == 'Contract' and d in DENOM and lv:
            out.append(f'{int(lv)}{DENOM[d]}')
        elif t == 'Penalty' and p in PENALTY:
            out.append(PENALTY[p])
        else:
            return None
    return out or None


def hand_of(pbn: Optional[str], seat: str = 'S') -> Optional[str]:
    """One seat's hand from a PBN deal 'N:s.h.d.c ...' as Brill writes it: spades.hearts.diamonds.clubs."""
    if not pbn or ':' not in pbn:
        return None
    first, hands = pbn.split(':', 1)
    hands = hands.split()
    if len(hands) != 4 or first.upper() not in 'NESW':
        return None
    return hands[('NESW'.index(seat) - 'NESW'.index(first.upper())) % 4]


def cite_params(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The router's /cite query for one table, or None when the row lacks a deal or an auction."""
    auction, hand = auction_of(row), hand_of(row.get('PBN'))
    if not auction or not hand or row.get('Dealer') not in ('N', 'E', 'S', 'W'):
        return None
    return {'dealer': row['Dealer'], 'vul': VUL.get(str(row.get('Vul')), 'None'), 'hand': hand,
            'auction': ','.join(auction), 'matchtype': 'MP' if row.get('Scoring') == 'MP' else 'IMP',
            'board': int(row['Board']), 'seat': 'S'}


# ---- the router

def _get(path: str, params: Dict[str, Any], timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    """GET a seat router route; None when it is down, slow or answers an error."""
    url = SEAT_API_BASE_URL + path + '?' + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    except Exception:  # noqa: BLE001   unreachable, refused, timeout, bad JSON: no citations
        return None


def _cache() -> Dict[Any, Any]:
    try:
        import streamlit as st
        return st.session_state.setdefault(_SESSION_KEY, {})
    except Exception:  # noqa: BLE001   outside Streamlit (tests)
        return {}


def novel_tables(df: Optional[pl.DataFrame]) -> List[Dict[str, Any]]:
    """The rows of the event played by a Novel entrant."""
    if df is None or 'Entrant' not in df.columns or not NOVEL_ENTRANTS:
        return []
    return df.filter(pl.col('Entrant').is_in(list(NOVEL_ENTRANTS))).to_dicts()


def fetch_event(df: Optional[pl.DataFrame], tournament_id: Optional[str]) -> Optional[Dict[Tuple[int, str], Dict]]:
    """{(board, entrant): the router's /cite answer} for every Novel table of the event, or None when the event
    has no Novel table or the router answered none of them. Cached per session (a failed event is asked again)."""
    if not SEAT_API_BASE_URL:                # the public app: the book's rules stay hidden
        return None
    rows = novel_tables(df)
    if not rows or not tournament_id:
        return None
    cache = _cache()
    key = ('event', tournament_id)
    if key in cache:
        return cache[key]
    jobs = {}
    for row in rows:
        params = cite_params(row)
        if params:
            jobs[(int(row['Board']), row['Entrant'])] = (f"/{NOVEL_ENTRANTS[row['Entrant']]}/cite", params)
    answers: Dict[Tuple[int, str], Dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:   # the router allows 12 at once a client
        futures = {pool.submit(_get, path, params): k for k, (path, params) in jobs.items()}
        for f in concurrent.futures.as_completed(futures):
            answer = f.result()
            if answer and isinstance(answer.get('calls'), list):
                answer['auction'] = jobs[futures[f]][1]['auction'].split(',')
                answers[futures[f]] = answer
    if not answers:
        return None
    cache[key] = answers
    return answers


# ---- what is shown

def nice_call(call: Optional[str]) -> str:
    if not call:
        return ''
    if call in ('PASS', 'P'):
        return 'Pass'
    if call in ('X', 'XX'):
        return call
    return call[0] + SYM.get(call[1:], call[1:])


def chapter_label(chapter: Optional[str]) -> str:
    """'01-openings.md' -> '01-openings'."""
    return (chapter or '').rsplit('.md', 1)[0]


def place(c: Dict[str, Any]) -> str:
    """Chapter and row: '01-openings 1.10'."""
    return ' '.join(x for x in (chapter_label(c.get('chapter')), str(c.get('row') or '')) if x)


def call_text(c: Dict[str, Any]) -> str:
    """One call in the board table: '1♥ book+search 02-responses 1.4 "HCP 6+, 4+ hearts"'; an overruled row
    names the book's call: '3NT search overruled 04-rebid 2.7 (book 4♥) "..."'. A network robot's call:
    '1♥ agrees with the book 02-responses 1.4 "..."', '3NT differs from the book 04-rebid 2.7 (book 4♥) "..."',
    'X no specific rule'."""
    if c.get('agreement'):
        a = c['agreement']
        parts = [nice_call(c.get('call')), AGREEMENT.get(a, a)]
        if c.get('rule') and a in ('book_agrees', 'book_differs'):
            parts.append(place(c))
            if a == 'book_differs' and c.get('bookCall'):
                parts.append(f"(book {nice_call(c['bookCall'])})")
            if c.get('when') and c['when'] != 'otherwise':
                parts.append(f'"{c["when"]}"')
        return ' '.join(p for p in parts if p)
    decided = c.get('decidedBy') or 'none'
    parts = [nice_call(c.get('call')), DECIDED.get(decided, decided)]
    if c.get('rule'):
        parts.append(place(c))
        if c.get('bookCall') and c.get('bookCall') != c.get('call'):
            parts.append(f"(book {nice_call(c['bookCall'])})")
        if c.get('when'):
            parts.append(f'"{c["when"]}"')
    return ' '.join(p for p in parts if p)


def book_rule_frame(answers: Optional[Dict[Tuple[int, str], Dict]]) -> pl.DataFrame:
    rows = [dict(Board=b, Entrant=e, Book_Rule=' | '.join(call_text(c) for c in a['calls']) or None)
            for (b, e), a in (answers or {}).items()]
    return pl.DataFrame(rows, schema={'Board': pl.Int64, 'Entrant': pl.String, COLUMN: pl.String})


def add_book_rule_column(df: Optional[pl.DataFrame], answers: Optional[Dict[Tuple[int, str], Dict]]) -> pl.DataFrame:
    """df with a Book_Rule column (null at tables of other entrants), joined on Board and Entrant; unchanged (no
    column) when there are no answers."""
    if df is None or not answers or 'Board' not in df.columns or 'Entrant' not in df.columns:
        return df
    if COLUMN in df.columns:
        df = df.drop(COLUMN)
    br = book_rule_frame(answers)
    return df.join(br.with_columns(pl.col('Board').cast(df.schema['Board'])), on=['Board', 'Entrant'], how='left')


def call_rows(answers: Optional[Dict[Tuple[int, str], Dict]], entrant: Optional[str] = None) -> List[Dict[str, Any]]:
    """One row per call (the section's table), boards in order."""
    out = []
    for (board, name), a in sorted((answers or {}).items()):
        if entrant and name != entrant:
            continue
        auction = a.get('auction') or []
        for n, c in enumerate(a.get('calls', []), 1):
            margin = c.get('searchMargin') if c.get('searchMargin') is not None else c.get('lookaheadDiff')
            index = c.get('index')
            before = ' '.join(nice_call(x) for x in auction[:index]) if isinstance(index, int) else None
            network = bool(c.get('agreement'))
            # a network robot: who decided is the robot's own (network alone, or its search); the book only agrees
            # or not. Its catch-all rows ("otherwise") are shown as "no specific rule", without the row.
            decided = (WHO.get(c.get('who'), c.get('who')) if network else c.get('decidedBy')) or 'none'
            catch_all = network and c.get('agreement') in ('no_rule', 'none')
            out.append({
                'Board': board, 'Entrant': name, 'Call_No': n,
                'Auction_Before': before or ('(first call)' if index == 0 else None),
                'Call': nice_call(c.get('call')), 'Decided_By': decided,
                'Agreement': AGREEMENT.get(c['agreement'], c['agreement']) if network else None,
                'Book_Call': (nice_call(c.get('bookCall')) if c.get('bookCall') and not catch_all
                              and (not network or c.get('agreement') == 'book_differs') else None),
                'Chapter': None if catch_all else chapter_label(c.get('chapter')) or None,
                'Section': None if catch_all else c.get('section'),
                'Row': str(c['row']) if c.get('row') is not None and not catch_all else None,
                'Condition': None if catch_all else c.get('when'),
                'Terms': None if catch_all else '; '.join(f'{k}: {v}' for k, v in (c.get('terms') or {}).items()) or None,
                'Search_Margin': margin, 'Rule_Id': None if catch_all else c.get('rule'),
                'Source': {'log': 'at the table', 'recomputed': 'recomputed'}.get(c.get('source'), c.get('source')),
            })
    return out


def calls_frame(answers, entrant=None) -> pl.DataFrame:
    schema = {'Board': pl.Int64, 'Entrant': pl.String, 'Call_No': pl.Int64, 'Auction_Before': pl.String,
              'Call': pl.String, 'Decided_By': pl.String, 'Agreement': pl.String, 'Book_Call': pl.String,
              'Chapter': pl.String, 'Section': pl.String, 'Row': pl.String, 'Condition': pl.String,
              'Terms': pl.String, 'Search_Margin': pl.Float64, 'Rule_Id': pl.String, 'Source': pl.String}
    frame = pl.DataFrame(call_rows(answers, entrant), schema=schema)
    if frame['Agreement'].null_count() == frame.height:      # Novel entrants only: no Agreement column
        frame = frame.drop('Agreement')
    return frame


def counts(answers, entrant=None) -> Dict[str, int]:
    """Calls by Decided_By (Novel entrants) or by agreement (network robots: key 'agreement:<value>')."""
    out: Dict[str, int] = {}
    inv = {v: k for k, v in AGREEMENT.items()}
    for r in call_rows(answers, entrant):
        k = f"agreement:{inv.get(r['Agreement'], r['Agreement'])}" if r.get('Agreement') else r['Decided_By']
        out[k] = out.get(k, 0) + 1
    return out


def summary_line(answers, entrant: Optional[str]) -> Optional[str]:
    """"MortyAINovel's 23 calls: 5 by the book, 12 by the book with the search agreeing, 6 by the search over the
    book." A network robot: "MortyAI's 23 calls: 18 agreeing with its book, 3 differing from a book rule, 2 where
    the book has no specific rule." None when the entrant is not cited or has no answered table."""
    if not answers or entrant not in NOVEL_ENTRANTS:
        return None
    n = counts(answers, entrant)
    total = sum(n.values())
    if not total:
        return None
    if any(k.startswith('agreement:') for k in n):           # a network robot's citations
        words = [(n.get('agreement:book_agrees', 0), 'agreeing with its book'),
                 (n.get('agreement:book_differs', 0), 'differing from a book rule'),
                 (n.get('agreement:no_rule', 0), 'where the book has no specific rule'),
                 (n.get('agreement:none', 0) + n.get('none', 0), 'with no book row')]
    else:
        words = [(n.get('book', 0), 'by the book'), (n.get('book+search', 0), 'by the book with the search agreeing'),
                 (n.get('search', 0), 'by the search over the book'), (n.get('none', 0), 'with no book row')]
    return (f"{entrant}'s {total} call{'' if total == 1 else 's'}: "
            + ', '.join(f'{k} {w}' for k, w in words if k) + '.')


SECTION_HELP = (
    "Each call of our book-driven entrant, with the place in its book. **Decided by**: *book* = the book's call, "
    "no search; *book+search* = the search ran and kept it (Search margin: its lead over the next call, IMPs or "
    "matchpoint share); *search* = the search overruled the book (Book call and Row are the overruled ones; "
    "Search margin: the chosen call's value over the book's); *none* = no row applies. **Rule id** stays the same "
    "while the row is unchanged in the book. **Source**: *at the table* = the citation the bidder gave with its "
    "call; *recomputed* = calls made before citations went live (2026-12-08 20:33 CET), cited again from the same book. "
    "Morty AI bids with networks and search, not from a book: its calls are matched against the GIB book "
    "(**Agreement**: *agrees with the book*; *differs from the book*, with the row and its Book call; *no specific "
    "rule* = only the table's catch-all row matched, so no row is shown; **Decided by** is Morty AI's own: "
    "*network* or *search*, when known).")


def render_section(df: Optional[pl.DataFrame], answers, entrant: Optional[str], all_entrants: str) -> None:
    """The Book rules section: one row per call of the chosen Novel entrant (every Novel entrant for the whole
    field). Says nothing for other entrants."""
    import streamlit as st
    import streamlitlib
    if not answers:
        return
    who = None if entrant == all_entrants else entrant
    if who is not None and who not in NOVEL_ENTRANTS:
        return
    frame = calls_frame(answers, who)
    if frame.is_empty():
        return
    if who is not None:
        frame = frame.drop('Entrant')
    st.markdown('### Book rules')
    st.caption(SECTION_HELP)
    streamlitlib.ShowDataFrameTable(frame, key=f'brill_book_rules_{who or "all"}')
