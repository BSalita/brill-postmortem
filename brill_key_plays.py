"""Key plays at the Brill tables: the card-play deal index's special plays, shown in the postmortem.

The labels come from the card-play explainer's API (GET /play/key_plays on PLAY_EXPLAIN_API_BASE_URL, default
http://127.0.0.1:8539), which looks them up in its deal index: squeezes, throw-ins, strip and endplays, coups,
dummy reversals, and throw-ins that were available but not played. This module only asks and shows; it holds no
detector. When the API cannot be reached, or the event is not in the deal index, every function here returns
None or an empty result and the postmortem looks as it did before (no Key_Play column).

    answer = fetch_event(tournament_id)            # one call an event, cached in the Streamlit session
    df = add_key_play_column(df, answer)           # Key_Play: "Double squeeze (declarer, T11)" or null
    summary_line(answer, 'Pat Example')             # "1 key play this session: you executed a throw-in on board 7."
    render_section(tournament_id, entrant, df)     # the filter, the sortable table and the board drill-down
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import polars as pl

import explain_feedback

PLAY_EXPLAIN_API_BASE_URL = os.environ.get('PLAY_EXPLAIN_API_BASE_URL', 'http://127.0.0.1:8539').rstrip('/')
HEADERS = {'User-Agent': 'brill-postmortem/1.0'}
COLUMN = 'Key_Play'
SYM = {'S': '♠', 'H': '♥', 'D': '♦', 'C': '♣'}
SEAT_NAMES = {'N': 'North', 'E': 'East', 'S': 'South', 'W': 'West'}
_SESSION_KEY = 'brill_key_plays_cache'


def _get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    """GET a play-explain route; None when the service is down, slow or answers an error."""
    url = PLAY_EXPLAIN_API_BASE_URL + path
    if params:
        url += ('&' if '?' in url else '?') + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        try:
            return {'error': json.loads(e.read().decode('utf-8')).get('error') or str(e), 'status': e.code}
        except Exception:  # noqa: BLE001
            return {'error': str(e), 'status': e.code}
    except Exception:  # noqa: BLE001   unreachable, timeout, bad JSON: no key plays
        return None


def _cache() -> Dict[Any, Any]:
    try:
        import streamlit as st
        return st.session_state.setdefault(_SESSION_KEY, {})
    except Exception:  # noqa: BLE001   outside Streamlit (tests)
        return {}


def fetch_event(tournament_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """The event's key plays, or None (API unreachable or answering an error). Cached per session."""
    if not tournament_id:
        return None
    cache = _cache()
    key = ('event', tournament_id)
    if key not in cache:
        answer = _get('/play/key_plays', {'tournament': tournament_id})
        if answer is None or 'error' in answer:
            return None                       # not cached: the next run tries again
        cache[key] = answer
    return cache[key]


def fetch_board(tournament_id: str, board: int, entrant: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Every labeled card of one table (or of every table of the board), for the drill-down."""
    cache = _cache()
    key = ('board', tournament_id, int(board), entrant)
    if key not in cache:
        params = {'tournament': tournament_id, 'board': int(board), 'cards': 'true'}
        if entrant:
            params['entrant'] = entrant
        answer = _get('/play/key_plays', params)
        if answer is None or 'error' in answer:
            return None
        cache[key] = answer
    return cache[key]


def fetch_call(call: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    """An explain or line-of-play answer for a card (BEN plays the position: seconds, sometimes a minute)."""
    cache = _cache()
    key = ('call', call.get('url'))
    if key not in cache:
        answer = _get(call['url'], timeout=timeout)
        if answer is None:
            return {'error': 'the card-play explainer could not be reached'}
        if 'error' in answer:
            return answer
        cache[key] = answer
    return cache[key]


def is_available(answer: Optional[Dict[str, Any]]) -> bool:
    """True when the event is in the deal index (its tables were labeled card by card)."""
    return bool(answer and answer.get('indexed'))


def key_play_frame(answer: Optional[Dict[str, Any]]) -> pl.DataFrame:
    rows = [dict(Board=int(t['board']), Entrant=t['entrant_name'], Key_Play=t['key_play'])
            for t in (answer or {}).get('tables', []) if t.get('key_play')]
    return pl.DataFrame(rows, schema={'Board': pl.Int64, 'Entrant': pl.String, COLUMN: pl.String})


def add_key_play_column(df: pl.DataFrame, answer: Optional[Dict[str, Any]]) -> pl.DataFrame:
    """df with a Key_Play column (null where the table has none), joined on Board and Entrant.
    df comes back unchanged (no column) when the event is not in the deal index or the API is down."""
    if df is None or not is_available(answer) or 'Board' not in df.columns or 'Entrant' not in df.columns:
        return df
    if COLUMN in df.columns:
        df = df.drop(COLUMN)
    kp = key_play_frame(answer)
    board_type = df.schema['Board']
    return df.join(kp.with_columns(pl.col('Board').cast(board_type)), on=['Board', 'Entrant'], how='left')


def _article(name: str) -> str:
    return ('an ' if name[:1].lower() in 'aeiou' else 'a ') + name


def _lower(name: str) -> str:
    """'Double squeeze' -> 'double squeeze'; proper names keep their capital (Bath coup)."""
    return name if name.startswith('Bath') else name[:1].lower() + name[1:]


def entrant_plays(answer: Optional[Dict[str, Any]], entrant: Optional[str]) -> List[Dict[str, Any]]:
    """The key plays the entrant (South) decided at their own tables: [{board, name, missed, trick, ...}]."""
    out = []
    for t in (answer or {}).get('tables', []):
        if entrant and t.get('entrant_name') != entrant:
            continue
        for k in t.get('key_plays', []):
            if k.get('decider') == t.get('seat', 'S'):
                out.append(dict(k, board=t['board']))
    out.sort(key=lambda k: (k['board'], k['trick']))
    return out


def summary_line(answer: Optional[Dict[str, Any]], entrant: Optional[str]) -> Optional[str]:
    """"2 key plays this session: you executed a simple squeeze on board 7; missed a throw-in on board 19."
    None when the entrant made none (an empty session says nothing)."""
    if not is_available(answer) or not entrant:
        return None
    plays = entrant_plays(answer, entrant)
    if not plays:
        return None
    parts = []
    for i, k in enumerate(plays):
        name = _lower(k['name'])
        if k.get('missed'):
            what = f"missed {_article(name[len('missed '):])}"
        else:
            what = f"executed {_article(name)}"
        parts.append(f"{'you ' if i == 0 else ''}{what} on board {k['board']}")
    n = len(plays)
    return f"{n} key play{'' if n == 1 else 's'} this session: " + '; '.join(parts) + '.'


def field_line(answer: Optional[Dict[str, Any]]) -> Optional[str]:
    """For the whole field: how many tables have a key play."""
    if not is_available(answer):
        return None
    n = answer.get('tables_with_key_play') or 0
    if not n:
        return None
    return f"{n} table{'' if n == 1 else 's'} of this event had a key play."


def nice_card(card: Optional[str]) -> str:
    if not card or len(card) < 2:
        return card or ''
    return SYM.get(card[0], card[0]) + card[1:].replace('T', '10')


def cards_frame(table: Dict[str, Any]) -> pl.DataFrame:
    """The drill-down table: Trick, Seat, Card, Play, Reason; key plays starred."""
    rows = []
    for c in table.get('cards', []):
        card = nice_card(c['card'])
        if c['card'] != c.get('card_played'):
            card += f" (played {nice_card(c.get('card_played'))})"
        rows.append(dict(Trick=c['trick'], Seat=c['seat'], Card=card,
                         Play=('★ ' if c.get('key') else '') + c['play'], Reason=_sentence(c.get('text'))))
    return pl.DataFrame(rows, schema={'Trick': pl.Int64, 'Seat': pl.String, 'Card': pl.String, 'Play': pl.String,
                                      'Reason': pl.String})


def _sentence(text: Optional[str]) -> str:
    """The label's text as one sentence: capitalized, ending with a period."""
    text = (text or '').strip()
    if not text:
        return ''
    text = text[0].upper() + text[1:]
    return text if text.endswith(('.', '!', '?', ')')) else text + '.'


def demote_headings(markdown: str, levels: int = 2) -> str:
    """The explainer's '## Why ♦3?' as '#### Why ♦3?': its answer sits inside the report, under its headings."""
    return '\n'.join(('#' * levels + line) if line.startswith('#') else line for line in markdown.split('\n'))


# ---- Streamlit section ----

def render_section(tournament_id: str, entrant: Optional[str], df: Optional[pl.DataFrame],
                   answer: Optional[Dict[str, Any]], all_entrants_label: str) -> None:
    """Key plays: the filter "Boards with a key play", every table of the event (sortable; Key_Play column),
    and the drill-down of the chosen table. Nothing is drawn when the event has no labels."""
    import streamlit as st
    if not is_available(answer) or df is None or COLUMN not in df.columns:
        return
    # a fragment: a click in the section reruns the section only, not the whole report
    st.fragment(_section)(tournament_id, entrant, df, answer, all_entrants_label)


def _section(tournament_id: str, entrant: Optional[str], df: pl.DataFrame, answer: Dict[str, Any],
             all_entrants_label: str) -> None:
    import streamlit as st
    n = answer.get('tables_with_key_play') or 0
    with st.expander(f"Key plays: squeezes, endplays and coups at this event ({n} table{'' if n == 1 else 's'})",
                     expanded=False):
        st.caption("Squeezes, throw-ins and strip and endplays are proved double dummy on the real deal; coups and "
                   "dummy reversals are recognized on the layouts the player could see. A missed throw-in was "
                   "available but not played. Rarest play first; +1 means one more at that table.")
        mine = entrant and entrant != all_entrants_label
        c1, c2 = st.columns(2)
        only_key = c1.checkbox('Boards with a key play', value=True, key='brill_key_plays_filter')
        only_mine = c2.checkbox(f"Only {entrant}'s boards", value=False, key='brill_key_plays_mine',
                                disabled=not mine) if mine else False
        cols = [c for c in ('Board', 'Entrant', 'Contract', 'Declarer_Direction', 'Result', 'Score_NS', 'Pct_NS',
                            COLUMN) if c in df.columns]
        view = df.select(cols)
        if only_key:
            view = view.filter(pl.col(COLUMN).is_not_null())
        if only_mine:
            view = view.filter(pl.col('Entrant') == entrant)
        view = view.sort(['Board', 'Entrant'])
        if 'Pct_NS' in view.columns:
            view = view.with_columns((pl.col('Pct_NS').cast(pl.Float64) * 100).round(1))
        view = view.rename({'Declarer_Direction': 'Declarer', 'Score_NS': 'Score', 'Pct_NS': 'Pct', COLUMN: 'Key play'},
                           strict=False).with_columns(pl.col('Key play').fill_null(''))
        if view.is_empty():
            st.info('No table matches.')
            return
        st.caption('Click a row to see every labeled card of that table.')
        event = st.dataframe(view, hide_index=True, width='stretch', on_select='rerun', selection_mode='single-row',
                             key='brill_key_plays_grid', height=min(38 * (len(view) + 1), 420))
        picked = (event.selection.rows if event and getattr(event, 'selection', None) else []) or []
        if picked:
            row = view.row(picked[0], named=True)
        else:       # opens on a key play the entrant made, else the entrant's first key play, else the first row
            own = [k['board'] for k in entrant_plays(answer, entrant)] if mine else []
            first = view.filter((pl.col('Entrant') == entrant) & pl.col('Board').is_in(own)) if own else view.clear()
            if first.is_empty() and mine:
                first = view.filter((pl.col('Entrant') == entrant) & (pl.col('Key play') != ''))
            row = (first if not first.is_empty() else view).row(0, named=True)
        render_drill_down(tournament_id, int(row['Board']), row['Entrant'])


def render_drill_down(tournament_id: str, board: int, entrant: str) -> None:
    import streamlit as st
    answer = fetch_board(tournament_id, board, entrant)
    tables = (answer or {}).get('tables') or []
    if not tables:
        st.info(f'Board {board}, {entrant}: no labeled cards.')
        return
    t = tables[0]
    head = f"**Board {board}, {entrant}:** {t['contract']} by {SEAT_NAMES.get(t['declarer'], t['declarer'])}"
    if t.get('result_text'):
        head += f", {t['result_text']}"
    if t.get('key_play'):
        head += f". Key play: {'; '.join(k['cell'] for k in t['key_plays'])}"
    st.markdown(head)
    if t.get('key_play'):
        explain_feedback.flag(key=f'kp-{tournament_id}-{board}-{entrant}', kind='card', route='/play/key_plays',
                              params={'tournament': tournament_id, 'board': int(board), 'entrant': entrant, 'cards': 'true'},
                              shown={'title': '; '.join(k['cell'] for k in t['key_plays']),
                                     'version': answer.get('version')},
                              deal_ref={'event': tournament_id, 'board': int(board)}, label='Flag this key play')
    frame = cards_frame(t)
    if frame.is_empty():
        st.info('No labeled cards at this table.')
        return
    st.dataframe(frame, hide_index=True, width='stretch', key=f'brill_key_cards_{board}_{entrant}',
                 column_config={'Reason': st.column_config.TextColumn(width='large')})
    cards = t.get('cards', [])
    order = sorted(range(len(cards)), key=lambda i: (not cards[i].get('key'), cards[i]['k']))
    labels = {i: f"Trick {cards[i]['trick']}, {cards[i]['seat']} {nice_card(cards[i]['card'])}: {cards[i]['play']}"
              for i in order}
    i = st.selectbox('Card', options=order, format_func=labels.get, key=f'brill_key_card_{board}_{entrant}')
    b1, b2 = st.columns(2)
    # the answer stays on screen (and can be flagged) until another card or answer is asked for
    shown_key = f'brill_key_shown_{board}_{entrant}'
    if b1.button('Explain this card', key=f'brill_key_explain_{board}_{entrant}'):
        st.session_state[shown_key] = ('explain', i)
    if b2.button('Line of play', key=f'brill_key_line_{board}_{entrant}'):
        st.session_state[shown_key] = ('line', i)
    which, at = st.session_state.get(shown_key) or (None, None)
    if which and at == i:
        with st.spinner('Morty is playing the position...'):
            out = fetch_call(cards[i][which])
        if 'error' in out:
            st.warning(f"The card-play explainer could not answer: {out['error']}")
        else:
            st.caption("Morty's own analysis of this position: the card Morty would play and why"
                       if which == 'explain' else "Morty's line of play from this card, played out double dummy "
                                                  "on the layouts Morty sampled")
            md = out.get('markdown') or ''
            st.markdown(demote_headings(md))
            route, params = explain_feedback.route_params(cards[i][which]['url'])
            explain_feedback.flag(key=f'kc-{tournament_id}-{board}-{entrant}-{which}-{i}',
                                  kind='lead' if route.startswith('/lead') else 'card', route=route,
                                  params=params,
                                  shown={'title': md.split('\n', 1)[0].lstrip('# ')[:200],
                                         'digest': explain_feedback.digest(md),
                                         'card_played': str(cards[i]['card'])[:4], 'version': out.get('version')},
                                  deal_ref={'event': tournament_id, 'board': int(board)})
