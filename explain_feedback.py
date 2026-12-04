"""A "Flag this explanation" control for the postmortem apps (E5, feedback on explanations).

Under an explanation the app shows (a key-play label, a card explained, a line of play), a reader can mark it
helpful, unclear or wrong and say why. The record goes to the explain service's feedback store (morty-book
feedback.py; design in morty-book/audit/feedback-capture.md), the same store as the auction explorer's bar and
the MCP's, so one triage list sees them all.

    import explain_feedback
    explain_feedback.flag(key='kp-12-alice', kind='card', route='/play/key_plays',
                          params={'tournament': tid, 'board': 12, 'entrant': 'alice'},
                          shown={'title': 'Double squeeze (declarer, T11)', 'version': '...'})

Privacy: the record names the explanation, never the reader. No signed-in name, no account id, no address:
`who` is a random id kept for the browser session only. Free text is capped at 1,000 characters, and the store
removes email addresses and phone numbers before writing.
Abuse: at most 5 records a minute from one session here; the store adds 30 a minute per client and 2,000 a day.

  EXPLAIN_FEEDBACK_URL   where to post (default http://127.0.0.1:8537/feedback: the explain service in the same
                         container); empty = no control
  EXPLAIN_FEEDBACK_SOURCE  the app's name in the record (default brill-app)
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, Optional, Tuple

URL = os.environ.get('EXPLAIN_FEEDBACK_URL', 'http://127.0.0.1:8537/feedback').strip()
SOURCE = os.environ.get('EXPLAIN_FEEDBACK_SOURCE', 'brill-app').strip()
VERDICTS = {'Helpful': 'helpful', 'Unclear': 'unclear', 'Wrong': 'wrong'}
PLAY_TAGS = ['finesse', 'drop', 'hold-up', 'duck', 'entry', 'ruff', 'signal or count', 'squeeze', 'end-play or throw-in',
             'safety play', 'inference from the auction', 'inference from the play', 'other']
PER_MINUTE = 5
HEADERS = {'Content-Type': 'application/json', 'User-Agent': 'postmortem-feedback/1.0'}


def route_params(url: str) -> Tuple[str, Dict[str, str]]:
    """'/play/explain?hand=...&seat=S' -> ('/play/explain', {'hand': ..., 'seat': 'S'}): the route and parameters
    a card's explain or line-of-play link calls, so triage can ask again."""
    u = urllib.parse.urlparse(url)
    return u.path or '/', {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}


def digest(text: str) -> str:
    return hashlib.sha1((text or '').encode('utf-8')).hexdigest()[:12]


def record(kind: str, verdict: str, route: str, params: Dict[str, Any], shown: Dict[str, Any], who: str,
           statement: Optional[str] = None, reason: Optional[str] = None, tags=None,
           deal_ref: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The record the store accepts (feedback.validate), without empty fields."""
    rec = {'kind': kind, 'verdict': verdict, 'source': SOURCE, 'route': route, 'params': params,
           'shown': {k: (str(v)[:200] if v is not None else None) for k, v in (shown or {}).items()},
           'statement': statement, 'reason': reason, 'tags': list(tags) if tags else None, 'deal_ref': deal_ref,
           'who': who}
    return {k: v for k, v in rec.items() if v not in (None, [], '', {})}


def send(rec: Dict[str, Any], url: str = URL, timeout: float = 15.0) -> Tuple[int, Dict[str, Any]]:
    req = urllib.request.Request(url, data=json.dumps(rec).encode('utf-8'), method='POST', headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode('utf-8'))
        except Exception:  # noqa: BLE001
            return e.code, {'error': str(e)}
    except Exception as e:  # noqa: BLE001   the store is down: say so, the app goes on
        return 0, {'error': f'the feedback store could not be reached ({type(e).__name__})'}


# ---- Streamlit ----

def _who(st) -> str:
    if 'explain_feedback_who' not in st.session_state:
        st.session_state['explain_feedback_who'] = uuid.uuid4().hex[:12]
    return st.session_state['explain_feedback_who']


def _too_many(st) -> bool:
    now = time.time()
    sent = [t for t in st.session_state.get('explain_feedback_times', []) if now - t < 60]
    st.session_state['explain_feedback_times'] = sent
    return len(sent) >= PER_MINUTE


def flag(key: str, kind: str, route: str, params: Dict[str, Any], shown: Dict[str, Any],
         deal_ref: Optional[Dict[str, Any]] = None, label: str = 'Flag this explanation') -> None:
    """A small popover under an explanation. key: unique per explanation on the page."""
    if not URL:
        return
    import streamlit as st
    done = st.session_state.setdefault('explain_feedback_done', {})
    with st.popover(label if key not in done else f'{label} (sent)'):
        verdict = st.radio('Your view', list(VERDICTS), horizontal=True, index=None, key=f'fbv_{key}')
        statement = reason = None
        tags = []
        if verdict in ('Wrong', 'Unclear'):
            if verdict == 'Wrong':
                statement = st.text_input('Which statement is wrong?', max_chars=500, key=f'fbs_{key}').strip() or None
            reason = st.text_area('Why? (optional, at most 1,000 characters)', max_chars=1000,
                                  key=f'fbr_{key}').strip() or None
            if kind in ('card', 'lead'):
                tags = st.multiselect('What it is about (optional)', PLAY_TAGS, key=f'fbt_{key}')
        st.caption('Your note goes to the people improving Morty. Nothing identifies you: no name, account, '
                   'email or address is kept. Please leave personal details out of the text.')
        if not st.button('Send', key=f'fbb_{key}', disabled=verdict is None):
            return
        if _too_many(st):
            st.warning('That is a lot of notes in a minute; please wait a moment.')
            return
        if verdict == 'Wrong' and not (statement or reason):
            st.warning('Say which statement is wrong, or why.')
            return
        rec = record(kind, VERDICTS[verdict], route, params, shown, _who(st), statement, reason, tags, deal_ref)
        status, answer = send(rec)
        if status == 200:
            st.session_state.setdefault('explain_feedback_times', []).append(time.time())
            done[key] = answer.get('id')
            st.success(f"Thank you. Recorded as {answer.get('id')}.")
        elif status == 429:
            st.warning('The feedback store is busy; please try again later.')
        else:
            st.error(f"Not recorded: {answer.get('error', status)}")
