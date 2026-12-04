"""Decision Lab: the router. Sets up the page, the look and the side chat, then runs whichever page is picked from
the top bar. Every number on every page is read from the agents' own outputs, never made up here.
Run from the repo root: streamlit run app/Overview.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.chat_ui import dock, side_guide  # noqa: E402
from lib.nav import PAGES  # noqa: E402
from lib.style import inject  # noqa: E402

st.set_page_config(page_title="Decision Lab", page_icon=":material/insights:", layout="wide")
inject()
pages = [st.Page(p["path"], title=p["short"], icon=p["icon"], default=(key == "home")) for key, p in PAGES.items()]
current = st.navigation(pages, position="top")
if current.title != PAGES["chat"]["short"]:
    dock()
else:   # the full chat page already is the chat, so the sidebar becomes a guide instead of an empty block
    side_guide()
current.run()
