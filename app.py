"""Streamlit host for the original C.A.V.A. interface. No secret is sent to the frontend."""
from pathlib import Path
import hmac
import logging
import streamlit as st
from streamlit.components.v1 import declare_component
from backend import train_request

st.set_page_config(page_title="C.A.V.A. Electronic Tongue AI Lab",
                   page_icon="🧪", layout="wide", initial_sidebar_state="collapsed")
def require_password():
    try:
        secret = st.secrets["APP_PASSWORD"]
        if not isinstance(secret,str) or not secret:raise ValueError()
    except Exception:
        st.title("C.A.V.A. Electronic Tongue AI Lab")
        st.error("Dostęp nie jest skonfigurowany. Administrator musi ustawić APP_PASSWORD w Settings → Secrets.")
        st.stop()
    # Do not keep plaintext passwords in widget state, nor send them to the component.
    # Comparing a digest of the server secret also invalidates a prior session after rotation.
    import hashlib
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
    if hmac.compare_digest(st.session_state.get("auth_digest",""), digest):
        return
    st.title("C.A.V.A. Electronic Tongue AI Lab")
    st.subheader("Wirtualne laboratorium badawcze")
    st.info("Wprowadź hasło przekazane przez prowadzącego.")
    def verify():
        entered=st.session_state.pop("cava_password","")
        if hmac.compare_digest(entered.encode("utf-8"), secret.encode("utf-8")):
            st.session_state["auth_digest"]=digest
            st.session_state.pop("auth_failed",None)
        else:
            st.session_state["auth_failed"]=True
    with st.form("login_form"):
        st.text_input("Hasło dostępu",type="password",key="cava_password")
        st.form_submit_button("Wejdź do laboratorium",on_click=verify)
    if st.session_state.get("auth_failed"):st.error("Nieprawidłowe hasło.")
    st.stop()

require_password()
# The original responsive interface is entirely contained inside one component.
# Zero Streamlit margins and no duplicate navigation; a viewport-height iframe has its own scroll.
st.markdown("""<style>
[data-testid="stAppViewContainer"] section[data-testid="stMain"] {overflow:hidden}
[data-testid="stHeader"] {display:none}
[data-testid="stToolbar"] {display:none}
[data-testid="stSidebar"] {display:none}
[data-testid="stMainBlockContainer"], .block-container {
  padding:0!important; margin:0!important; max-width:100%!important;
}
[data-testid="stVerticalBlock"] {gap:0!important}
iframe[title*="cava_lab"] {width:100%!important;height:100dvh!important;border:0!important;display:block}
</style>""",unsafe_allow_html=True)

lab=declare_component("cava_lab",path=str(Path(__file__).parent/"frontend"))
reply=st.session_state.get("cava_reply")
request=lab(reply=reply, key="cava_original_frontend", default=None)
if isinstance(request,dict) and isinstance(request.get("id"),str):
    rid=request["id"]
    if rid != st.session_state.get("cava_last_request"):
        # Set the ID before processing so dashboard reruns cannot train twice.
        st.session_state["cava_last_request"]=rid
        try:
            result=train_request(request)
            st.session_state["cava_reply"]={"id":rid,"result":result}
        except ValueError as exc:
            st.session_state["cava_reply"]={"id":rid,"error":str(exc)}
        except Exception:
            logging.exception("CAVA training error")
            st.session_state["cava_reply"]={"id":rid,"error":"Nie udało się wytrenować modelu. Zmniejsz liczbę próbek lub złożoność modelu i spróbuj ponownie."}
        st.rerun()
