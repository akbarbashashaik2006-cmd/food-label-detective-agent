"""
Food Label Detective — Streamlit web app.

A warm, food-themed "case file" interface over the analysis agent:
- Customer login / registration (salted password hashes, optional email reports)
- Barcode lookup, product search, and label photo / camera scanning
  (OpenCV barcode reader + EasyOCR or the free OCR.space API)
- Verdict stamp, Nutri-Score & NOVA strips, nutrition-facts panel with
  traffic lights, claim lie-detector, diet-profile check, ingredient highlights
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.additives import RISK_LABEL as ADDITIVE_RISK_LABEL
from src.alternatives import find_swaps
from src.health_score import band
from src.llm_reasoner import OLLAMA_AVAILABLE
from src.report import build_report_html
from src.mailer import (
    email_is_configured,
    send_in_background,
    send_login_notification,
    send_welcome_registration_email,
)
from src.main import FoodLabelAgent
from src.models import DietType, PipelineResult, UserProfile
from src.ocr_reader import OCRReader
from src.utils import parse_ingredients_text

st.set_page_config(
    page_title="Food Label Detective · What's really in your food?",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, tucked away on phones
)

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
BANNER_PATH = ASSETS_DIR / "banner.png"
PRODUCT_IMAGES_DIR = PROJECT_ROOT / "data" / "product_images"

ss = st.session_state


# ─────────────────────────────────────────────
#  Small helpers
# ─────────────────────────────────────────────

def esc(value) -> str:
    """HTML-escape any value coming from data sources or users."""
    return html.escape(str(value if value is not None else ""), quote=True)


def H(markup: str, target=st) -> None:
    """Render an HTML snippet (lines trimmed so Markdown never sees code blocks)."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    target.markdown(cleaned, unsafe_allow_html=True)


def fmt_num(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".") if value % 1 else f"{int(value)}"


_PATTERN_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200' viewBox='0 0 200 200'>"
    "<g fill='none' stroke='#2A1E17' stroke-opacity='0.045' stroke-width='2' stroke-linecap='round'>"
    "<circle cx='34' cy='34' r='16'/><path d='M34 18v32M18 34h32M23 23l22 22M45 23L23 45'/>"
    "<path d='M128 46c18-16 40-8 46 10-18 12-40 8-46-10z'/><path d='M128 46c16 2 32 6 46 10'/>"
    "<path d='M62 132c0-13 10-22 22-22s22 9 22 22-11 30-22 30-22-17-22-30z'/><path d='M84 110v-9'/>"
    "<path d='M150 150l14-24 14 24z'/><circle cx='164' cy='142' r='2'/>"
    "<circle cx='22' cy='170' r='3'/><circle cx='186' cy='98' r='3'/></g></svg>"
)
PATTERN_URL = f'url("data:image/svg+xml,{quote(_PATTERN_SVG)}")'
PLACEHOLDER_URL = "data:image/svg+xml," + quote(
    "<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120'>"
    "<text x='60' y='78' font-size='60' text-anchor='middle'>🍽️</text></svg>"
)

BRAND_MARK = """
<svg width="46" height="46" viewBox="0 0 64 64" aria-hidden="true">
<rect x="2" y="2" width="60" height="60" rx="17" fill="#F2B33D" stroke="#2A1E17" stroke-width="3"/>
<circle cx="28" cy="28" r="13.5" fill="#FFF8EE" stroke="#2A1E17" stroke-width="4"/>
<path d="M38 38l11.5 11.5" stroke="#2A1E17" stroke-width="6.5" stroke-linecap="round"/>
<path d="M21.5 32c.8-7.5 6.2-11 12.5-11-.8 7.5-5.4 11.6-12.5 11z" fill="#2F7A4F"/>
<circle cx="24.5" cy="23.5" r="2.6" fill="#E5482F"/>
</svg>
"""


def brand(size_class: str = "") -> str:
    return f'<div class="brand {size_class}">{BRAND_MARK}<span>Food Label <em>Detective</em></span></div>'


@st.cache_data(show_spinner=False)
def load_css(mtime: float = 0.0) -> str:  # mtime busts the cache when the file changes
    css = (APP_DIR / "styles.css").read_text(encoding="utf-8")
    return css.replace("__PATTERN__", PATTERN_URL)


@st.cache_data(show_spinner=False)
def image_data_uri(path_str: str, max_px: int = 820, quality: int = 80) -> str:
    """Downscale a local image to a small JPEG data URI (keeps pages light)."""
    from PIL import Image

    path = Path(path_str)
    if not path.is_file():
        return ""
    try:
        img = Image.open(path)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
        img.thumbnail((max_px, max_px))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return ""


def product_image_src(barcode: str, remote_url: str | None) -> str:
    digits = "".join(ch for ch in str(barcode or "") if ch.isdigit())
    if digits:
        for ext in ("png", "jpg", "jpeg", "webp"):
            local = PRODUCT_IMAGES_DIR / f"{digits}.{ext}"
            if local.is_file():
                uri = image_data_uri(str(local), 420, 82)
                if uri:
                    return uri
    url = str(remote_url or "").strip()
    return url if url.startswith("http") else ""


def css_url(src: str) -> str:
    return src.replace("'", "%27").replace("(", "%28").replace(")", "%29").replace('"', "%22")


@st.cache_resource(show_spinner=False)
def get_agent() -> FoodLabelAgent:
    return FoodLabelAgent()


@st.cache_resource(show_spinner=False)
def get_ocr() -> OCRReader:
    return OCRReader()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_swaps(barcode: str, name: str, score: int | None, _product) -> dict:
    """Healthier swaps for a product (keyed on barcode/name/score; the product itself isn't hashed)."""
    try:
        return find_swaps(_product, score)
    except Exception:  # noqa: BLE001 - swaps are a bonus, never break the case file
        return {"category": None, "swaps": [], "searched": False}


@st.cache_data(ttl=30, show_spinner=False)
def ollama_online() -> bool:
    if not OLLAMA_AVAILABLE:
        return False
    try:
        import requests

        return requests.get("http://127.0.0.1:11434/api/tags", timeout=0.6).ok
    except Exception:  # noqa: BLE001
        return False


H(f"<style>{load_css((APP_DIR / 'styles.css').stat().st_mtime)}</style>")

agent = get_agent()
pref_store = agent.preferences


# ─────────────────────────────────────────────
#  Content
# ─────────────────────────────────────────────

FUN_FACTS = [
    "🍫 Nutella: <b>56.3 g sugar</b> per 100 g. More than half the jar",
    "🍜 Maggi Masala: <b>3.2 g salt</b> per 100 g, over twice the 1.5 g 'high salt' line",
    "🥤 Coca-Cola: <b>10.6 g sugar</b> per 100 ml, about 2.5 teaspoons",
    "🥔 Aloo Bhujia: <b>33 g fat</b> per 100 g",
    "🍫 'Sugar-free' on the pack? Our <b>lie-detector</b> checks it against the real sugar number",
    "🌴 Palm oil often hides as <b>'edible vegetable oil (palmolein)'</b>",
    "🧪 <b>E200–E299</b> are preservatives, even on 'no preservatives' packs",
    "🥛 Amul Taaza toned milk: <b>NOVA 1</b>, minimally processed",
    "🍪 Parle-G Gold: <b>27 g sugar</b> per 100 g",
]

SPINNER_LINES = [
    "🔎 Dusting the label for fingerprints…",
    "🧂 Weighing the salt…",
    "🍬 Counting the hidden sugars…",
    "🕵️ Interrogating the ingredient list…",
    "📦 Cross-examining the marketing claims…",
]

DEMO_SUSPECTS = [
    ("🍫", "Nutella", "3017620422003"),
    ("🍜", "Maggi", "8901058858280"),
    ("🍪", "Parle-G", "8901764010280"),
    ("🥤", "Coca-Cola", "5449000000996"),
    ("🥛", "Amul Milk", "8901030793851"),
    ("🥭", "Paper Boat", "8906002480654"),
]

DIET_EMOJI = {
    "none": "🍽️", "vegetarian": "🥦", "vegan": "🌱",
    "pescatarian": "🐟", "keto": "🥑", "diabetic_friendly": "🍎",
}

FLAG_META = {
    "high_sugar": ("🍬", "High sugar", "bad"),
    "sugary_drink": ("🥤", "Sugary drink", "bad"),
    "high_fat": ("🧈", "High fat", "bad"),
    "high_saturated_fat": ("🥓", "High saturated fat", "bad"),
    "high_sodium": ("🧂", "High salt", "bad"),
    "ultra_processed": ("🏭", "Ultra-processed", "bad"),
    "processed": ("⚙️", "Processed", "warn"),
    "contains_preservatives": ("🧪", "Preservatives", "warn"),
    "contains_palm_oil": ("🌴", "Palm oil", "warn"),
    "not_vegan": ("🐄", "Not vegan", "warn"),
    "incomplete_data": ("🧩", "Incomplete data", "warn"),
    "missing_ingredients": ("📄", "No ingredient list", "warn"),
    "missing_nutrition": ("📊", "No nutrition data", "warn"),
    "analysis_error": ("🛠️", "Analysis error", "warn"),
}

NUTRISCORE_COLORS = {"a": "#038141", "b": "#85BB2F", "c": "#E8B400", "d": "#EE8100", "e": "#E63E11"}
NUTRISCORE_TEXT = {
    "a": "Excellent nutritional quality", "b": "Good nutritional quality",
    "c": "Average nutritional quality", "d": "Poor nutritional quality",
    "e": "Bad nutritional quality",
}
NOVA_COLORS = {1: "#2F7A4F", 2: "#8DB33A", 3: "#E0A21F", 4: "#E5482F"}
NOVA_TEXT = {
    1: "Unprocessed or minimally processed", 2: "Processed culinary ingredient",
    3: "Processed food", 4: "Ultra-processed food",
}

VERDICT = {
    "low": ("Cleared", "Low risk", "Looks like an honest product. Enjoy it as part of a balanced diet."),
    "medium": ("Caution", "Medium risk", "A few suspicious details. Fine now and then; watch the portion size."),
    "high": ("Busted", "High risk", "Multiple red flags on this label. Treat it as an occasional indulgence."),
    "unknown": ("Inconclusive", "Not enough evidence", "We couldn't gather enough evidence to close this case."),
}

SOURCE_LABEL = {
    "openfoodfacts": "🌍 Open Food Facts",
    "local_csv": "📒 Local catalog",
    "ocr": "📸 Label photo / manual",
}

# (key, label, unit, is_sub_row, thresholds or "good"/None, bar max)
NUTRIENT_ROWS = [
    ("energy_kcal_100g", "Energy", " kcal", False, None, 900),
    ("fat_100g", "Fat", " g", False, (3.0, 17.5), 40),
    ("saturated_fat_100g", "of which saturates", " g", True, (1.5, 5.0), 20),
    ("carbohydrates_100g", "Carbohydrate", " g", False, None, 100),
    ("sugar_100g", "of which sugars", " g", True, (5.0, 22.5), 60),
    ("fiber_100g", "Fibre", " g", False, "good", 15),
    ("protein_100g", "Protein", " g", False, "good", 40),
    ("salt_100g", "Salt", " g", False, (0.3, 1.5), 4),
]
LEVEL_COLORS = {"low": "#2F7A4F", "medium": "#F2B33D", "high": "#E5482F", "neutral": "#A8957F", "good": "#2F7A4F"}

_BAD_ING = re.compile(
    r"palm|sugar|syrup|glucose|fructose|dextrose|maltodextrin|invert|\be\s?\d{3}|\bins\s?\d{3}|"
    r"msg|monosodium|flavou?r enhancer|hydrogenated|artificial|colou?r|preservative|benzoate|"
    r"sorbate|nitrite|aspartame|sucralose|acesulfame|saccharin|vanillin",
    re.IGNORECASE,
)
_ALLERGEN_ING = re.compile(
    r"(?<!coconut )(?<!almond )(?<!oat )(?<!soy )milk|whey|casein|lactose|(?<!cocoa )(?<!peanut )butter|"
    r"cheese|(?<!coconut )cream|paneer|ghee|wheat|gluten|barley|\brye\b|\boats?\b|"
    r"\bsoy|soya|peanut|hazelnut|almond|cashew|pistachio|walnut|\bnuts?\b|"
    r"\beggs?\b|sesame|mustard|\bfish\b|shellfish|prawn|shrimp",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────
#  Session state
# ─────────────────────────────────────────────

for key, default in {
    "authenticated": False,
    "user_email": "",
    "user_name": "",
    "case": None,
}.items():
    if key not in ss:
        ss[key] = default


def diet_label(diet: str) -> str:
    return "No specific diet" if diet in ("", "none") else f"{diet.replace('_', ' ')} diet"


def diet_option(diet: str) -> str:
    label = 'No specific diet' if diet == 'none' else diet.replace('_', ' ').title()
    return f"{DIET_EMOJI.get(diet, '🍽️')} {label}"


def greeting() -> str:
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def ticker_html() -> str:
    items = "".join(f"<span>{fact}</span>" for fact in FUN_FACTS)
    return f'<div class="ticker"><div class="ticker-track">{items}{items}</div></div>'


# ─────────────────────────────────────────────
#  LOGIN / REGISTER
# ─────────────────────────────────────────────

def render_auth_page() -> None:
    banner = image_data_uri(str(BANNER_PATH))
    left, right = st.columns([1.2, 1], gap="large")

    with left:
        polaroid = (
            f'<figure class="polaroid"><img src="{banner}" alt="Fresh food on a kitchen counter"/>'
            f'<figcaption>Exhibit A: your pantry</figcaption>'
            f'<div class="stamp stamp-float high">Inspected</div></figure>'
            if banner else ""
        )
        H(f"""
        <div class="auth-hero">
          {brand()}
          <div class="kicker">🔎 Case file · open 24/7</div>
          <h1 class="display">Every label has a <span class="hl">secret</span>.<br/>We read the fine print.</h1>
          <p class="lede">Scan a barcode or snap a photo of any packaged food. The detective checks sugar,
          salt, sneaky additives and allergens, puts every promise on the pack through a lie-detector,
          and tells you whether it suits your family's diet.</p>
          <div>
            <span class="chip">📷 Barcode &amp; photo scan</span>
            <span class="chip bad">🚨 Claim lie-detector</span>
            <span class="chip warn">⚠️ Allergen alerts</span>
            <span class="chip good">👨‍👩‍👧 Family diet profiles</span>
          </div>
          <div class="evidence">
            <div class="art" style="padding:0.4rem 1rem 0.4rem 0.2rem;">
              <span class="sticker s1">🍅</span><span class="sticker s4">🥑</span>
              {polaroid}
            </div>
            <div class="sticky">"Let food be thy medicine and medicine be thy food."<small>— Hippocrates</small></div>
          </div>
        </div>
        """)

    with right:
        H('<div style="height:0.6rem"></div>')
        login_tab, register_tab = st.tabs(["🔐 Sign in", "✨ Create account"])

        with login_tab:
            with st.form("login_form"):
                H('<h3 style="margin:0 0 .2rem 0">Welcome back, detective</h3>'
                  '<p class="muted" style="margin:0 0 .6rem 0">Sign in to open your case files.</p>')
                email = st.text_input("Email address", placeholder="you@example.com")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in →", type="primary", width="stretch")
            if submitted:
                if not email or not password:
                    st.error("Please enter both email and password.")
                else:
                    ok, user, msg = pref_store.authenticate_user(email, password)
                    if not ok:
                        st.error(msg)
                    else:
                        ss.authenticated = True
                        ss.user_email = user["email"]
                        ss.user_name = user["name"]
                        if email_is_configured():
                            send_in_background(
                                send_login_notification,
                                ss.user_email,
                                ss.user_name,
                                sender_email=user.get("smtp_email") or None,
                                sender_password=user.get("smtp_pass") or None,
                                recent_scans=pref_store.get_user_scans(ss.user_email, limit=5),
                                diet_type=user.get("diet_type", "custom"),
                            )
                            st.toast("Your health report is on its way to your inbox.", icon="📬")
                        st.rerun()

        with register_tab:
            with st.form("register_form"):
                H('<h3 style="margin:0 0 .2rem 0">Join the agency</h3>'
                  '<p class="muted" style="margin:0 0 .6rem 0">Free forever. Takes 20 seconds.</p>')
                name = st.text_input("Full name", placeholder="Your name")
                r_email = st.text_input("Email address ", placeholder="you@example.com")
                r_pass = st.text_input("Password (min. 6 characters)", type="password")
                diet = st.selectbox(
                    "Primary diet",
                    [d.value for d in DietType],
                    format_func=diet_option,
                )
                allergens = st.multiselect(
                    "Allergies / intolerances",
                    ["milk", "peanuts", "tree nuts", "wheat", "gluten", "soy", "eggs", "fish", "sesame"],
                )
                reg_submitted = st.form_submit_button("Create my account →", type="primary", width="stretch")
            if reg_submitted:
                if not name or not r_email or not r_pass:
                    st.error("Please fill in name, email and password.")
                else:
                    ok, msg = pref_store.register_user(name, r_email, r_pass, diet, allergens)
                    if not ok:
                        st.error(msg)
                    else:
                        ss.authenticated = True
                        ss.user_email = r_email.strip().lower()
                        ss.user_name = name.strip()
                        if email_is_configured():
                            send_in_background(send_welcome_registration_email, ss.user_email, ss.user_name, diet)
                            st.toast("Welcome email on its way!", icon="📬")
                        st.rerun()

    H(ticker_html())
    H("""
    <div class="steps">
      <div class="step"><div class="n">1</div><h4>Bring the evidence</h4>
        <p>Type a barcode, search by name, or snap the barcode / ingredient panel with your camera.</p></div>
      <div class="step"><div class="n">2</div><h4>The detective investigates</h4>
        <p>Open Food Facts data, sugar &amp; salt thresholds, additive checks and a claim lie-detector run in seconds.</p></div>
      <div class="step"><div class="n">3</div><h4>Get the verdict</h4>
        <p>A clear low / medium / high stamp, what to watch for, and whether it fits each family member's diet.</p></div>
    </div>
    """)


if not ss.authenticated:
    render_auth_page()
    st.stop()


# ─────────────────────────────────────────────
#  AUTHENTICATED APP
# ─────────────────────────────────────────────

ocr = get_ocr()
email = ss.user_email


def queue_case(**inputs) -> None:
    ss.pending_case = inputs


def queue_demo(code: str) -> None:
    ss.barcode_input = code
    ss.pending_case = {"barcode": code}


def run_case(
    barcode: str = "", name: str = "", ingredients: str = "",
    use_llm: bool | None = None, record: bool = True,
) -> None:
    profile_id = ss.get("profile_id")
    if use_llm is None:
        use_llm = bool(ss.get("ai_auto", False))
    message = (
        "🧠 The AI detective is reading the label… (local model, this can take a minute)"
        if use_llm else random.choice(SPINNER_LINES)
    )
    with st.spinner(message, show_time=use_llm):
        result = agent.analyze(
            barcode=barcode, name=name, ingredients_text=ingredients,
            profile_id=profile_id, use_llm=use_llm,
        )
    ss.case = {
        "result": result,
        "inputs": {"barcode": barcode, "name": name, "ingredients": ingredients},
        "profile_id": profile_id,
        "time": datetime.now().strftime("%d %b %Y · %H:%M"),
    }
    if result.product and record:
        risk = result.analysis.risk_level if result.analysis else "unknown"
        pref_store.save_scan(
            email, result.product.name, risk, result.product.barcode,
            health_score=result.health.score if result.health else None,
            flags=result.analysis.flags if result.analysis else [],
        )


def sign_out() -> None:
    for key in list(ss.keys()):
        del ss[key]


# ── Sidebar ─────────────────────────────────

with st.sidebar:
    H(brand("brand-sm"))
    first = (ss.user_name or "Detective").split()[0]
    H(f"""
    <div class="badge"><div class="av">{esc(first[:1].upper())}</div>
    <div><b>Detective {esc(first.title())}</b><small>{esc(email)}</small></div></div>
    """)
    st.button("Sign out", on_click=sign_out, width="stretch")

    H("<h3>👨‍👩‍👧 Who's eating?</h3>")
    if "_select_profile" in ss:
        ss.profile_id = ss.pop("_select_profile")
    profiles = pref_store.get_profiles_for_user(email)
    by_id = {p.id: p for p in profiles}
    default_id = pref_store.get_default_profile().id
    if ss.get("profile_id") not in by_id:
        ss.profile_id = profiles[0].id if profiles else None
    st.selectbox(
        "Active diet profile",
        options=list(by_id.keys()),
        key="profile_id",
        format_func=lambda pid: f"{DIET_EMOJI.get(by_id[pid].diet_type, '🍽️')} {by_id[pid].name}",
        label_visibility="collapsed",
    )
    active = by_id.get(ss.profile_id)
    if active:
        allergen_chips = "".join(
            f'<span class="chip warn">⚠️ {esc(a)}</span>' for a in active.allergens
        ) or '<span class="chip good">No allergies set</span>'
        avoid = ", ".join(active.avoid_ingredients) or "nothing"
        limits = []
        if active.sugar_limit_g is not None:
            limits.append(f"🍬 sugar ≤ {fmt_num(active.sugar_limit_g)} g")
        if active.salt_limit_g is not None:
            limits.append(f"🧂 salt ≤ {fmt_num(active.salt_limit_g)} g")
        H(f"""
        <div class="pcard">
          <div class="top"><span class="e">{DIET_EMOJI.get(active.diet_type, '🍽️')}</span>
          <div><b>{esc(active.name)}</b><small>{esc(diet_label(active.diet_type))}</small></div></div>
          {allergen_chips}
          <div class="lim">{' · '.join(limits) + ' per 100 g' if limits else 'No sugar / salt limits'}</div>
          <div class="lim">🚫 Avoids: {esc(avoid)}</div>
        </div>
        """)
        if active.id != default_id and st.button("🗑️ Delete this profile", width="stretch"):
            pref_store.delete_user_profile(active.id, email)
            ss._select_profile = default_id
            st.rerun()

    with st.expander("➕ Add a family member"):
        with st.form("new_profile", clear_on_submit=True, border=False):
            p_name = st.text_input("Name", placeholder="e.g. Grandma, Aarav")
            p_diet = st.selectbox(
                "Diet", [d.value for d in DietType],
                format_func=diet_option,
            )
            p_allergens = st.multiselect(
                "Allergies",
                ["milk", "peanuts", "tree nuts", "wheat", "gluten", "soy", "eggs", "fish", "shellfish", "mustard", "sesame"],
            )
            c1, c2 = st.columns(2)
            p_sugar = c1.number_input("Max sugar g/100g", 0.0, 100.0, 10.0, step=0.5)
            p_salt = c2.number_input("Max salt g/100g", 0.0, 50.0, 1.5, step=0.1)
            p_avoid = st.text_input("Avoid ingredients", value="palm oil, msg")
            if st.form_submit_button("Save profile", type="primary", width="stretch"):
                if not p_name.strip():
                    st.error("Give the profile a name.")
                else:
                    new_id = pref_store.add_profile(
                        UserProfile(
                            name=p_name.strip(),
                            diet_type=p_diet,
                            allergens=p_allergens,
                            sugar_limit_g=p_sugar or None,
                            salt_limit_g=p_salt or None,
                            avoid_ingredients=[i.strip().lower() for i in p_avoid.split(",") if i.strip()],
                        ),
                        owner_email=email,
                    )
                    ss._select_profile = new_id
                    st.rerun()

    engines = OCRReader.engine_status()
    ai_models = agent.reasoner.models_to_try() if ollama_online() else []
    if ai_models:
        ai_status = f'<span class="on">{esc(ai_models[0])}</span> via Ollama'
    elif ollama_online():
        ai_status = '<span class="off">rule engine</span> (Ollama has no model: <code>ollama pull llama3.2:3b</code>)'
    else:
        ai_status = '<span class="off">rule engine</span> (start Ollama for AI notes)'
    if ai_models:
        st.toggle(
            "🧠 Always ask the AI detective",
            key="ai_auto",
            help="Adds written notes from your local Ollama model to every case. "
                 "Slower: the rule engine answers instantly, the AI can take a minute.",
        )
    H(f"""
    <h3>🧰 Detective toolkit</h3>
    <div class="engine">
      🧠 AI reasoning: {ai_status}<br/>
      🌍 Product data: <span class="on">Open Food Facts</span><br/>
      📷 Barcode reader: {'<span class="on">OpenCV</span>' if engines['barcode'] else '<span class="off">not installed</span>'}<br/>
      🔤 Label OCR: {'<span class="on">EasyOCR</span>' if engines['easyocr'] else '<span class="on">OCR.space</span> (free cloud)'}
    </div>
    """)


# ── Hero ────────────────────────────────────

scans = pref_store.get_user_scans(email, limit=500)
n_cases = len(scans)
n_busts = sum(1 for s in scans if s.get("risk_level") == "high")
n_clear = sum(1 for s in scans if s.get("risk_level") == "low")
scored = [s["health_score"] for s in scans if s.get("health_score") is not None]
avg_score = round(sum(scored) / len(scored)) if scored else None
banner = image_data_uri(str(BANNER_PATH))
hero_art = (
    f"""<div class="art"><span class="sticker s1">🍋</span><span class="sticker s2">🌶️</span>
    <span class="sticker s3">🧀</span><span class="sticker s5">🥕</span>
    <figure class="polaroid"><img src="{banner}" alt="Fresh food on a kitchen counter"/>
    <figcaption>Today's line-up of suspects</figcaption></figure></div>"""
    if banner else ""
)
H(f"""
<div class="hero">
  <div>
    <div class="kicker" style="color:#2A1E17">🕵️ Case board · {datetime.now().strftime('%A, %d %B')}</div>
    <h1>{greeting()}, <span class="hl-white">{esc(first.title())}</span>.<br/>What's on the table today?</h1>
    <p class="lede">Scan a barcode, search a product, or snap the label. We'll check the sugar, salt,
    sneaky additives, and every promise printed on the pack.</p>
    <div class="stats">
      <div class="stat"><b>{n_cases}</b><span>Cases opened</span></div>
      <div class="stat"><b>{n_busts}</b><span>High-risk busts</span></div>
      <div class="stat"><b>{n_clear}</b><span>Cleared foods</span></div>
      <div class="stat"><b>{avg_score if avg_score is not None else '–'}</b><span>Avg health score</span></div>
    </div>
  </div>
  {hero_art}
</div>
""")


# ── Evidence input tabs ─────────────────────

def score_pill(score: int | None) -> str:
    label, color = band(score)
    if score is None:
        return '<span class="score-pill na">–</span>'
    return f'<span class="score-pill" style="--c:{color}" title="{label}">{score}</span>'


def analyze_text_input(text: str) -> PipelineResult:
    text = text.strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits and len(digits) >= 6 and len(digits) == len(text.replace(" ", "")):
        return agent.analyze(barcode=digits, profile_id=ss.get("profile_id"), use_llm=False)
    return agent.analyze(name=text, profile_id=ss.get("profile_id"), use_llm=False)


# (key, label, unit, better: "low" | "high")
COMPARE_ROWS = [
    ("energy_kcal_100g", "Energy", " kcal", "low"),
    ("sugar_100g", "Sugars", " g", "low"),
    ("fat_100g", "Fat", " g", "low"),
    ("saturated_fat_100g", "Saturated fat", " g", "low"),
    ("salt_100g", "Salt", " g", "low"),
    ("fiber_100g", "Fibre", " g", "high"),
    ("protein_100g", "Protein", " g", "high"),
]


def _cmp_cells(a, b, better: str, fmt=lambda v: str(v)) -> tuple[str, str]:
    """Two table cells with the better value marked."""
    def cell(v, win):
        if v is None:
            return '<td class="na">–</td>'
        return f'<td class="{"win" if win else ""}">{"✓ " if win else ""}{fmt(v)}</td>'
    if a is None or b is None or round(float(a), 1) == round(float(b), 1):
        return cell(a, False), cell(b, False)  # equal as displayed: no winner
    a_wins = (a < b) if better == "low" else (a > b)
    return cell(a, a_wins), cell(b, not a_wins)


def render_compare(res_a: PipelineResult, res_b: PipelineResult) -> None:
    missing = [r for r in (res_a, res_b) if r.product is None]
    if missing:
        st.warning("Couldn't find one of the products. Try its barcode digits or a shorter name.")
        return
    pa, pb = res_a.product, res_b.product
    sa = res_a.health.score if res_a.health else None
    sb = res_b.health.score if res_b.health else None

    def head(res, other_score):
        p, s = res.product, (res.health.score if res.health else None)
        img = product_image_src(p.barcode, p.image_url) or PLACEHOLDER_URL
        label, color = band(s)
        crown = '<div class="crown">🏆 Healthier pick</div>' if s is not None and other_score is not None and s > other_score else ""
        return (f'<div class="cmp-head">{crown}<img src="{esc(img)}" alt=""/>'
                f'<div><b>{esc(p.name)}</b><small>{esc(p.brand)}</small>'
                f'<div class="big-score" style="--c:{color}">{s if s is not None else "–"}<span>/100 · {esc(label)}</span></div>'
                f'</div></div>')

    rows = []
    rows.append("<tr><th>Health score</th>" + "".join(_cmp_cells(sa, sb, "high")) + "</tr>")
    grade_rank = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
    ga, gb = grade_rank.get(pa.nutriscore or ""), grade_rank.get(pb.nutriscore or "")
    rows.append("<tr><th>Nutri-Score</th>" + "".join(
        _cmp_cells(ga, gb, "low", lambda v: "ABCDE"[v - 1])) + "</tr>")
    rows.append("<tr><th>Processing (NOVA)</th>" + "".join(
        _cmp_cells(pa.nova_group, pb.nova_group, "low")) + "</tr>")
    for key, label, unit, better in COMPARE_ROWS:
        va, vb = pa.nutriments.get(key), pb.nutriments.get(key)
        if va is None and vb is None:
            continue
        rows.append(f"<tr><th>{label} <small>per 100 g/ml</small></th>" + "".join(
            _cmp_cells(va, vb, better, lambda v, u=unit: f"{fmt_num(float(v))}{u}")) + "</tr>")
    adds_a = res_a.health.additives if res_a.health else []
    adds_b = res_b.health.additives if res_b.health else []
    risky_a = sum(1 for x in adds_a if x["risk"] in ("high", "moderate"))
    risky_b = sum(1 for x in adds_b if x["risk"] in ("high", "moderate"))
    rows.append("<tr><th>Additives of concern</th>" + "".join(_cmp_cells(risky_a, risky_b, "low")) + "</tr>")
    rows.append("<tr><th>Allergens</th>"
                f"<td>{esc(', '.join(pa.allergens) or 'none declared')}</td>"
                f"<td>{esc(', '.join(pb.allergens) or 'none declared')}</td></tr>")

    if sa is not None and sb is not None and sa != sb:
        winner, loser, gap = (pa, pb, sa - sb) if sa > sb else (pb, pa, sb - sa)
        verdict = (f"<b>{esc(winner.name)}</b> wins by <b>{gap} points</b>. "
                   f"Pick it over {esc(loser.name)} when you can.")
    else:
        verdict = "It's a close call: compare the rows below and go with what matters most to you."

    H(f"""
    <div class="card cmp">
      <div class="cmp-heads">{head(res_a, sb)}<div class="vs">VS</div>{head(res_b, sa)}</div>
      <div class="cmp-verdict">⚖️ {verdict}</div>
      <table class="cmp-table"><thead><tr><th></th><th>{esc(pa.name)}</th><th>{esc(pb.name)}</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
    </div>
    """)


PLOT_FONT = dict(family="DM Sans, sans-serif", color="#2A1E17", size=13)


def style_fig(fig, height: int = 300):
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, showlegend=False,
        hoverlabel=dict(bgcolor="#FFFDF8", bordercolor="#2A1E17", font=PLOT_FONT),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D9CBB4", tickfont=dict(color="#6B5A4B"))
    fig.update_yaxes(gridcolor="#EFE5D3", zeroline=False, linecolor="#D9CBB4", tickfont=dict(color="#6B5A4B"))
    return fig


def render_dashboard(all_scans: list[dict]) -> None:
    import pandas as pd
    import plotly.graph_objects as go

    if not all_scans:
        H('<div class="card empty"><div class="big">📊</div><h3>Your dashboard is waiting</h3>'
          '<p class="muted">Investigate a few products and your eating patterns show up here.</p></div>')
        return

    df = pd.DataFrame(all_scans)
    df["when"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("when")
    scored = df.dropna(subset=["health_score"])
    total = len(df)
    high_share = round(100 * (df["risk_level"] == "high").mean())
    avg = round(scored["health_score"].mean()) if not scored.empty else None
    avg_label, avg_color = band(avg)
    best = scored.loc[scored["health_score"].idxmax()] if not scored.empty else None
    worst = scored.loc[scored["health_score"].idxmin()] if not scored.empty else None

    H(f"""
    <div class="kpis">
      <div class="kpi"><span>Cases investigated</span><b>{total}</b></div>
      <div class="kpi"><span>Average health score</span><b style="color:{avg_color}">{avg if avg is not None else '–'}</b>
        <small>{esc(avg_label)}</small></div>
      <div class="kpi"><span>High-risk share</span><b>{high_share}%</b><small>of everything you checked</small></div>
      <div class="kpi"><span>Best find</span><b class="sm">{esc(best["product_name"]) if best is not None else '–'}</b>
        <small>{f'{int(best["health_score"])}/100' if best is not None else 'Scores start with your next case'}</small></div>
    </div>
    """)

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        H('<div class="chart-title">Health score of each product you checked</div>')
        if len(scored) >= 2:
            fig = go.Figure()
            for lo, hi, name, color in ((80, 100, "Excellent", "#2F7A4F"), (60, 80, "Good", "#8DB33A"),
                                        (35, 60, "Mediocre", "#EE8100"), (0, 35, "Poor", "#E5482F")):
                fig.add_hrect(y0=lo, y1=hi, fillcolor=color, opacity=0.07, line_width=0)
                fig.add_annotation(xref="paper", x=1, y=(lo + hi) / 2, text=name, showarrow=False,
                                   xanchor="right", font=dict(size=11, color="#6B5A4B"))
            recent_scored = scored.tail(40)
            case_no = list(range(len(scored) - len(recent_scored) + 1, len(scored) + 1))
            fig.add_trace(go.Scatter(
                x=case_no, y=recent_scored["health_score"], mode="lines+markers", cliponaxis=False,
                line=dict(color="#2A1E17", width=2), marker=dict(size=10, color="#2A1E17",
                line=dict(color="#FFFDF8", width=2)),
                customdata=recent_scored[["product_name", "risk_level", "timestamp"]].values,
                hovertemplate="<b>%{customdata[0]}</b><br>Score %{y}/100 · %{customdata[1]} risk"
                              "<br>Case %{x} · %{customdata[2]}<extra></extra>",
            ))
            style_fig(fig, 320).update_yaxes(range=[0, 100], dtick=20)
            fig.update_xaxes(title=dict(text="Case number (oldest → newest)", font=dict(size=12, color="#6B5A4B")),
                             tickmode="linear", dtick=max(1, len(case_no) // 10))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            H('<p class="muted">Check at least two products to see your trend. Scores are recorded from this version on.</p>')

    with right:
        H('<div class="chart-title">Risk verdicts</div>')
        counts = df["risk_level"].value_counts()
        order = [("low", "✅ Low", "#2F7A4F"), ("medium", "⚠️ Medium", "#F2B33D"), ("high", "⛔ High", "#E5482F")]
        values = [int(counts.get(k, 0)) for k, _, _ in order]
        fig = go.Figure(go.Bar(
            y=[label for _, label, _ in order], x=values, orientation="h",
            marker=dict(color=[c for _, _, c in order], cornerradius=4),
            text=values, textposition="outside", cliponaxis=False,
            textfont=dict(color="#2A1E17"),
            hovertemplate="%{y}: %{x} product(s)<extra></extra>",
        ))
        style_fig(fig, 170).update_layout(bargap=0.35)
        fig.update_xaxes(visible=False, range=[0, max(values + [1]) * 1.25])
        fig.update_yaxes(autorange="reversed", showgrid=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        flag_counts: dict[str, int] = {}
        for flags in df["flags"]:
            for f in flags or []:
                if f in ("incomplete_data", "missing_nutrition", "missing_ingredients", "analysis_error", "not_vegan"):
                    continue
                if f.startswith("contains_allergen:"):
                    label = f"⚠️ {f.split(':', 1)[1].title()}"
                elif f.startswith("may_contain:"):
                    continue
                else:
                    emoji, label_txt, _ = FLAG_META.get(f, ("🔸", f.replace("_", " ").capitalize(), "warn"))
                    label = f"{emoji} {label_txt}"
                flag_counts[label] = flag_counts.get(label, 0) + 1
        H('<div class="chart-title" style="margin-top:.6rem">Red flags you ran into most</div>')
        if flag_counts:
            top = sorted(flag_counts.items(), key=lambda kv: -kv[1])[:6]
            fig = go.Figure(go.Bar(
                y=[k for k, _ in top], x=[v for _, v in top], orientation="h",
                marker=dict(color="#E5482F", cornerradius=4),
                text=[v for _, v in top], textposition="outside", cliponaxis=False,
                textfont=dict(color="#2A1E17"),
                hovertemplate="%{y}: in %{x} product(s)<extra></extra>",
            ))
            style_fig(fig, 60 + 34 * len(top)).update_layout(bargap=0.35)
            fig.update_xaxes(visible=False, range=[0, top[0][1] * 1.3])
            fig.update_yaxes(autorange="reversed", showgrid=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            H('<p class="muted">Red flags are tracked from this version on.</p>')

    if worst is not None and int(worst["health_score"]) < 50:
        H(f'<div class="tip-box">💡 <b>Biggest win available:</b> {esc(worst["product_name"])} scored '
          f'<b>{int(worst["health_score"])}/100</b>. Open it from your case history to see healthier swaps.</div>')

    with st.expander("📋 See the data as a table"):
        table = df.sort_values("when", ascending=False)[["timestamp", "product_name", "health_score", "risk_level", "barcode"]]
        table.columns = ["When", "Product", "Health score", "Risk", "Barcode"]
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("⬇️ Download my history (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="food-label-detective-history.csv", mime="text/csv")


tab_code, tab_search, tab_photo, tab_compare, tab_dash, tab_history = st.tabs(
    ["🔢 Barcode", "🔍 Search by name", "📸 Photo / camera", "⚖️ Compare", "📊 My dashboard", "🗂️ Case history"]
)

with tab_code:
    c1, c2 = st.columns([4, 1.2], vertical_alignment="bottom")
    code = c1.text_input(
        "Barcode number (EAN-13 / UPC)", key="barcode_input",
        placeholder="e.g. 3017620422003 — the digits under the barcode stripes",
    )
    if c2.button("🔎 Investigate", type="primary", width="stretch", key="go_code"):
        digits = "".join(ch for ch in code if ch.isdigit())
        if 6 <= len(digits) <= 14:
            queue_case(barcode=digits)
        else:
            st.warning("A barcode is 8–14 digits. Check the number printed under the stripes.")
    H('<p class="muted" style="margin:.9rem 0 .45rem 0;font-weight:700">Or open a famous case:</p>')
    cols = st.columns(len(DEMO_SUSPECTS))
    for col, (emoji, label, barcode_value) in zip(cols, DEMO_SUSPECTS):
        col.button(f"{emoji} {label}", key=f"demo_{barcode_value}", width="stretch",
                   on_click=queue_demo, args=(barcode_value,))

with tab_search:
    c1, c2 = st.columns([4, 1.2], vertical_alignment="bottom")
    query = c1.text_input(
        "Product name", key="search_input",
        placeholder="e.g. Haldiram Aloo Bhujia, KitKat, Paper Boat Aamras",
    )
    if c2.button("🔎 Search", type="primary", width="stretch", key="go_search"):
        if query.strip():
            queue_case(name=query.strip())
        else:
            st.warning("Type a product name first.")
    H('<p class="muted" style="margin:.7rem 0 0 0">Searches our curated catalog first, then the 3-million-product '
      '<b>Open Food Facts</b> database.</p>')

with tab_photo:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        mode = st.segmented_control(
            "Evidence source", ["📁 Upload photo", "📷 Use camera"],
            default="📁 Upload photo", key="photo_mode",
        ) or "📁 Upload photo"
        if mode == "📷 Use camera":
            photo = st.camera_input("Point at the barcode or the ingredients panel", key="camera_photo")
        else:
            photo = st.file_uploader(
                "Photo of the barcode, front of pack, or ingredients panel",
                type=["jpg", "jpeg", "png", "webp"], key="upload_photo",
            )
        if photo is not None and mode != "📷 Use camera":
            st.image(photo, width="stretch")

    with right:
        if photo is not None:
            data = photo.getvalue()
            digest = hashlib.sha1(data).hexdigest()
            if ss.get("photo_digest") != digest:
                ss.photo_digest = digest
                with st.spinner("🔬 Examining the photo…"):
                    found_code = ocr.decode_barcode(data)
                    text, guess, engine = "", "", ""
                    if not found_code:
                        text, guess = ocr.extract_text_and_product_name(data)
                        engine = ocr.last_engine
                ss.photo_info = {"barcode": found_code, "text": text, "engine": engine}
                ss.photo_name = guess
                ss.photo_ingredients = OCRReader.extract_ingredients(text) if text else ""
                if found_code:
                    queue_case(barcode=found_code)

            info = ss.get("photo_info", {})
            if info.get("barcode"):
                st.success(f"Barcode **{info['barcode']}** spotted. The case file is open below.")
            elif info.get("text"):
                st.info(f"Read the label with {info.get('engine') or 'OCR'}. Check the fields below, then investigate.")
            else:
                st.warning("Couldn't read this photo. Try a sharper, well-lit shot, or type the details below.")
        else:
            H("""
            <div class="card" style="box-shadow:4px 4px 0 #2A1E17">
              <h4>📸 Snap it, we'll crack it</h4>
              <p class="muted" style="margin:0">A photo of the <b>barcode</b> opens the product instantly.
              A photo of the <b>ingredients panel</b> is read with OCR so we can check it even if the
              product isn't in any database. No photo? Paste the ingredients below.</p>
            </div>
            """)
        st.text_input("Product name (from the label)", key="photo_name", placeholder="e.g. Parle-G")
        st.text_area(
            "Ingredients (fix anything the OCR misread)", key="photo_ingredients", height=110,
            placeholder="wheat flour, sugar, palm oil, salt, emulsifier (soy lecithin)…",
        )
        if st.button("🔎 Investigate this label", type="primary", width="stretch", key="go_photo"):
            p_name = (ss.get("photo_name") or "").strip()
            p_ing = (ss.get("photo_ingredients") or "").strip()
            if p_name or p_ing:
                queue_case(name=p_name, ingredients=p_ing)
            else:
                st.warning("Add a product name or the ingredient list first.")
        H('<p class="muted" style="font-size:.8rem;margin-top:.6rem">Barcodes are read on this computer with OpenCV. '
          'Label text uses EasyOCR when installed, otherwise the free OCR.space service (the photo is sent to it).</p>')

def set_compare_demo(a: str, b: str) -> None:
    ss.cmp_a, ss.cmp_b = a, b
    ss.compare_pending = True


with tab_compare:
    H('<p class="muted" style="margin:.2rem 0 .6rem 0">Two products, one winner. Type a barcode or a name for each.</p>')
    c1, c2, c3 = st.columns([2, 2, 1.1], vertical_alignment="bottom")
    c1.text_input("Product A", key="cmp_a", placeholder="e.g. 3017620422003 or Nutella")
    c2.text_input("Product B", key="cmp_b", placeholder="e.g. Amul Dark Chocolate")
    go_compare = c3.button("⚖️ Compare", type="primary", width="stretch", key="go_compare")
    H('<p class="muted" style="margin:.7rem 0 .4rem 0;font-weight:700">Or settle a classic debate:</p>')
    d1, d2, d3 = st.columns(3)
    d1.button("🥤 Coca-Cola vs 🧃 orange juice", width="stretch", on_click=set_compare_demo,
              args=("5449000000996", "Tropicana 100% Orange Juice"))
    d2.button("🍪 Parle-G vs 🍪 NutriChoice", width="stretch", on_click=set_compare_demo,
              args=("8901764010280", "Britannia NutriChoice Digestive"))
    d3.button("🍫 KitKat vs 🍫 dark chocolate", width="stretch", on_click=set_compare_demo,
              args=("KitKat Wafer Bar", "Amul Dark Chocolate"))
    if go_compare or ss.pop("compare_pending", False):
        a_txt, b_txt = (ss.get("cmp_a") or "").strip(), (ss.get("cmp_b") or "").strip()
        if a_txt and b_txt:
            with st.spinner("⚖️ Weighing both suspects…"):
                ss.compare = (analyze_text_input(a_txt), analyze_text_input(b_txt))
        else:
            st.warning("Enter both products first.")
    if ss.get("compare"):
        render_compare(*ss.compare)

with tab_dash:
    render_dashboard(scans)

with tab_history:
    recent = scans[:30]
    if not recent:
        H('<div class="card empty"><div class="big">🗂️</div><h3>No cases yet</h3>'
          '<p class="muted">Every product you investigate is filed here.</p></div>')
    else:
        for i, scan in enumerate(recent):
            risk = (scan.get("risk_level") or "unknown").lower()
            c1, c2, c3, c4, c5 = st.columns([5, 1, 1.5, 2.2, 1.5], vertical_alignment="center")
            c1.markdown(f'<span class="hist-name">{esc(scan.get("product_name"))}</span>', unsafe_allow_html=True)
            c2.markdown(score_pill(scan.get("health_score")), unsafe_allow_html=True)
            c3.markdown(f'<span class="risk-pill {esc(risk)}">{esc(risk)}</span>', unsafe_allow_html=True)
            c4.markdown(f'<span class="muted mono" style="font-size:.82rem">{esc(scan.get("timestamp"))}</span>',
                        unsafe_allow_html=True)
            reopen = {"barcode": scan["barcode"]} if scan.get("barcode") else {"name": scan.get("product_name", "")}
            c5.button("Re-open", key=f"hist_{i}", width="stretch", on_click=queue_case,
                      kwargs={**reopen, "record": False})
        with st.popover("🗑️ Clear my history"):
            st.write(f"This permanently deletes all **{n_cases}** cases in your history. It can't be undone.")
            if st.button("Yes, delete my history", type="primary", key="confirm_clear"):
                pref_store.clear_user_scans(email)
                ss.case = None
                st.rerun()


pending = ss.pop("pending_case", None)
if pending:
    run_case(**pending)
    if pending.get("record", True):
        st.rerun()  # refresh the hero stats, dashboard and history with the new case


# ─────────────────────────────────────────────
#  CASE FILE (results)
# ─────────────────────────────────────────────

def ring(pct: int, label: str) -> str:
    color = "#2F7A4F" if pct >= 70 else ("#F2B33D" if pct >= 40 else "#E5482F")
    return (
        f'<div class="ring-row"><div class="ring" style="background:conic-gradient({color} {pct}%, #F1E6D4 0)">'
        f'<div>{pct}%</div></div><div class="cap" style="margin:0">{label}</div></div>'
    )


def nutrient_level(value: float, rule) -> str:
    if rule is None:
        return "neutral"
    if rule == "good":
        return "good" if value > 0 else "neutral"
    low, high = rule
    if value <= low:
        return "low"
    return "high" if value > high else "medium"


def nutrition_panel(nutr: dict) -> str:
    rows = []
    for key, label, unit, is_sub, rule, bar_max in NUTRIENT_ROWS:
        if key not in nutr:
            continue
        value = float(nutr[key])
        parent = {"saturated_fat_100g": "fat_100g", "sugar_100g": "carbohydrates_100g"}.get(key)
        sub = is_sub and parent in nutr
        if is_sub and not sub:
            label = label.replace("of which ", "").capitalize()
        level = nutrient_level(value, rule)
        color = LEVEL_COLORS[level]
        pct = max(2, min(100, round(value / bar_max * 100)))
        rows.append(
            f'<div class="nf-row{" sub" if sub else ""}"><span>{esc(label)}</span>'
            f'<span><i class="dot" style="background:{color}"></i><b>{fmt_num(value)}{unit}</b></span>'
            f'<div class="nf-bar"><i style="width:{pct}%;background:{color}"></i></div></div>'
        )
    body = "".join(rows) or '<p style="padding:.6rem 0">No nutrition values on file for this product.</p>'
    return (
        '<div class="nf"><p class="nf-title">Nutrition Facts</p><div class="nf-per">Per 100 g / 100 ml</div>'
        f'<div class="rule-xl"></div>{body}'
        '<div class="nf-legend"><i class="dot" style="background:#2F7A4F"></i>low '
        '<i class="dot" style="background:#F2B33D;margin-left:.5rem"></i>medium '
        '<i class="dot" style="background:#E5482F;margin-left:.5rem"></i>high '
        '· UK FSA traffic-light thresholds</div></div>'
    )


def flag_chip(flag: str) -> str:
    if flag.startswith("contains_allergen:"):
        return f'<span class="chip warn">⚠️ Allergen: {esc(flag.split(":", 1)[1])}</span>'
    if flag.startswith("may_contain:"):
        return f'<span class="chip warn">🔍 May contain: {esc(flag.split(":", 1)[1])}</span>'
    emoji, label, tone = FLAG_META.get(flag, ("🔸", flag.replace("_", " ").capitalize(), "warn"))
    return f'<span class="chip {tone}">{emoji} {esc(label)}</span>'


def ingredient_chips(prod) -> str:
    items = prod.ingredients_list or parse_ingredients_text(prod.ingredients_text)
    chips = []
    for item in items[:60]:
        cls = "allergen" if _ALLERGEN_ING.search(item) else ("bad" if _BAD_ING.search(item) else "")
        chips.append(f'<span class="ing {cls}">{esc(item)}</span>')
    return "".join(chips)


def render_case(case: dict) -> None:
    res: PipelineResult = case["result"]
    prod, ans = res.product, res.analysis

    H(f'<div class="section-title">📁 Case file <small>opened {esc(case["time"])}</small></div>')

    if prod is None:
        H(f"""
        <div class="card empty">
          <div class="big">🥶</div><h3>This case went cold</h3>
          <p class="muted">{esc(res.error_message or "We couldn't find that product anywhere.")}</p>
          <p class="muted">Try the barcode digits, a shorter product name, or paste the ingredients in the 📸 tab.</p>
        </div>
        """)
        return

    risk = (ans.risk_level if ans else "unknown").lower()
    risk = risk if risk in VERDICT else "unknown"
    stamp_word, stamp_sub, verdict_line = VERDICT[risk]
    thin_evidence = bool(ans) and ("missing_nutrition" in ans.flags or "incomplete_data" in ans.flags)
    if risk == "low" and thin_evidence:
        stamp_word, stamp_sub = "Provisional", "Low risk · thin evidence"
        verdict_line = (
            "Nothing alarming in the evidence we have, but key data is missing "
            "(see the notes), so treat this verdict as provisional."
        )
    engine = next((s.model for s in res.steps if s.step == "llm_analysis" and s.model), "rule-based")

    img_src = product_image_src(prod.barcode, prod.image_url)
    layers = f"url('{css_url(img_src)}'), url('{css_url(PLACEHOLDER_URL)}')" if img_src else f"url('{css_url(PLACEHOLDER_URL)}')"
    size = "contain, 72px" if img_src else "72px"
    barcode_chip = f'<span class="chip mono">▌▌▍▌ {esc(prod.barcode)}</span>' if prod.barcode else ""
    brand_chip = f'<span class="chip">🏷️ {esc(prod.brand)}</span>' if prod.brand else ""
    hs = res.health
    if hs is not None and hs.score is not None:
        score_badge = (
            f'<div class="hscore" style="--c:{hs.color};--p:{hs.score}%" title="Health score">'
            f'<div class="in"><b>{hs.score}</b><span>/100</span></div>'
            f'<em>{esc(hs.label)}</em></div>'
        )
    else:
        score_badge = '<div class="hscore na"><div class="in"><b>?</b><span>no data</span></div><em>Not rated</em></div>'

    H(f"""
    <div class="card">
      <div class="case-head">
        <figure class="mug"><div class="mug-img" style="background-image:{layers};background-size:{size}"></div>
        <figcaption>{'Mugshot' if img_src else 'No mugshot'}</figcaption></figure>
        <div class="case-meta">
          <div class="kicker">Suspect · {esc(SOURCE_LABEL.get(prod.data_source, prod.data_source))}</div>
          <h2>{esc(prod.name)}</h2>
          {brand_chip}{barcode_chip}
          <p class="verdict-line">{esc(verdict_line)}</p>
        </div>
        <div class="case-stamp">{score_badge}<div class="stamp {risk}">{stamp_word}<small>{stamp_sub}</small></div></div>
      </div>
    </div>
    """)

    # Score tiles
    ns = (prod.nutriscore or "").lower()
    ns_strip = "".join(
        f'<span class="{"on" if g == ns else ""}" style="background:{c}">{g.upper()}</span>'
        for g, c in NUTRISCORE_COLORS.items()
    )
    nova_strip = "".join(
        f'<span class="{"on" if prod.nova_group == n else ""}" style="background:{c}">{n}</span>'
        for n, c in NOVA_COLORS.items()
    )
    conf = int(round((ans.confidence if ans else 0) * 100))
    comp = int(round(prod.data_completeness * 100))
    H(f"""
    <div class="scores">
      <div class="tile"><h5>Nutri-Score</h5><div class="ns">{ns_strip}</div>
        <div class="cap">{esc(NUTRISCORE_TEXT.get(ns, "Not rated yet"))}</div></div>
      <div class="tile"><h5>NOVA processing</h5><div class="nova">{nova_strip}</div>
        <div class="cap">{esc(NOVA_TEXT.get(prod.nova_group, "Processing level unknown"))}</div></div>
      <div class="tile"><h5>Detective confidence</h5>{ring(conf, "How sure we are")}</div>
      <div class="tile"><h5>Evidence on file</h5>{ring(comp, "Data completeness")}</div>
    </div>
    """)

    # Detective's notes
    summary = (ans.summary if ans else "") or "No summary available."
    limited = summary.startswith("[Limited Data]")
    summary = summary.replace("[Limited Data]", "").strip()
    engine_chip = (
        f'<span class="chip good">🧠 AI notes by {esc(engine)}</span>' if engine != "rule-based"
        else '<span class="chip">⚙️ Rule-based detective engine</span>'
    )
    limited_chip = '<span class="chip warn">🧩 Limited evidence</span>' if limited else ""
    H(f"""
    <div class="card notes">
      <h3>📝 Detective's notes</h3>
      <div>{esc(summary)}</div>
      <div style="margin-top:.6rem">{engine_chip}{limited_chip}</div>
    </div>
    """)
    if engine == "rule-based" and ai_models:
        st.button(
            f"🧠 Get a second opinion from the AI detective ({ai_models[0]})",
            key="ask_ai", on_click=queue_case,
            kwargs={**case["inputs"], "use_llm": True, "record": False},
        )

    # Score breakdown + additive guide
    left, right = st.columns([1, 1], gap="large")
    with left:
        if hs is not None and hs.score is not None:
            rows = []
            for item in hs.negatives + hs.positives + [i for i in hs.items if i.points == 0]:
                pts = item.points
                cls = "neg" if pts < 0 else ("pos" if pts > 0 else "zero")
                width = min(100, abs(pts) * 3.3)
                rows.append(
                    f'<div class="sb-row {cls}"><div><b>{esc(item.label)}</b><small>{esc(item.detail)}</small></div>'
                    f'<div class="sb-bar"><i style="width:{width}%"></i></div>'
                    f'<span class="pts">{"✓" if pts == 0 else f"{pts:+d}"}</span></div>'
                )
            basis = ("Based on the Nutri-Score grade: detailed nutrients aren't on file."
                     if hs.basis == "nutriscore" else
                     f"Starts at 100. Nutrients judged per {'100 ml (drink)' if hs.is_drink else '100 g'} "
                     "against UK FSA traffic-light thresholds, then processing and additives.")
            H(f"""
            <div class="card">
              <h3>🧮 Why it scored {hs.score}</h3>
              <div class="sb">{''.join(rows)}</div>
              <p class="muted" style="font-size:.8rem;margin:.6rem 0 0 0">{esc(basis)}</p>
            </div>
            """)
        else:
            H("""<div class="card"><h3>🧮 Health score</h3><p class="muted" style="margin:0">
            Not enough evidence to score this product: no nutrition values and no Nutri-Score on file.
            Add a photo of the nutrition table, or check the pack.</p></div>""")
    with right:
        additives = hs.additives if hs is not None else []
        if additives:
            items = "".join(
                f'<details class="add {esc(a["risk"])}"><summary><span class="code">{esc(a["code"])}</span>'
                f'<span class="nm"><b>{esc(a["name"])}</b><small>{esc(a["function"])}</small></span>'
                f'<span class="rk">{esc(ADDITIVE_RISK_LABEL.get(a["risk"], a["risk"]))}</span></summary>'
                f'<p>{esc(a["note"])}{"" if a.get("vegan", True) else " <b>Not vegan.</b>"}</p></details>'
                for a in additives
            )
            concern = sum(1 for a in additives if a["risk"] in ("high", "moderate"))
            sub = (f"{concern} of {len(additives)} worth a closer look. Tap one to learn more."
                   if concern else f"{len(additives)} found, none of real concern. Tap one to learn more.")
            H(f'<div class="card"><h3>🧪 Additive detective</h3><p class="muted" style="margin:0 0 .6rem 0">'
              f'{esc(sub)}</p>{items}</div>')
        else:
            msg = ("No E-numbers or common additives spotted in the ingredient list."
                   if prod.ingredients_text else "No ingredient list on file, so additives couldn't be checked.")
            H(f'<div class="card"><h3>🧪 Additive detective</h3><div class="ok-box" style="margin:0">'
              f'{"✅" if prod.ingredients_text else "🤷"} {esc(msg)}</div></div>')

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        contradictions = ans.contradictions if ans else []
        if contradictions:
            lies = "".join(
                f'<div class="lie"><span class="lie-tag">Claim busted</span><p>{esc(c)}</p></div>'
                for c in contradictions
            )
        elif prod.front_claims:
            lies = '<div class="ok-box">✅ Every claim on the pack checks out against the data we have.</div>'
        else:
            lies = '<div class="ok-box" style="background:#fff">🤷 No marketing claims found on this pack to test.</div>'
        flags = "".join(flag_chip(f) for f in (ans.flags if ans else [])) or \
            '<span class="chip good">✅ No red flags</span>'
        claims = "".join(f'<span class="chip">💬 {esc(c)}</span>' for c in prod.front_claims) or \
            '<span class="muted">None printed / recorded.</span>'
        H(f"""
        <div class="card">
          <h3>🚨 Claim vs. reality</h3>{lies}
          <div class="sub-h">🧪 Red flags</div><div>{flags}</div>
          <div class="sub-h">🏷️ What the pack claims</div><div>{claims}</div>
        </div>
        """)

        pm = res.preference_match
        if pm:
            if pm.is_compatible:
                H(f"""<div class="pv clear"><h4>✅ Cleared for {esc(pm.profile_name)}</h4>
                <p style="margin:0">No conflicts with this diet profile's rules, allergies or limits.</p></div>""")
            else:
                items = "".join(f"<li>{esc(v)}</li>" for v in pm.violations)
                H(f"""<div class="pv deny"><h4>⛔ Not a match for {esc(pm.profile_name)}</h4>
                <ul>{items}</ul></div>""")
            current = ss.get("profile_id")
            if current != case.get("profile_id") and current in by_id:
                st.button(
                    f"🔁 Re-check for {by_id[current].name}", key="recheck",
                    on_click=queue_case, kwargs=case["inputs"],
                )

    with right:
        H(nutrition_panel(prod.nutriments))

    recs = ans.recommendations if ans else []
    if recs:
        rec_html = "".join(
            f'<div class="rec"><div class="n">{i}</div><p>{esc(r)}</p></div>' for i, r in enumerate(recs, 1)
        )
        H(f'<div class="card"><h3>💡 What the detective suggests</h3>{rec_html}</div>')

    # Healthier swaps
    swaps: list[dict] = []
    if hs is not None and (hs.score is None or hs.score < 80):
        with st.spinner("🛒 Checking the shelves for healthier swaps…"):
            swap_data = cached_swaps(prod.barcode, prod.name, hs.score, prod)
        swaps = swap_data.get("swaps", [])
        if swaps:
            H(f'<div class="section-title" style="font-size:1.5rem">🛒 Healthier swaps '
              f'<small>same shelf, better score</small></div>')
            cols = st.columns(len(swaps))
            for col, swap in zip(cols, swaps):
                img = swap.get("image") or PLACEHOLDER_URL
                why = "".join(f'<span class="chip good">{esc(w)}</span>' for w in swap.get("why", []))
                gain = swap["score"] - (hs.score or 0)
                with col:
                    H(f"""
                    <div class="swap">
                      <div class="swap-img" style="background-image:url('{css_url(img)}')"></div>
                      <div class="swap-score" style="--c:{swap['color']}">{swap['score']}<span>/100</span></div>
                      <b>{esc(swap['name'])}</b><small>{esc(swap.get('brand') or '')}</small>
                      <div class="gain">+{gain} points</div>
                      <div>{why}</div>
                    </div>
                    """)
                    st.button("🔎 Investigate", key=f"swap_{swap['code']}", width="stretch",
                              on_click=queue_case, kwargs={"barcode": swap["code"]})
        elif swap_data.get("searched"):
            H('<div class="tip-box">🛒 We searched this shelf on Open Food Facts but found no clearly healthier '
              'product (at least 10 points better). Home-made or a smaller portion may be the best swap.</div>')

    with st.expander("🧾 Evidence locker: full ingredient list", expanded=bool(prod.ingredients_text)):
        if prod.ingredients_text:
            H(f"""
            <div style="margin-bottom:.5rem">{ingredient_chips(prod)}</div>
            <p class="muted" style="font-size:.82rem;margin:0">
            <span class="ing allergen">allergen</span> common allergen ·
            <span class="ing bad">watch</span> sugars, palm oil, additives (E-numbers) · plain = nothing notable</p>
            """)
        else:
            st.write("No ingredient list on file for this product.")

    with st.expander("🕵️ How the detective worked this case"):
        steps = "".join(
            f'<div class="tl-item"><b>{esc(s.step.replace("_", " ").title())}</b> '
            f'<span class="muted mono" style="font-size:.8rem">· {s.duration_ms:.0f} ms</span>'
            f'<p>{esc(s.output_data)}</p></div>'
            for s in res.steps
        )
        H(f'<div class="tl">{steps}</div><p class="muted" style="font-size:.82rem">'
          f'Total time: {res.total_duration_ms:.0f} ms</p>')

    profile_name = by_id[case["profile_id"]].name if case.get("profile_id") in by_id else ""
    report = build_report_html(res, swaps, profile_name)
    slug = re.sub(r"[^a-z0-9]+", "-", prod.name.lower()).strip("-")[:40] or "product"
    st.download_button(
        "⬇️ Download this case file (HTML, prints to PDF)", report.encode("utf-8"),
        file_name=f"case-file-{slug}.html", mime="text/html", key="dl_report",
    )

    disclaimer = ans.disclaimer if ans else "Not medical advice. Verify allergy information with the manufacturer."
    H(f'<div class="disclaimer">{esc(disclaimer)}</div>')


if ss.case:
    render_case(ss.case)
else:
    H("""
    <div class="section-title">📁 Case file</div>
    <div class="steps">
      <div class="step"><div class="n">1</div><h4>Pick your evidence</h4>
        <p>Barcode digits, a product name, or a photo of the pack. Try a famous case like Nutella above.</p></div>
      <div class="step"><div class="n">2</div><h4>We investigate</h4>
        <p>Nutrients against FSA/FSSAI thresholds, processing level, additives, allergens, and a lie-detector for pack claims.</p></div>
      <div class="step"><div class="n">3</div><h4>Read the verdict</h4>
        <p>A stamped verdict, a nutrition-facts panel with traffic lights, and a check against your family's diet.</p></div>
    </div>
    """)

H(ticker_html())
H("""
<div class="footer">
  <div>
    <span class="chip">🌍 Open Food Facts</span><span class="chip">🧠 Ollama (local AI)</span>
    <span class="chip">📷 OpenCV</span><span class="chip">🔤 EasyOCR / OCR.space</span>
    <span class="chip">🎈 Streamlit</span><span class="chip">🔤 Google Fonts</span>
  </div>
  <p>Food Label Detective is built entirely on free and open tools. Not medical advice.</p>
</div>
""")
