# 🔎 Food Label Detective

*Every label has a secret. We read the fine print.*

An AI-assisted food safety and label analysis app. Scan a barcode, search a product, or snap a photo of the
pack: the detective pulls the product from **Open Food Facts**, checks sugar, fat and salt against FSA/FSSAI
thresholds, flags ultra-processing, palm oil and allergens, runs a **lie-detector** on front-of-pack claims
("sugar-free", "no preservatives", "100% natural"…) and checks the product against each family member's diet.

Everything runs on **free and open tools**: Open Food Facts, Ollama (local AI), OpenCV, EasyOCR / OCR.space,
Streamlit and Google Fonts.

## 🎬 Watch the demo (1:04)

[![Play the demo video](docs/images/demo.jpg)](https://akbarbashashaik2006-cmd.github.io/?demo=food)

### Know what is really inside your food

Enter a barcode and get a clear score out of 100, with the reason for every lost point. It checks each product against
your allergies and compares two products line by line.

- A **0-100** health score where every point is explained
- About **100** additives explained in plain English
- Allergy warnings for each family profile

**[▶ Play the video](https://akbarbashashaik2006-cmd.github.io/?demo=food)** · *Narrated by an AI voice (ElevenLabs).*

---

## ✨ Features

| | |
|---|---|
| 💯 **Health score 0–100** | One transparent number per product, with every deduction and bonus itemised (sugar, salt, saturated fat, processing, additives, fibre, protein). Stricter drink thresholds; sugary drinks penalised |
| 🧪 **Additive detective** | Finds E-numbers / INS numbers however they're written (`E150d`, `INS 621`, `flavour enhancers (627, 631)`, `soy lecithin`) and explains ~100 additives in plain English with a risk level |
| 🛒 **Healthier swaps** | Searches the same shelf on Open Food Facts and suggests popular products that score at least 10 points higher, with the reason ("85% less sugar") |
| ⚖️ **Compare** | Two products side by side, winner per row and an overall verdict |
| 📊 **My dashboard** | Average score, high-risk share, score trend, the red flags you hit most, CSV export |
| ⬇️ **Case file download** | A self-contained HTML report per product that prints cleanly to PDF |
| 🔢 **Barcode lookup** | EAN-13 / UPC lookup via the Open Food Facts API, cached for 24 h |
| 🔍 **Search by name** | Curated local catalog first, then the 3-million-product Open Food Facts database |
| 📸 **Photo & camera** | Barcode read offline with OpenCV; label text read with EasyOCR or the free OCR.space API. Unknown products are still analysed from the ingredient text |
| 🚨 **Claim lie-detector** | Cross-checks pack claims against the real ingredients and nutrient values |
| 🧾 **Nutrition-facts panel** | Traffic-light bars (UK FSA thresholds), Nutri-Score A–E strip, NOVA 1–4 strip |
| 👨‍👩‍👧 **Family diet profiles** | Vegan, vegetarian, pescatarian, keto, diabetic-friendly, allergies, sugar/salt limits, avoided ingredients |
| 🧠 **Instant + AI verdicts** | Deterministic rule engine answers instantly; optionally ask your local Ollama model for written notes |
| 🗂️ **Case history** | Every investigation is saved per account and can be re-opened |
| 📬 **Email reports** | Optional login / welcome reports via Resend or Gmail SMTP; every send is logged to `data/logs/email.log` |

---

## 🚀 Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Open <http://localhost:8501>, create an account, and try one of the famous cases (Nutella, Maggi, Parle-G…).

### Optional extras

* **AI notes:** install [Ollama](https://ollama.com), then `ollama pull llama3.2:3b`. The app uses whichever
  model is installed (set `OLLAMA_MODEL` to choose). Without it, the rule engine does all the work.
* **Settings & secrets:** copy `.env.example` to `.env` and fill in what you need (email, OCR key, model).
  `.env` is git-ignored; never commit passwords or API keys.
* **Offline OCR:** `pip install easyocr` (large download). Otherwise the free OCR.space API reads label photos.

### Run with Docker

```powershell
docker build -t food-label-detective .
docker run -p 8501:8501 --env-file .env -v fld-data:/app/data food-label-detective
```

The `fld-data` volume keeps accounts, history and caches between restarts. The image also deploys as-is to
any container host (Render, Railway, Fly.io, Google Cloud Run). For Streamlit Community Cloud, point it at
`app/app.py` and put the `.env` values in the app's Secrets.

---

## 💯 How the health score works

Every product starts at **100**. Nutrients per 100 g (or per 100 ml for drinks) are judged against UK FSA
traffic-light thresholds:

| | moderate | high | very high |
|---|---|---|---|
| Sugar (food / drink) | −6 | −16 | −30 |
| Salt | −4 | −12 | −25 |
| Saturated fat | −3 | −8 | −15 |
| Fat, energy | 0 | −4 | −8 |

Then: sugar added to a drink −15 · NOVA 4 (ultra-processed) −20 · NOVA 3 −5 · additives by risk
(high −12, moderate −5, limited −1, capped at −30) · palm oil −3 · fibre up to +6 · protein up to +5.
Bands: **80+ Excellent · 60+ Good · 35+ Mediocre · below 35 Poor**. With no nutrient values the Nutri-Score
grade stands in; with neither the product is "Not rated" rather than guessed.

---

## 🏛️ How it works

```mermaid
graph TD
    User["Barcode / name / photo"] --> Photo["OCRReader<br/>(OpenCV barcode + OCR)"]
    Photo --> Client
    User --> Client["OFFClient<br/>API → local catalog → search"]
    Client --> Pre["Preprocessing → ProductData"]
    Pre --> Score["Health score + additive guide"]
    Score --> UI
    Score --> Swaps["Healthier swaps<br/>(Open Food Facts search)"]
    Swaps --> UI
    Pre --> Rules["Rule engine<br/>(thresholds, claims, palm oil, drinks)"]
    Pre -. optional .-> LLM["Ollama model<br/>+ FSSAI/WHO guidance (RAG)"]
    Rules --> Merge["AnalysisResult"]
    LLM -.-> Merge
    Pre --> Pref["PreferenceStore<br/>(diet profiles, accounts)"]
    Merge --> Guard["Guardrails<br/>(disclaimer, confidence, sanitising)"]
    Guard --> UI["Streamlit case file"]
    Pref --> UI
```

---

## 🧪 Tests & evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe tests\test_eval.py
```

29 unit tests cover the score, additive detection, swaps (network mocked), the report, preprocessing and the
API client. They run on every push through GitHub Actions (`.github/workflows/tests.yml`).

Latest rule-engine results on the 20-product benchmark (`eval_results.json`): risk accuracy **90%**,
flag recall **88%**, allergen detection **96%**.

---

## 📁 Layout

```
app/
  app.py          Streamlit UI (login, case board, case file)
  styles.css      Theme: cream paper, tomato / mustard / basil, sticker-style cards
  assets/         Logo and banner images
src/
  main.py         Pipeline orchestrator (lookup → analysis → preferences → guardrails)
  off_client.py   Open Food Facts client, cache, CSV fallback
  llm_reasoner.py Rule engine + optional Ollama reasoning
  health_score.py Transparent 0–100 score with itemised breakdown
  additives.py    E-number / INS detection + plain-English additive guide (data/additives.json)
  alternatives.py Healthier swaps from Open Food Facts search, scored and cached for 7 days
  report.py       Downloadable HTML case file
  preference_store.py  Accounts (salted PBKDF2 passwords), diet profiles, scan history
  ocr_reader.py   Barcode decoding and label OCR
  guardrails.py, mailer.py, rag_store.py, preprocessing.py, utils.py, models.py, logger.py
data/
  sample_products.csv   Offline catalog       product_images/  Pack shots
tests/            Unit tests + evaluation set
```

> ⚠️ Not medical advice. Always check allergy information on the actual packaging.
