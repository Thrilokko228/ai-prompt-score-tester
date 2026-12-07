---
title: AI Prompt Score Tester
emoji: 📊
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# AI Prompt Score Tester

An independent AI prompt evaluation, optimization, and A/B/C comparison platform built with **Python 3.11+**, the **official Google Gen AI SDK (`google-genai`)**, **Gradio 6**, **Plotly**, **Pandas**, and **SQLite**.

> **Note:** Standalone application — independent from the AI Image Generation Studio and AI Marketing A/B Testing Platform.

---

## Features

- **0–100 Prompt Scoring Engine**
  - **General-Purpose Profile:** Clarity (20), Specificity (20), Context (20), Completeness (20), Instruction quality (20).
  - **Image-Generation Profile:** Clarity (20), Specificity (20), Context (20), Visual details (20), Composition and style (20).
  - Supports 7 prompt categories: *AI image generation*, *Text generation*, *Marketing content*, *Creative writing*, *Product descriptions*, *Social media content*, and *General AI instructions*.
  - Outputs strengths, weaknesses, missing information, ambiguities, instruction conflicts, improvement suggestions, recommended structure, and an optimized rewrite — plus an explicit disclaimer that scores are AI quality assessments rather than output guarantees.
- **Prompt Optimization Engine**
  - Modes: *Improve my prompt*, *Rewrite my prompt*, *Make it more detailed*, *Make it more concise*, *Make it more creative*, *Make it more professional*, *Improve clarity*.
  - Generates a primary rewrite + **3 alternative prompt versions**, displayed side by side while preserving original intent, with SQLite version history.
- **Prompt Comparison (A / B / C)**
  - Evaluates 2 or 3 prompts under the exact same profile with Plotly grouped bar & radar charts, strengths/weaknesses comparison, and cautious non-significance notes for narrow margins.
- **Prompt Templates, History & Analytics**
  - Curated templates across all 7 categories, searchable/filterable SQLite history, favorite prompts, CSV export, and Plotly analytics charts.

---

## Project Structure

```text
ai-prompt-score-tester/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── modules/
│   ├── __init__.py
│   ├── prompt_evaluator.py
│   ├── prompt_optimizer.py
│   ├── prompt_comparator.py
│   ├── prompt_templates.py
│   └── analytics.py
├── services/
│   ├── __init__.py
│   └── gemini_client.py
├── database/
│   ├── __init__.py
│   └── db.py
├── utils/
│   ├── __init__.py
│   ├── scoring.py
│   └── validators.py
└── tests/
```

---

## Local Installation & Execution

```bash
cd ai-prompt-score-tester
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Add your key to `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
Run locally:
```bash
python app.py
```

---

## Testing

```bash
pytest tests -v
```

---

## GitHub Setup & Push Commands

Target repository: `https://github.com/Thrilokko228/ai-prompt-score-tester`

```bash
cd ai-prompt-score-tester
git init
git branch -M main
git add .
git commit -m "Initial commit: AI Prompt Score Tester"
git remote add origin https://github.com/Thrilokko228/ai-prompt-score-tester.git
git push -u origin main
```

---

## Hugging Face Spaces Deployment

Target Space: `https://huggingface.co/spaces/thrilokkotapati/ai-prompt-score-tester`

1. Create a new **Gradio** Space named `ai-prompt-score-tester` at `https://huggingface.co/thrilokkotapati`.
2. Push this repository:
```bash
git remote add hf https://huggingface.co/spaces/thrilokkotapati/ai-prompt-score-tester
git push hf main
```
3. In **Space Settings → Variables and secrets**, add Secret `GEMINI_API_KEY`.
4. *(Optional)* Enable **Persistent Storage** (`/data`) so SQLite history, prompt versions, and comparisons persist across Space restarts.
5. Verify in **Settings → Test Gemini API & Discover Models**.
