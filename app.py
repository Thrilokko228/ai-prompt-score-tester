"""AI Prompt Score Tester — Main Gradio Application.

Independent prompt evaluation, optimization, and comparison platform powered by
Google Gemini API (`google-genai`), Gradio 6, Plotly, Pandas, and SQLite.
"""

from __future__ import annotations

import inspect
import os
from typing import Any

import gradio as gr
import plotly.graph_objects as go
from dotenv import load_dotenv

from database.db import DatabaseManager
from modules.analytics import AnalyticsModule
from modules.prompt_comparator import PromptComparatorModule
from modules.prompt_evaluator import PromptEvaluatorModule
from modules.prompt_optimizer import OPTIMIZATION_MODES, PromptOptimizerModule
from modules.prompt_templates import PROMPT_TEMPLATES, PromptTemplatesModule
from services.gemini_client import DEFAULT_TEXT_MODELS, GeminiAPIError, GeminiClientService
from utils.scoring import PROMPT_CATEGORIES, SCORING_PROFILES
from utils.validators import ValidationError

load_dotenv()

CUSTOM_CSS = """
.pst-header {
    background: linear-gradient(135deg, #0f172a 0%, #064e3b 55%, #0f766e 100%);
    color: #f8fafc;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.pst-header h1 { margin: 0 0 6px 0; font-size: 1.65rem; color: #ffffff; }
.pst-header p { margin: 0; color: #d1fae5; font-size: 0.95rem; }
.score-card {
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 12px;
    padding: 16px;
    background: rgba(15, 23, 42, 0.03);
}
.progress-track {
    width: 100%;
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin: 4px 0 10px 0;
}
.progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0ea5e9, #10b981);
}
"""


class PromptTesterServices:
    """Dependency container for AI Prompt Score Tester."""

    def __init__(self, db_path: str | None = None, storage_dir: str | None = None) -> None:
        self.db = DatabaseManager(db_path=db_path, storage_dir=storage_dir)
        self.gemini = GeminiClientService()
        self.evaluator = PromptEvaluatorModule(self.db, self.gemini)
        self.optimizer = PromptOptimizerModule(self.db, self.gemini)
        self.comparator = PromptComparatorModule(self.db, self.evaluator)
        self.templates = PromptTemplatesModule()
        self.analytics = AnalyticsModule(self.db)


def _render_score_card_html(res: dict[str, Any]) -> str:
    score = res["overall_score"]
    band = res.get("score_band", "")
    color = "#10b981" if score >= 80 else ("#0ea5e9" if score >= 65 else ("#f59e0b" if score >= 50 else "#ef4444"))
    bars = []
    for crit, val in res["category_scores"].items():
        pct = int((val / 20) * 100)
        bars.append(
            f"<div><div style='display:flex;justify-content:space-between;font-size:0.9rem;'>"
            f"<span><strong>{crit}</strong></span><span>{val} / 20</span></div>"
            f"<div class='progress-track'><div class='progress-fill' style='width:{pct}%;'></div></div></div>"
        )
    return (
        f"<div class='score-card'>"
        f"<div style='display:flex;align-items:baseline;justify-content:space-between;margin-bottom:12px;'>"
        f"<div><span style='font-size:2.2rem;font-weight:800;color:{color};'>{score}</span>"
        f"<span style='font-size:1.05rem;color:#64748b;'> / 100</span></div>"
        f"<span style='padding:4px 10px;border-radius:999px;background:{color};color:white;font-weight:600;font-size:0.85rem;'>{band}</span>"
        f"</div>"
        f"{''.join(bars)}"
        f"<p style='font-size:0.8rem;color:#64748b;margin-top:8px;'>{res.get('assessment_disclaimer', '')}</p>"
        f"</div>"
    )


def _format_evaluation_report(res: dict[str, Any]) -> str:
    diag = res.get("local_diagnostics", {})
    lines = [
        f"### Score Rationale ({res['profile']} — {res['category']})",
        res["score_explanation"],
        "\n#### Strengths",
        *[f"- {s}" for s in res["strengths"]],
        "\n#### Weaknesses",
        *[f"- {w}" for w in res["weaknesses"]],
        "\n#### Missing Information",
        *([f"- {m}" for m in res["missing_information"]] or ["- None flagged."]),
        "\n#### Ambiguities Detected",
        *([f"- {a}" for a in res["ambiguities"]] or ["- None flagged."]),
        "\n#### Instruction Conflicts",
        *([f"- {c}" for c in res["instruction_conflicts"]] or ["- None detected."]),
        "\n#### Improvement Suggestions",
        *[f"- {i}" for i in res["improvement_suggestions"]],
        f"\n#### Recommended Prompt Structure\n`{res['recommended_structure']}`",
        f"\n#### Completeness & Pre-Check Signals\n- Word Count: **{diag.get('word_count', 0)}** | Completeness Heuristic: **{diag.get('completeness_pct', 0)}%**",
    ]
    return "\n".join(lines)


def _format_overview_md(svc: PromptTesterServices) -> str:
    stats = svc.db.get_summary_stats()
    api_set = bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
    )
    return (
        "### Platform Overview\n"
        "| Metric | Value | Metric | Value |\n"
        "| :--- | :--- | :--- | :--- |\n"
        f"| **Evaluations Run** | {stats['total_evaluations']} | **Average Score** | {stats['average_score']} / 100 |\n"
        f"| **Favorite Prompts** | {stats['favorite_prompts']} | **Optimization Runs** | {stats['total_versions']} |\n"
        f"| **Comparisons Logged** | {stats['total_comparisons']} | **Gemini API Key** | {'Configured' if api_set else 'Not Configured'} |"
    )


def _empty_fig(title: str, msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(title=title, template="plotly_white", height=320)
    return fig


def create_app(services: PromptTesterServices | None = None) -> tuple[gr.Blocks, PromptTesterServices]:
    svc = services or PromptTesterServices()
    settings = svc.db.get_all_settings()

    blocks_kwargs: dict[str, Any] = {"title": "AI Prompt Score Tester"}
    sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in sig.parameters:
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="emerald", secondary_hue="slate")
    if "css" in sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="pst-header">
                <h1>AI Prompt Score Tester</h1>
                <p>Intelligent Prompt Evaluation (0–100), Diagnostics, Multi-Version Optimization, and A/B/C Comparison via Google Gemini</p>
            </div>
            """
        )

        last_eval_id_state = gr.State(None)

        with gr.Tabs(selected="tab_overview") as main_tabs:
            # 1. OVERVIEW
            with gr.Tab("Overview", id="tab_overview"):
                ov_md = gr.Markdown(_format_overview_md(svc))
                with gr.Row():
                    ov_go_eval = gr.Button("Open Prompt Evaluator", variant="primary")
                    ov_go_opt = gr.Button("Open Prompt Optimizer")
                    ov_go_cmp = gr.Button("Compare Prompts A/B/C")
                    ov_refresh = gr.Button("Refresh Overview")
                ov_trend = gr.Plot(value=svc.analytics.build_score_trend_chart())

            # 2. PROMPT EVALUATOR
            with gr.Tab("Prompt Evaluator", id="tab_evaluator"):
                with gr.Row():
                    with gr.Column(scale=5):
                        ev_prompt = gr.Textbox(
                            label="Submit Prompt for Evaluation",
                            placeholder="Enter any AI prompt (image generation, marketing, writing, instructions)...",
                            lines=6,
                        )
                        with gr.Row():
                            ev_category = gr.Dropdown(
                                choices=PROMPT_CATEGORIES,
                                value=settings.get("default_category", "General AI instructions"),
                                label="Prompt Category",
                            )
                            ev_profile = gr.Dropdown(
                                choices=list(SCORING_PROFILES.keys()),
                                value=settings.get("default_profile", "General-Purpose"),
                                label="Scoring Profile",
                            )
                        with gr.Row():
                            ev_btn = gr.Button("Evaluate Prompt", variant="primary")
                            ev_fill_sample_btn = gr.Button("Fill Sample Data")
                            ev_fav_btn = gr.Button("★ Toggle Favorite")
                            ev_send_opt_btn = gr.Button("Send to Optimizer")
                        ev_status = gr.Markdown("Select a category & profile, then click **Evaluate Prompt**.")
                        ev_optimized_box = gr.Textbox(label="Recommended Optimized Prompt", lines=5)

                    with gr.Column(scale=6):
                        ev_score_html = gr.HTML("<div class='score-card'>Submit a prompt to view its 0–100 score card.</div>")
                        ev_report_md = gr.Markdown("Detailed rubric breakdown, diagnostics, and improvement suggestions will appear here.")

            # 3. PROMPT OPTIMIZER
            with gr.Tab("Prompt Optimizer", id="tab_optimizer"):
                with gr.Row():
                    opt_input = gr.Textbox(label="Original Prompt", lines=5, placeholder="Paste the prompt you want to optimize...")
                    opt_primary = gr.Textbox(label="Primary Optimized Prompt (Side-by-Side)", lines=5)
                with gr.Row():
                    opt_mode = gr.Dropdown(choices=OPTIMIZATION_MODES, value="Improve my prompt", label="Optimization Mode")
                    opt_category = gr.Dropdown(choices=PROMPT_CATEGORIES, value="General AI instructions", label="Target Category")
                    opt_btn = gr.Button("Optimize & Generate 3 Alternatives", variant="primary")
                    opt_fill_sample_btn = gr.Button("Fill Sample Data")
                opt_status = gr.Markdown("")
                with gr.Row():
                    opt_alt1 = gr.Textbox(label="Alternative Version 1", lines=4)
                    opt_alt2 = gr.Textbox(label="Alternative Version 2", lines=4)
                    opt_alt3 = gr.Textbox(label="Alternative Version 3", lines=4)
                opt_notes_md = gr.Markdown("")
                gr.Markdown("#### Recent Optimization Version History")
                opt_history_df = gr.Dataframe(
                    headers=["ID", "Created", "Mode", "Original", "Optimized"],
                    value=[
                        [v["id"], v["created_at"], v["mode"], v["original_prompt"][:60], v["optimized_prompt"][:60]]
                        for v in svc.db.list_prompt_versions(20)
                    ],
                    interactive=False,
                )

            # 4. PROMPT COMPARISON
            with gr.Tab("Prompt Comparison", id="tab_comparison"):
                with gr.Row():
                    cmp_a = gr.Textbox(label="Prompt A", lines=4, placeholder="Enter Prompt A...")
                    cmp_b = gr.Textbox(label="Prompt B", lines=4, placeholder="Enter Prompt B...")
                    cmp_c = gr.Textbox(label="Prompt C (Optional)", lines=4, placeholder="Enter Prompt C (optional)...")
                with gr.Row():
                    cmp_category = gr.Dropdown(choices=PROMPT_CATEGORIES, value="General AI instructions", label="Category")
                    cmp_profile = gr.Dropdown(choices=list(SCORING_PROFILES.keys()), value="General-Purpose", label="Shared Scoring Profile")
                    cmp_btn = gr.Button("Compare Prompts", variant="primary")
                    cmp_fill_sample_btn = gr.Button("Fill Sample Data")
                cmp_rec_md = gr.Markdown("")
                with gr.Row():
                    cmp_bar_plot = gr.Plot(value=_empty_fig("Category Comparison", "Run a comparison to view category charts."))
                    cmp_radar_plot = gr.Plot(value=_empty_fig("Multi-Dimensional Profile", "Run a comparison to view radar profile."))
                cmp_table = gr.Dataframe(
                    headers=["Version", "Overall (/100)", "Strengths", "Weaknesses"],
                    interactive=False,
                    wrap=True,
                )

            # 5. PROMPT TEMPLATES
            with gr.Tab("Prompt Templates", id="tab_templates"):
                tpl_cat = gr.Dropdown(choices=["All", *PROMPT_CATEGORIES], value="All", label="Filter by Category")
                tpl_df = gr.Dataframe(
                    headers=["Title", "Category", "Profile", "Description", "Template"],
                    value=[[t["title"], t["category"], t["profile"], t["description"], t["template"]] for t in PROMPT_TEMPLATES],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    tpl_picker = gr.Dropdown(
                        choices=[t["title"] for t in PROMPT_TEMPLATES],
                        value=PROMPT_TEMPLATES[0]["title"],
                        label="Select Template",
                    )
                    tpl_load_btn = gr.Button("Load Template into Evaluator", variant="primary")

            # 6. PROMPT HISTORY
            with gr.Tab("Prompt History", id="tab_history"):
                with gr.Row():
                    hist_search = gr.Textbox(label="Search History", placeholder="Search prompt text...", scale=3)
                    hist_cat = gr.Dropdown(choices=["All", *PROMPT_CATEGORIES], value="All", label="Category", scale=1)
                    hist_fav_only = gr.Checkbox(label="Favorites Only", value=False)
                    hist_refresh_btn = gr.Button("Refresh")

                def _history_rows(search: str = "", cat: str = "All", fav: bool = False):
                    rows = svc.db.list_evaluations(search=search, category=cat, favorites_only=fav)
                    return [
                        [
                            r["id"],
                            r["created_at"],
                            r["category"],
                            r["profile"],
                            r["overall_score"],
                            "★" if r["is_favorite"] else "-",
                            r["prompt_text"][:80],
                        ]
                        for r in rows
                    ]

                hist_df = gr.Dataframe(
                    headers=["ID", "Created (UTC)", "Category", "Profile", "Score", "Fav", "Prompt"],
                    value=_history_rows(),
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    hist_id = gr.Number(label="Selected Evaluation ID", precision=0, value=None)
                    hist_load_btn = gr.Button("Load into Evaluator", variant="primary")
                    hist_fav_btn = gr.Button("Toggle Favorite")
                    hist_del_btn = gr.Button("Delete", variant="stop")
                    hist_export_btn = gr.Button("Export CSV")
                hist_dl_btn = gr.DownloadButton(label="Download Evaluations CSV", visible=False)
                hist_status = gr.Markdown("")

            # 7. ANALYTICS
            with gr.Tab("Analytics", id="tab_analytics"):
                ana_refresh_btn = gr.Button("Refresh Analytics")
                with gr.Row():
                    ana_trend_plot = gr.Plot(value=svc.analytics.build_score_trend_chart())
                    ana_cat_plot = gr.Plot(value=svc.analytics.build_category_average_chart())

            # 8. SETTINGS
            with gr.Tab("Settings", id="tab_settings"):
                with gr.Row():
                    set_model = gr.Dropdown(
                        choices=DEFAULT_TEXT_MODELS,
                        value=settings.get("gemini_model", "gemini-3.5-flash-lite"),
                        allow_custom_value=True,
                        label="Gemini Model",
                    )
                    set_profile = gr.Dropdown(
                        choices=list(SCORING_PROFILES.keys()),
                        value=settings.get("default_profile", "General-Purpose"),
                        label="Default Scoring Profile",
                    )
                    set_cat = gr.Dropdown(
                        choices=PROMPT_CATEGORIES,
                        value=settings.get("default_category", "General AI instructions"),
                        label="Default Category",
                    )
                with gr.Row():
                    set_save_btn = gr.Button("Save Settings", variant="primary")
                    set_test_btn = gr.Button("Test Gemini API & Discover Models")
                set_status = gr.Markdown("")
                gr.Markdown(
                    f"### Storage Configuration\n"
                    f"- **SQLite DB:** `{svc.db.db_path}`\n"
                    f"- **Storage Note:** {svc.db.storage_note}"
                )

        # ==================================================================
        # EVENT WIRING
        # ==================================================================
        ov_go_eval.click(lambda: gr.Tabs(selected="tab_evaluator"), outputs=[main_tabs])
        ov_go_opt.click(lambda: gr.Tabs(selected="tab_optimizer"), outputs=[main_tabs])
        ov_go_cmp.click(lambda: gr.Tabs(selected="tab_comparison"), outputs=[main_tabs])
        ov_refresh.click(
            lambda: (_format_overview_md(svc), svc.analytics.build_score_trend_chart()),
            outputs=[ov_md, ov_trend],
        )

        def _run_evaluate(prompt: str, cat: str, prof: str):
            try:
                res = svc.evaluator.evaluate(prompt_text=prompt, category=cat, profile=prof)
            except (ValidationError, GeminiAPIError, ValueError) as exc:
                return (
                    None,
                    f"**Evaluation Error:** {exc}",
                    "<div class='score-card'>Evaluation could not complete.</div>",
                    "",
                    "",
                    gr.update(),
                )
            return (
                res.get("id"),
                f"Evaluated successfully using `{res['model_name']}` (Saved ID #{res.get('id')}).",
                _render_score_card_html(res),
                _format_evaluation_report(res),
                res["optimized_prompt"],
                _history_rows("", "All", False),
            )

        ev_btn.click(
            _run_evaluate,
            inputs=[ev_prompt, ev_category, ev_profile],
            outputs=[last_eval_id_state, ev_status, ev_score_html, ev_report_md, ev_optimized_box, hist_df],
        )

        def _toggle_eval_fav(eval_id: int | None):
            if not eval_id:
                return "Evaluate or load a prompt first."
            state = svc.db.toggle_favorite(int(eval_id))
            return f"{'★ Added' if state else 'Removed'} evaluation #{int(eval_id)} in Favorites."

        ev_fav_btn.click(_toggle_eval_fav, inputs=[last_eval_id_state], outputs=[ev_status])
        ev_send_opt_btn.click(
            lambda p, c: (p, c, gr.Tabs(selected="tab_optimizer")),
            inputs=[ev_prompt, ev_category],
            outputs=[opt_input, opt_category, main_tabs],
        )

        ev_fill_sample_btn.click(
            lambda: (
                "Act as a senior product marketing strategist. Write a 120-word launch email for our AI analytics platform targeting SaaS operations leads. Include 3 bulleted time-saving benefits and a clear low-friction CTA.",
                "Marketing content",
                "General-Purpose",
                "Sample prompt loaded into Evaluator.",
            ),
            outputs=[ev_prompt, ev_category, ev_profile, ev_status],
        )

        def _run_optimize(prompt: str, mode: str, cat: str):
            try:
                res = svc.optimizer.optimize(prompt_text=prompt, mode=mode, category=cat)
            except (ValidationError, GeminiAPIError) as exc:
                return "", "", "", "", f"**Optimization Error:** {exc}", "", gr.update()

            alts = res["alternative_versions"]
            notes = (
                f"**Preserved Intent:** {res['preserved_intent_note']}\n\n"
                "**Key Improvements:**\n" + "\n".join(f"- {k}" for k in res.get("key_changes", []))
            )
            vers = [
                [v["id"], v["created_at"], v["mode"], v["original_prompt"][:60], v["optimized_prompt"][:60]]
                for v in svc.db.list_prompt_versions(20)
            ]
            return (
                res["optimized_prompt"],
                alts[0],
                alts[1],
                alts[2],
                f"Optimized with `{res['model_name']}` (Version #{res['id']}).",
                notes,
                vers,
            )

        opt_btn.click(
            _run_optimize,
            inputs=[opt_input, opt_mode, opt_category],
            outputs=[opt_primary, opt_alt1, opt_alt2, opt_alt3, opt_status, opt_notes_md, opt_history_df],
        )

        opt_fill_sample_btn.click(
            lambda: (
                "Write a good product description for wireless headphones for runners.",
                "Make it more detailed",
                "Product descriptions",
                "Sample prompt loaded into Optimizer.",
            ),
            outputs=[opt_input, opt_mode, opt_category, opt_status],
        )

        def _run_compare(pa: str, pb: str, pc: str, cat: str, prof: str):
            try:
                comp = svc.comparator.compare(prompt_a=pa, prompt_b=pb, prompt_c=pc, category=cat, profile=prof)
            except (ValidationError, GeminiAPIError, ValueError) as exc:
                return (
                    f"**Comparison Error:** {exc}",
                    _empty_fig("Category Comparison", "Error"),
                    _empty_fig("Multi-Dimensional Profile", "Error"),
                    [],
                )
            bar_fig, radar_fig = svc.comparator.build_comparison_charts(comp)
            rows = [
                [
                    r["label"],
                    r["overall_score"],
                    "; ".join(r["strengths"][:2]),
                    "; ".join(r["weaknesses"][:2]),
                ]
                for r in comp["results"]
            ]
            rec_md = f"### Recommended: {comp['recommended_label']}\n{comp['explanation']}"
            return rec_md, bar_fig, radar_fig, rows

        cmp_btn.click(
            _run_compare,
            inputs=[cmp_a, cmp_b, cmp_c, cmp_category, cmp_profile],
            outputs=[cmp_rec_md, cmp_bar_plot, cmp_radar_plot, cmp_table],
        )

        cmp_fill_sample_btn.click(
            lambda: (
                "Write a marketing email about our new fitness app.",
                "Act as a growth copywriter. Write a 100-word launch email for busy professionals highlighting 15-minute guided workouts and a 14-day free trial CTA.",
                "Draft a warm, scannable launch email (<120 words) for our fitness app targeting remote workers, opening with a desk-fatigue hook and ending with a single trial button.",
                "Marketing content",
                "General-Purpose",
                "Sample Prompt A, B, and C loaded. Click **Compare Prompts**.",
            ),
            outputs=[cmp_a, cmp_b, cmp_c, cmp_category, cmp_profile, cmp_rec_md],
        )

        tpl_cat.change(
            lambda c: [[t["title"], t["category"], t["profile"], t["description"], t["template"]] for t in svc.templates.list_templates(c)],
            inputs=[tpl_cat],
            outputs=[tpl_df],
        )

        def _load_template(title: str):
            t = svc.templates.get_by_title(title)
            if not t:
                return gr.update(), gr.update(), gr.update(), gr.update()
            return t["template"], t["category"], t["profile"], gr.Tabs(selected="tab_evaluator")

        tpl_load_btn.click(
            _load_template,
            inputs=[tpl_picker],
            outputs=[ev_prompt, ev_category, ev_profile, main_tabs],
        )

        for trig in (hist_refresh_btn.click, hist_search.change, hist_cat.change, hist_fav_only.change):
            trig(_history_rows, inputs=[hist_search, hist_cat, hist_fav_only], outputs=[hist_df])

        def _select_hist_row(tbl, evt: gr.SelectData):
            try:
                idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                return int(tbl.iloc[idx, 0]) if hasattr(tbl, "iloc") else int(tbl[idx][0])
            except Exception:
                return None

        hist_df.select(_select_hist_row, inputs=[hist_df], outputs=[hist_id])

        def _load_hist_eval(eid: float | int | None):
            if not eid:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "Select an ID first."
            rec = svc.db.get_evaluation(int(eid))
            if not rec:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), f"ID #{int(eid)} not found."
            res = rec["result"]
            return (
                rec["id"],
                rec["prompt_text"],
                rec["category"],
                rec["profile"],
                _render_score_card_html(res),
                _format_evaluation_report(res),
                rec["optimized_prompt"],
                gr.Tabs(selected="tab_evaluator"),
            )

        hist_load_btn.click(
            _load_hist_eval,
            inputs=[hist_id],
            outputs=[last_eval_id_state, ev_prompt, ev_category, ev_profile, ev_score_html, ev_report_md, ev_optimized_box, main_tabs],
        )

        def _hist_toggle_fav(eid: float | int | None, s: str, c: str, f: bool):
            if not eid:
                return gr.update(), "Select an ID."
            st = svc.db.toggle_favorite(int(eid))
            return _history_rows(s, c, f), f"{'★ Favorited' if st else 'Unfavorited'} #{int(eid)}."

        hist_fav_btn.click(_hist_toggle_fav, inputs=[hist_id, hist_search, hist_cat, hist_fav_only], outputs=[hist_df, hist_status])

        def _hist_delete(eid: float | int | None, s: str, c: str, f: bool):
            if not eid:
                return gr.update(), "Select an ID."
            svc.db.delete_evaluation(int(eid))
            return _history_rows(s, c, f), f"Deleted evaluation #{int(eid)}."

        hist_del_btn.click(_hist_delete, inputs=[hist_id, hist_search, hist_cat, hist_fav_only], outputs=[hist_df, hist_status])

        def _hist_export(s: str, c: str, f: bool):
            path = svc.analytics.export_evaluations_csv(search=s, category=c, favorites_only=f)
            return gr.DownloadButton(label="Download Evaluations CSV", value=path, visible=True), f"Exported CSV to `{path}`."

        hist_export_btn.click(_hist_export, inputs=[hist_search, hist_cat, hist_fav_only], outputs=[hist_dl_btn, hist_status])

        ana_refresh_btn.click(
            lambda: (svc.analytics.build_score_trend_chart(), svc.analytics.build_category_average_chart()),
            outputs=[ana_trend_plot, ana_cat_plot],
        )

        def _save_settings(m: str, p: str, c: str):
            svc.db.update_settings({"gemini_model": m.strip(), "default_profile": p, "default_category": c})
            return f"Saved settings. Active model: `{m.strip()}`.", p, c

        set_save_btn.click(_save_settings, inputs=[set_model, set_profile, set_cat], outputs=[set_status, ev_profile, ev_category])

        def _test_api():
            try:
                res = svc.gemini.test_connection()
                choices = sorted(set([*DEFAULT_TEXT_MODELS, *res["models"]]))
                return res["message"], gr.Dropdown(choices=choices)
            except GeminiAPIError as exc:
                return f"**API Check Failed:** {exc}", gr.update()

        set_test_btn.click(_test_api, outputs=[set_status, set_model])

    return demo, svc


def launch_app() -> None:
    demo, _ = create_app()
    launch_kwargs: dict[str, Any] = {
        "server_name": os.getenv("GRADIO_SERVER_NAME") or "0.0.0.0",
        "server_port": int(os.getenv("GRADIO_SERVER_PORT") or "7860"),
    }
    if "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="emerald", secondary_hue="slate")
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_app()
