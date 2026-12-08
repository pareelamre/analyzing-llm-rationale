import json
import subprocess
import unittest
from pathlib import Path


class FrontendCopyTests(unittest.TestCase):
    def test_trade_run_guard_targets_dom_that_actually_exists(self):
        # "Review Trade Run" silently did nothing for every user without a
        # connected exchange: openTradeModal's guard called openSidebar() and
        # reached for #tradingPanel, which the Settings-modal rework removed,
        # so it returned having shown nothing at all. The venue UI (and the
        # #venueErr slot it writes into) now live in the Settings modal's
        # connections section.
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        guard = index.split("async function openTradeModal(prefill) {", 1)[1].split(
            "const handoff = tradeRunHandoff(prefill);", 1
        )[0]

        self.assertIn("openSettingsModal('connections')", guard)
        self.assertNotIn("getElementById('tradingPanel')", guard)
        for element_id in ("settingsOverlay", "settingsSectionConnections", "venueErr"):
            self.assertIn(f'id="{element_id}"', index, f"missing #{element_id}")

    def test_edge_board_omits_paper_return_language(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        renderer = index.split("function renderEdgeBoard(d) {", 1)[1].split(
            "function _fmtDate", 1
        )[0]

        self.assertNotIn("paper pnl", renderer.lower())
        self.assertNotIn("paper trading", renderer.lower())
        self.assertNotIn("paper roi", renderer.lower())
        self.assertIn("live foresea forecasts", renderer.lower())
        self.assertNotIn("resolved markets", renderer.lower())

    def test_market_desk_and_radar_render_venue_fee_transparency(self):
        for path in ("frontend/index.html", "static/index.html"):
            index = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
            with self.subTest(file=path):
                self.assertIn(".eb-fee-pill.poly", index)
                self.assertIn(".eb-fee-pill.kalshi", index)
                self.assertIn("function _renderVenueWithFee(", index)
                self.assertIn("0% fee", index)
                self.assertIn("~1.75% fee", index)
                self.assertIn("_renderVenueWithFee(e.platform,", index)

    def test_edge_board_model_comparison_chart_tracks_scads_models(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")

        self.assertIn("const _MTM_MODEL_COLORS", index)
        self.assertIn("'scads-alias-code':", index)
        self.assertIn("'scads-alias-reasoning':", index)
        self.assertIn("'kimi-k3':", index)
        source = (
            Path(__file__).resolve().parents[1] / "frontend" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn("'qwen3-8-27b':", source)
        self.assertIn("'gemma-4-26b-a4b-it':", index)
        self.assertIn("raw.includes('kimi-k3')", index)
        # padR is derived from the head-bubble radius so the newest value is
        # never clipped at the right edge.
        self.assertIn("const padL = 60, padR = HEAD_R + 24, padT = 26", index)
        self.assertIn("legendRowH = 17", index)
        self.assertIn("data-eq-id", index)
        self.assertIn("const _equityChartStates = new Map()", index)
        self.assertIn("_attachEdgeBoardChartHovers(host)", index)

    def test_equity_chart_scales_and_bounds_head_bubbles(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        chart = index.split("function _equitySvg(", 1)[1].split(
            "function _attachEquityHover", 1
        )[0]

        # Responsive height, not a fixed px box that letterboxes when narrow.
        self.assertIn("height:auto", chart)
        # The chart grows to guarantee room for every head bubble rather than
        # dropping the ones that don't fit — this is the "I want all 17
        # bubbles" behaviour, not a fixed-height cap.
        self.assertIn("requiredHeadsHeight", chart)
        self.assertIn("H = padT + cH + padB", chart)
        self.assertNotIn("headCapacity", chart)
        self.assertNotIn("shownHeads", chart)
        # Headroom keeps extremes off the frame.
        self.assertIn("const headPad", chart)
        # One curve missing timestamps must not drop the whole chart to index mode.
        self.assertIn("const hasTimes = timedCurves.length > 0", chart)

    def test_edge_board_polling_survives_history_navigation(self):
        """applyHistoryState closes every overlay before re-opening the requested
        one; the re-open must restart polling rather than bail on the still-set
        `open` class, or the charts freeze."""
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")

        self.assertIn("function _startEdgeTimers()", index)
        self.assertIn("function _stopEdgeTimers()", index)
        opener = index.split("async function openEdgeBoard(", 1)[1].split(
            "function closeEdgeBoard(", 1
        )[0]
        self.assertIn("_startEdgeTimers()", opener)
        # The early-return path must still revive the timers.
        self.assertNotIn("if (ov.classList.contains('open')) return;", opener)
        closer = index.split("function closeEdgeBoard(", 1)[1].split(
            "function _ebAskQuestion", 1
        )[0]
        self.assertIn("seq !== _edgeOpenSeq", closer)

    def test_equity_tooltip_is_bounded(self):
        """A row-per-curve tooltip with ~17 models grows taller than the chart;
        the old code clamped only the top edge, so it ran off the bottom."""
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        hover = index.split("function _attachEquityHover(container) {", 1)[1].split(
            "function _attachEdgeBoardChartHovers", 1
        )[0]

        self.assertIn("TIP_MAX_ROWS", hover)
        self.assertIn("more</div>", hover)
        # Clamp against the measured box on both axes, not a hardcoded guess.
        self.assertIn("tip.offsetWidth", hover)
        self.assertIn("tip.offsetHeight", hover)
        self.assertIn("if (top + th > cr.height)", hover)
        self.assertNotIn("lft + 150 > container.offsetWidth", hover)

    def test_edge_board_refresh_rerenders_full_surface(self):

        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        refresher = index.split("async function refreshEdgeForecasts() {", 1)[1].split(
            "function _fmtEquityDate", 1
        )[0]

        self.assertIn("host.innerHTML = renderEdgeBoard(d)", refresher)
        self.assertIn("const previousPage = _ebPage", refresher)
        self.assertIn("_attachEdgeBoardChartHovers(host)", refresher)
        self.assertIn("refreshEdgePrices()", refresher)

    def test_edge_board_mobile_pull_to_refresh_reloads_at_scroll_top(self):
        root = Path(__file__).resolve().parents[1]
        index = (root / "frontend" / "index.html").read_text(encoding="utf-8")
        pull = index.split("function _installEdgeBoardPullToRefresh() {", 1)[1].split(
            "function _fmtEquityDate", 1
        )[0]
        self.assertIn("EDGE_PULL_REFRESH_THRESHOLD = 72", index)
        self.assertIn("host.scrollTop > 0", pull)
        self.assertIn("touchstart", pull)
        self.assertIn("touchmove", pull)
        self.assertIn("touchend", pull)
        self.assertIn("Release to refresh", pull)
        self.assertIn("window.location.reload()", pull)
        self.assertIn("{ passive: false }", pull)
        opener = index.split("async function openEdgeBoard(", 1)[1].split(
            "function closeEdgeBoard(", 1
        )[0]
        self.assertIn("_installEdgeBoardPullToRefresh()", opener)

    def test_edge_board_restores_scroll_after_screen_and_history_navigation(self):
        root = Path(__file__).resolve().parents[1]
        index = (root / "frontend" / "index.html").read_text(encoding="utf-8")

        self.assertIn("function _captureEdgeBoardScroll()", index)
        self.assertIn("function _restoreEdgeBoardScroll()", index)
        self.assertIn("function _installEdgeBoardScrollMemory()", index)
        self.assertIn("edgeScrollTop", index)
        self.assertIn("host.addEventListener('scroll'", index)

        opener = index.split("async function openEdgeBoard(", 1)[1].split(
            "function closeEdgeBoard(", 1
        )[0]
        self.assertIn("_installEdgeBoardScrollMemory()", opener)
        self.assertIn("_restoreEdgeBoardScroll()", opener)

        closer = index.split("function closeEdgeBoard(", 1)[1].split(
            "function _ebAskQuestion", 1
        )[0]
        self.assertIn("_saveEdgeBoardScrollToHistory()", closer)

        history = index.split("function applyHistoryState(state) {", 1)[1].split(
            "window.addEventListener('popstate'", 1
        )[0]
        self.assertIn("state?.edgeScrollTop", history)
        self.assertIn("_edgeBoardScrollTop = edgeScrollTop", history)

    def test_edge_board_strategy_chart_uses_compound_growth_curve(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn("function _ebPnlCurve(s)", index)

    def test_edge_board_equity_chart_insets_points_from_edges(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        renderer = index.split("function _equitySvg(", 1)[1].split(
            "function _attachEquityHover", 1
        )[0]

        self.assertIn("const pointInsetX", renderer)
        self.assertIn("const innerW", renderer)
        self.assertIn("padL + pointInsetX + ((t - tMin) / tSpan) * innerW", renderer)
        self.assertIn("pointInsetX, innerW", renderer)

    def test_edge_board_omits_mark_to_market_summary_cards(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")

        self.assertNotIn('id="eb-mtm-primary-v"', index)
        self.assertNotIn('id="eb-mtm-last-marked-v"', index)
        self.assertNotIn("Council account value", index)
        self.assertNotIn("cash + bid liquidation", index)
        self.assertNotIn("chart heartbeat", index)
        self.assertNotIn("SCADS + baseline", index)

    def test_server_compact_pnl_strategy_preserves_growth_curve_ts(self):
        from analyzing_llm_rationale.server import _compact_pnl_strategy
        strategy = {
            "n_bets": 5,
            "roi": 0.1,
            "growth_curve": [10000, 10500],
            "growth_curve_ts": ["2026-06-01T00:00:00+00:00", "2026-06-02T00:00:00+00:00"],
            "equity_curve": [0, 500],
            "equity_curve_ts": ["2026-06-01T00:00:00+00:00", "2026-06-02T00:00:00+00:00"],
        }
        compact = _compact_pnl_strategy(strategy)
        self.assertIn("growth_curve_ts", compact)
        self.assertEqual(len(compact["growth_curve"]), len(compact["growth_curve_ts"]))

    def test_server_compact_mtm_rows_preserve_risk_stats(self):
        from analyzing_llm_rationale.server import _compact_mark_to_market_by_model

        compact = _compact_mark_to_market_by_model([{
            "model": "test-model",
            "sharpe": 1.25,
            "max_drawdown": 0.12,
            "account": {"account_value": 10_000.0, "value_curve": []},
        }])

        self.assertEqual(compact[0]["sharpe"], 1.25)
        self.assertEqual(compact[0]["max_drawdown"], 0.12)

    def test_equity_hover_uses_per_curve_points_length_in_index_mode(self):
        index = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        hover = index.split("function _attachEquityHover(container) {", 1)[1].split(
            "function _attachEdgeBoardChartHovers", 1
        )[0]

        self.assertIn("const cLen = c.points ? c.points.length : 0;", hover)
        self.assertIn("idx = Math.max(0, Math.min(cLen - 1, Math.round(frac * (cLen - 1))));", hover)


class AgentTradingBoardFrontendTests(unittest.TestCase):
    """The agentic shadow-trading page (Milestone 2) -- checked against both
    frontend/index.html (source) and static/index.html (served copy), since
    they're kept in sync by hand and have previously drifted."""

    def _both(self):
        root = Path(__file__).resolve().parents[1]
        return {
            "frontend": (root / "frontend" / "index.html").read_text(encoding="utf-8"),
            "static": (root / "static" / "index.html").read_text(encoding="utf-8"),
        }

    def test_no_dedicated_agentic_nav_entry_point_left(self):
        # The agentic board lives inside the Edge board's "Agentic" tab, not a
        # standalone overlay or its own side-nav link -- Edge board's existing
        # nav button is the only way in now (user-requested: a separate
        # "Agentic trading" side-nav entry was redundant with it).
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertNotIn("openAgentTradingBoard", index)
                self.assertNotIn("Agentic trading", index)
                self.assertNotIn('id="agentTradingOverlay"', index)
                self.assertNotIn('id="agentTradingBody"', index)
                self.assertNotIn("closeAgentTradingBoard", index)

    def test_shadow_only_banner_is_unconditional_not_derived_from_fetched_data(self):
        # The safety banner must be a literal string baked into every render
        # path (including the loading/error states), never something read off
        # the fetched payload -- a compromised or stale artifact must not be
        # able to make this text disappear.
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1
                )[0]
                self.assertIn("Shadow / paper trading only", renderer)

    def test_agentic_feed_has_a_per_model_latest_thesis_fallback(self):
        # The server's frontend build emits static/index.html at image-build
        # time. This is a source-level renderer contract, so do not require a
        # locally generated artifact to be committed alongside source.
        index = self._both()["frontend"]
        renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
            "async function removePersonalLedgerEntry", 1
        )[0]
        self.assertIn("const latestTheses = d.latest_theses || {};", renderer)
        self.assertIn("const modelHealth = d.model_health || {};", renderer)
        self.assertIn("Cycle completed · no trade", renderer)
        self.assertIn("Last completed cycle", renderer)
        self.assertIn("Retryable provider error", renderer)
        self.assertIn("Provider paused", renderer)
        self.assertIn("No cycle record", renderer)
        self.assertIn("const operationalHealth = d?.operational_health || {};", renderer)
        self.assertIn("Retryable provider errors:", renderer)
        self.assertIn("Provider-paused cycles:", renderer)
        self.assertIn("Last worker attempt", renderer)
        self.assertIn("latestTheses[activeFilter]", renderer)
        self.assertIn("No published thesis for", renderer)
        self.assertNotIn("retiredTableRows", renderer)
        self.assertNotIn("Retired models · read-only archived records", renderer)
        self.assertNotIn("Loading archived paper-trading records", renderer)
        self.assertNotIn("Final archived shadow-account book value", renderer)
        self.assertNotIn("Retired model audit trail", renderer)
        self.assertIn("<tbody>${tableRows}</tbody>", renderer)
        self.assertIn("const banner = ", renderer)
        # Present in the loading and error early-return branches too.
        self.assertIn("host.innerHTML = `${banner}<p", renderer)

    def test_agentic_selected_model_surfaces_outcome_scored_forecast_learning(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1
                )[0]
                self.assertIn("const forecastLearning = d.forecast_learning || {};", renderer)
                self.assertIn("_agentForecastLearningSummary", index)
                self.assertIn("Brier score", index)
                self.assertIn("waiting for final market resolution", index)
                self.assertIn("Weather calibration", index)
                self.assertIn("Weather lane", index)

    def test_equity_curve_head_bubbles_show_the_model_abbreviation_not_a_boolean(self):
        # Each curve's end-of-line bubble renders String(curve.head) as its
        # label (see _equitySvg) -- a literal `head: true` on the curve object
        # renders as the text "true" on every bubble instead of the model's
        # short abbreviation (e.g. "COD", "L33").
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1
                )[0]
                self.assertIn("head: _ebModelHead(row.agent_id)", renderer)
                self.assertNotIn("head: true", renderer)

    def test_fetches_the_dedicated_board_endpoint(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                loader = index.split("async function loadAgentTradingSection() {", 1)[1].split(
                    "function _agentTradingActivityLine", 1
                )[0]
                self.assertIn("_liveJsonFetch('/agent-trading/board')", loader)
        loader = self._both()["frontend"].split("async function loadAgentTradingSection() {", 1)[1].split(
            "function _agentTradingActivityLine", 1
        )[0]
        self.assertIn("_agentTradingRequest", loader)
        self.assertIn("_agentTradingCachedBoard", loader)
        self.assertIn("_agentTradingBoardSignature", loader)

    def test_agentic_renderer_has_curve_feed_and_offscreen_rendering_budgets(self):
        # The API has matching response budgets. Keep a source-level backstop
        # here for stale/cached API payloads and make off-screen thesis cards
        # cheap to lay out as the transparency feed grows.
        index = self._both()["frontend"]
        renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
            "async function removePersonalLedgerEntry", 1
        )[0]
        self.assertIn("const AGENTIC_RENDER_MAX_CURVE_POINTS = 160;", index)
        self.assertIn("const AGENTIC_RENDER_MAX_ACTIVITY_ITEMS = 30;", index)
        self.assertIn("function _sampleAgenticCurvePoints", index)
        self.assertGreaterEqual(renderer.count("_sampleAgenticCurvePoints("), 2)
        self.assertIn("filteredActivity.slice(0, AGENTIC_RENDER_MAX_ACTIVITY_ITEMS)", renderer)
        self.assertIn("content-visibility: auto", index)
        self.assertIn("contain-intrinsic-size: auto 320px", index)

    def test_agentic_thesis_cards_hide_legacy_na_placeholders(self):
        index = self._both()["frontend"]
        formatter = index.split("function _thesisBulletForDisplay(rawBullet) {", 1)[1].split(
            "function _formatThesisHtml", 1
        )[0]
        self.assertIn("unavailableComparison", formatter)
        self.assertIn("not assessed", formatter)
        self.assertIn("visibleBlocks", index)

    def test_agentic_open_positions_do_not_display_missing_marks_as_zero_pnl(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                positions = index.split("const posTableLines = openPos.map(p => {", 1)[1].split("</tr>`;", 1)[0]
                self.assertIn("hasExecutableMark", positions)
                self.assertIn("hasUnrealizedPnl", positions)
                self.assertIn("No executable bid is currently available", positions)
                self.assertNotIn("Number(p.unrealized_pnl) || 0", positions)
                self.assertIn("p.ticker || p.ident", positions)
                self.assertIn("_agenticMarketUrl", positions)
                self.assertIn("noopener noreferrer", positions)
                self.assertIn('data-label="Unrealized P&amp;L"', positions)

    def test_agentic_ledger_becomes_readable_cards_on_narrow_screens(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn("agentic-table-wrap", index)
                self.assertIn("agentic-positions-table", index)
                self.assertIn("@media (max-width: 720px)", index)
                self.assertIn("content: attr(data-label)", index)
                self.assertNotIn(".agentic-table { margin: 0; min-width: 720px; }", index)
                self.assertNotIn(".agentic-table-wrap { overflow-x: auto; }", index)

    def test_agentic_ledger_omits_the_ambiguous_eligibility_column(self):
        renderer = self._both()["frontend"].split("function renderAgentTradingBoard(d) {", 1)[1].split(
            "async function removePersonalLedgerEntry", 1
        )[0]
        self.assertNotIn('data-label="Eligibility"', renderer)
        self.assertNotIn(">Eligible</th>", renderer)
        self.assertNotIn("const eligibility = d.eligibility", renderer)

    def test_foresea_mark_is_the_tab_icon(self):
        root = Path(__file__).resolve().parents[1]
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn('rel="icon" type="image/svg+xml" href="/static/foresea-mark.svg"', index)
        self.assertTrue((root / "frontend" / "public" / "foresea-mark.svg").is_file())
        self.assertTrue((root / "static" / "foresea-mark.svg").is_file())

    def test_agentic_pnl_discloses_unpriced_position_coverage(self):
        renderer = self._both()["frontend"].split("function renderAgentTradingBoard(d) {", 1)[1].split(
            "async function removePersonalLedgerEntry", 1
        )[0]
        self.assertIn("const markCoverage = row.mark_coverage || {};", renderer)
        self.assertIn("conservative $0 liquidation floor", renderer)
        self.assertIn("agentic-valuation-note", renderer)

    def test_agentic_positions_link_to_the_source_market(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                helper = index.split("function _agenticMarketUrl(platform, ident) {", 1)[1].split(
                    "// ── Lightweight", 1
                )[0]
                self.assertIn("polymarket.com/market", helper)
                self.assertIn("kalshi.com/markets", helper)
                self.assertIn("encodeURIComponent", helper)

    def test_agentic_thesis_cards_extract_reasoning_from_partial_json(self):
        index = self._both()["frontend"]
        extractor = index.split("function _extractThesisJsonField(raw", 1)[1].split(
            "function _cleanThesisText", 1
        )[0]
        self.assertIn("['final', 'thesis', 'thought']", extractor)
        self.assertIn("text.startsWith('{')", extractor)
        self.assertIn("JSON.parse", extractor)

    def test_agentic_thesis_cards_never_render_raw_react_envelopes(self):
        index = self._both()["frontend"]
        cleaner = index.split("function _cleanThesisText(raw) {", 1)[1].split(
            "function _thesisBulletForDisplay", 1
        )[0]
        self.assertIn("publishable final thesis", cleaner)
        self.assertIn('"action"', cleaner)

    def test_agentic_thesis_cards_render_clean_states_for_incomplete_cycles(self):
        index = self._both()["frontend"]
        formatter = index.split("function _formatThesisHtml(rawThesis) {", 1)[1].split(
            "function _toggleAgentPositions", 1
        )[0]
        self.assertIn("Research cycle incomplete", formatter)
        self.assertIn("Execution result unavailable", formatter)
        self.assertIn("agentic-thesis-state", index)

    def test_agentic_thesis_cards_hide_partial_markdown_and_explain_missing_edge(self):
        index = self._both()["frontend"]
        formatter = index.split("function _isThesisMarkupFragment(rawLine) {", 1)[1].split(
            "function _toggleAgentPositions", 1
        )[0]
        self.assertIn("replace(/\\\\([*_`])/g, '$1')", formatter)
        self.assertIn("_isThesisMarkupFragment(bullet[1])", formatter)
        self.assertIn("_thesisSectionFallback(heading[1])", formatter)
        self.assertIn("#{2,6}", formatter)
        self.assertIn(
            "No model probability, executable market price, or edge was supplied for this cycle.",
            formatter,
        )

    def test_agentic_thesis_cards_render_five_level_edge_heading_without_dangling_markdown(self):
        source = self._both()["frontend"]
        formatter_start = source.index("function _extractThesisJsonField(")
        formatter_end = source.index("function _toggleAgentPositions", formatter_start)
        sample = """##### 2. Resolution Rules & Compliance Audit
- **Rules Verification**: No new contract assessed
- **Observation Window**: No new contract assessed

##### 3. Model Edge & Valuation
- \\*\\*
"""
        script = """
function escHtml(value) {
  return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
""" + source[formatter_start:formatter_end] + "\nprocess.stdout.write(_formatThesisHtml(" + json.dumps(sample) + "));"
        result = subprocess.run(
            ["node", "-e", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertIn("<h5>3. Model Edge &amp; Valuation</h5>", result.stdout)
        self.assertIn(
            "No model probability, executable market price, or edge was supplied for this cycle.",
            result.stdout,
        )
        self.assertNotIn("\\\\*\\\\*", result.stdout)

    def test_agentic_thesis_cards_linkify_cited_sources_without_trusting_them(self):
        # Theses cite their sources as bare URLs. Published, those should be
        # followable -- but the text is model output, so linkifying must not
        # become an injection route, and must not honour a javascript: scheme.
        source = self._both()["frontend"]
        formatter_start = source.index("function _extractThesisJsonField(")
        formatter_end = source.index("function _toggleAgentPositions", formatter_start)
        sample = """### Research Delta
- **New evidence**: analyst commentary. URLs: https://www.cnbc.com/2026/08/07/odds-the-fed-hikes.html and https://example.com/a?x=1&y=2
- **Markdown form**: [CNBC report](https://www.cnbc.com/markets)
- **Not a link**: javascript:alert(1)
- **Injection attempt**: <img src=x onerror=alert(1)>
- **Sentence end**: see https://example.com/story.
"""
        script = """
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
""" + source[formatter_start:formatter_end] + "\nprocess.stdout.write(_formatThesisHtml(" + json.dumps(sample) + "));"
        result = subprocess.run(
            ["node", "-e", script], check=True, capture_output=True, text=True, timeout=10,
        )
        out = result.stdout
        attrs = 'target="_blank" rel="noopener noreferrer nofollow"'
        # Bare URLs become real anchors, query strings intact.
        self.assertIn(
            f'<a href="https://www.cnbc.com/2026/08/07/odds-the-fed-hikes.html" {attrs}>', out)
        self.assertIn(f'<a href="https://example.com/a?x=1&amp;y=2" {attrs}>', out)
        # Markdown links keep their label rather than showing the raw target.
        self.assertIn(f'<a href="https://www.cnbc.com/markets" {attrs}>CNBC report</a>', out)
        # A trailing full stop is sentence punctuation, not part of the URL.
        self.assertIn(f'<a href="https://example.com/story" {attrs}>https://example.com/story</a>.', out)
        # Only http(s) is followable, and markup in the thesis stays inert.
        self.assertNotIn('href="javascript:', out)
        self.assertNotIn("<img", out)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", out)

    def test_agentic_thesis_cards_linkify_contracts_venues_and_sources(self):
        attrs = 'target="_blank" rel="noopener noreferrer nofollow"'
        for name, source in self._both().items():
            with self.subTest(build=name):
                self.assertIn(".agentic-contract-link", source)
                self.assertIn(".agentic-venue-link", source)

                formatter_start = source.index("function _extractThesisJsonField(")
                formatter_end = source.index("function _toggleAgentPositions", formatter_start)
                sample = """### 1. Decision & Execution
- **Market & Venue**: KXAGICO-COMP-26Q3 on Kalshi (DeepSeek V4)
- **Alt Market**: [russia-x-ukraine-ceasefire-agreement-by-october-31-2026] on [Polymarket]
- **Direct ticker citation**: KXAGICO-COMP-26Q3 was assessed.
- **Source citations**: See arena.ai and reports (The Verge) and (Reuters).
"""
                script = """
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
""" + source[formatter_start:formatter_end] + "\nprocess.stdout.write(_formatThesisHtml(" + json.dumps(sample) + "));"
                result = subprocess.run(
                    ["node", "-e", script], check=True, capture_output=True, text=True, timeout=10,
                )
                out = result.stdout
                self.assertIn(
                    f'<a href="https://kalshi.com/markets/kxagico" {attrs} class="agentic-contract-link" title="Open on Kalshi"><code>KXAGICO-COMP-26Q3</code></a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://kalshi.com" {attrs} class="agentic-venue-link">Kalshi</a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://polymarket.com/market/russia-x-ukraine-ceasefire-agreement-by-october-31-2026" {attrs} class="agentic-contract-link" title="Open on Polymarket"><code>russia-x-ukraine-ceasefire-agreement-by-october-31-2026</code></a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://polymarket.com" {attrs} class="agentic-venue-link">Polymarket</a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://arena.ai" {attrs}>arena.ai</a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://www.theverge.com" {attrs}>The Verge</a>',
                    out,
                )
                self.assertIn(
                    f'<a href="https://www.reuters.com" {attrs}>Reuters</a>',
                    out,
                )

    def test_agentic_thesis_cards_wrap_long_unbreakable_urls(self):
        # A Google News RSS link is one ~200-char token with no break
        # opportunity; without these the card overflows instead of wrapping.
        for name, index in self._both().items():
            with self.subTest(build=name):
                copy_rule = index.split(".agentic-thesis-copy {", 1)[1].split("}", 1)[0]
                self.assertIn("overflow-wrap: anywhere", copy_rule)
                li_rule = index.split(".agentic-thesis-copy li {", 1)[1].split("}", 1)[0]
                self.assertIn("min-width: 0", li_rule)

    def test_agentic_is_a_real_edge_board_tab(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn('data-eb-view="agentic">Agentic</button>', index)
                self.assertIn("['agentic', 'indices', 'pairs'].includes(view)", index)
                self.assertIn('id="eb-agentic-section"', index)
                # _ebSetView triggers the fetch when switching onto the tab.
                setview = index.split("function _ebSetView(view) {", 1)[1].split(
                    "function _equitySvg", 1
                )[0]
                self.assertIn("loadAgentTradingSection()", setview)

    def test_agentic_board_describes_the_single_on_device_agent(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                render = index.split("function renderAgentTradingBoard(d) {", 1)[1].split("\nasync function ", 1)[0]
                self.assertIn("Foresea's on-device model", render)
                self.assertIn('<h4 class="agentic-panel-title">Account value</h4>', render)
                for gone in ("SCADS-hosted models given real tool-use", "Kelly-sizing ledgers on the MTM tab",
                             '<div class="agentic-filterbar">', "${weatherOperationalSummary}"):
                    self.assertNotIn(gone, render)

    def test_mark_to_market_is_gone_from_the_edge_board(self):
        # The MTM tab was retired on 2026-11-08 (its data is archived in R2 under
        # archive/); an old /edge/mtm link lands on Prediction Markets.
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertNotIn('data-eb-view="mtm"', index)
                for gone in ("_renderMtmPage", "_mtmSizingMode", "data-mtm-sizing-mode", "eb-mtm-container"):
                    self.assertNotIn(gone, index)
                self.assertIn("document.addEventListener('click', _ebOnViewTabClick);", index)

    def test_indices_is_a_real_edge_board_tab_refreshed_like_agentic(self):
        # Like Agentic, the Indices data is not in the /edge-board payload, so every
        # place that repopulates Agentic after renderEdgeBoard() must do Indices too.
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn('data-eb-view="indices">Indices</button>', index)
                self.assertIn('id="eb-indices-section"', index)
                self.assertIn("/markets/index-forecast", index)
                self.assertEqual(
                    index.count("if (_ebView === 'agentic') loadAgentTradingSection();"),
                    index.count("if (_ebView === 'indices') loadIndexForecastSection();"),
                )

    def test_commodity_pairs_labels_explain_themselves_on_hover_focus_and_tap(self):
        # Touch screens never show a title attribute, and the signal tables scroll sideways in
        # a box that would clip a tooltip drawn inside it, so each label is a button driving
        # one floating tooltip positioned to the viewport.
        for name, index in self._both().items():
            with self.subTest(file=name):
                for label in ("Score", "Hedge", "Gap halves in", "Tied together?", "Back to usual", "Live", "Before live", "US 2011–26", "Result", "Return"):
                    self.assertIn(f"_cptTip('{label}'", index)
                self.assertIn('onmouseenter="_cptShowTip(this)"', index)
                self.assertIn('onfocus="_cptShowTip(this)"', index)
                self.assertIn('onclick="_cptToggleTip(this)"', index)
                self.assertIn("position: fixed", index.split(".cpt-tip-pop {", 1)[1].split("}", 1)[0])
                tip_fn = index.split("function _cptTip(", 1)[1].split("let _cptTipFor", 1)[0]
                self.assertIn("aria-label=", tip_fn)

    def test_index_forecast_labels_explain_themselves_like_the_pairs_board(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                render = index.split("function renderIndexForecast(", 1)[1].split("\nfunction ", 1)[0]
                # The track record table is drawn by its own function, so the index picker can redraw it.
                render += index.split("function _ixfRecordTable(", 1)[1].split("\nfunction ", 1)[0]
                for label in ("Close", "80% range", "Median", "Higher", "Chance of closing above", "Scored",
                              "In 80% range", "In 90% range", "vs EWMA", "Backtest 80%", "Backtest vs EWMA", "late"):
                    self.assertIn(f"_cptTip('{label}'", render)
                # The "late" badge used a title attribute, which touch screens never show.
                self.assertNotIn("title=", render)

    def test_index_track_record_reads_per_index_from_a_labelled_picker(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                table = index.split("function _ixfRecordTable(", 1)[1].split("\nfunction ", 1)[0]
                self.assertIn('<label for="ixfRecordPick">', table)
                self.assertIn('<select id="ixfRecordPick"', table)
                self.assertIn("All ten indices", table)
                self.assertIn("d.track_record?.by_index", table)
                self.assertIn("d.backtest?.by_index", table)
                # Only the record redraws, so the picker keeps focus; the choice survives reloads.
                setter = index.split("function _ixfSetRecordIndex(", 1)[1].split("\nfunction ", 1)[0]
                self.assertIn("getElementById('ixfRecord')", setter)
                self.assertIn("localStorage.setItem('ixfRecordIndex'", setter)

    def test_commodity_pairs_cards_explain_empty_live_signals_and_the_way_back_to_usual(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                render = index.split("function renderCommodityPairs(d) {", 1)[1].split("async function loadAgentTradingSection()", 1)[0]
                self.assertIn("Why live signals are 0.", render)
                self.assertIn("Before live tracking: the same rule replayed", render)
                self.assertIn("track_record?.live_since", render)
                back = index.split("function _cptBack(", 1)[1].split("function _cptCard(", 1)[0]
                self.assertIn("p.to_usual", back)
                self.assertIn("flat", back)
                hedge = index.split("function _cptHedge(", 1)[1].split("function _cptBack(", 1)[0]
                self.assertIn("per ${cur}100 of", hedge)
                # One currency on the whole board, dollar-priced pairs included.
                self.assertIn("const cur = '₹';", hedge)
                self.assertNotIn("'$'", hedge)

    def test_commodity_pairs_chart_labels_only_the_side_the_pair_is_on(self):
        # Labelling both halves put "Copper pricier" right after "Zinc is pricier than usual".
        for name, index in self._both().items():
            with self.subTest(file=name):
                spark = index.split("function _cptSpark(", 1)[1].split("function _cptSay(", 1)[0]
                self.assertNotIn("label(10, `${legs[0]} pricier`) + label(h - 3, `${legs[1]} pricier`)", spark)
                self.assertIn("label(up ? 10 : h - 3, side)", spark)
                self.assertIn('class="cpt-spark-note"', spark)

    def test_commodity_pairs_is_a_real_edge_board_tab_refreshed_like_agentic(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn('data-eb-view="pairs">Commodity Pairs</button>', index)
                self.assertIn('id="eb-pairs-section"', index)
                self.assertIn("/markets/commodity-pairs", index)
                self.assertEqual(
                    index.count("if (_ebView === 'agentic') loadAgentTradingSection();"),
                    index.count("if (_ebView === 'pairs') loadCommodityPairsSection();"),
                )

    def test_periodic_refresh_repopulates_the_agentic_tab(self):
        # Regression test: renderEdgeBoard() only ever emits a "Loading…"
        # placeholder for the Agentic tab (its data isn't part of the
        # /edge-board payload), and refreshEdgeForecasts()'s 5-minute poll
        # fully replaces #edgeBody via renderEdgeBoard() -- without this it
        # would wipe the tab back to that placeholder forever once it's the
        # active view.
        #
        # loadEdgeBoard() (the first-ever Edge board open) does NOT need the
        # same trigger: the Agentic tab button can't exist -- let alone be
        # clicked -- until renderEdgeBoard() has produced real markup at
        # least once, and that only happens after loadEdgeBoard()'s own
        # fetch resolves. So _ebView can't already be 'agentic' the first
        # time loadEdgeBoard() runs; adding the same trigger there would be
        # dead code (this was true before, and became load-bearing-false
        # once the side-nav shortcut that could open Edge board and
        # immediately switch tabs -- racing this same fetch -- was removed).
        for name, index in self._both().items():
            with self.subTest(file=name):
                refresher = index.split("async function refreshEdgeForecasts() {", 1)[1].split(
                    "function _fmtEquityDate", 1
                )[0]
                self.assertIn("if (_ebView === 'agentic') loadAgentTradingSection();", refresher)

    def test_leaderboard_and_activity_render_real_fields(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1
                )[0]
                self.assertIn("d.leaderboard", renderer)
                self.assertIn("d.equity_curves", renderer)
                self.assertIn("d.recent_activity", renderer)
                self.assertIn("row.win_rate", renderer)
                self.assertIn("row.realized_count", renderer)
                self.assertIn("Realized outcomes", renderer)
                self.assertIn("row.trade_count", renderer)
                self.assertIn("_equitySvg(curves", renderer)

    def test_dialog_brand_links_close_the_dialog_not_force_landing(self):
        # Regression: the "Foresea" brand link inside each overlay's header
        # called showLanding() unconditionally, so clicking it while signed
        # into the app (e.g. from the Edge board) yanked the user all the way
        # out to the marketing landing page instead of just closing the
        # dialog like the adjacent Close button does. Confirmed live before
        # the fix: currentView flipped from 'app' to 'landing' on click.
        overlays = [
            ("edgeOverlay", "closeEdgeBoard()"),
            ("watchOverlay", "closeWatchlistPage()"),
            ("ledgerOverlay", "closePersonalLedger()"),
        ]
        for name, index in self._both().items():
            with self.subTest(file=name):
                for overlay_id, close_call in overlays:
                    marker = f'id="{overlay_id}"'
                    self.assertIn(marker, index)
                    section = index.split(marker, 1)[1][:600]
                    brand_button = section.split("brand-home", 1)[1][:120]
                    self.assertIn(f'onclick="{close_call}"', brand_button)
                    self.assertNotIn("showLanding()", brand_button)

    def test_edge_board_load_failure_resets_the_loaded_flag_and_offers_retry(self):
        # Regression: edgeLoaded was set true before the fetch even started
        # and never reset on failure, so one transient /edge-board error
        # permanently stuck the whole edge board (all three tabs, including
        # Agentic) on "not available yet" for the rest of the page session --
        # neither closing/reopening the dialog nor switching tabs retried it,
        # only a hard page refresh recovered.
        for name, index in self._both().items():
            with self.subTest(file=name):
                loader = index.split("async function loadEdgeBoard() {", 1)[1].split(
                    "async function openWatchlistPage", 1
                )[0]
                catch_block = loader.split("} catch (e) {", 1)[1]
                self.assertIn("edgeLoaded = false", catch_block)
                self.assertIn("loadEdgeBoard();", catch_block)
                self.assertIn(">Retry<", catch_block)

    def test_the_landing_page_has_one_button_into_the_desk(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                landing = index.split('<section id="landingPage"', 1)[1].split('<div id="appShell"', 1)[0]
                self.assertEqual(landing.count('onclick="launchApp()"'), 1)
                self.assertIn(">Open the forecast desk</button>", landing)
                self.assertNotIn(">Open desk</button>", landing)

    def test_the_agentic_tab_shows_the_fund_once_it_has_published(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                loader = index.split("async function loadAgentTradingSection() {", 1)[1].split(
                    "function _extractThesisJsonField", 1)[0]
                # The fund is tried first; the single-agent board is the fallback.
                self.assertLess(loader.index("'/fund/board'"), loader.index("'/agent-trading/board'"))
                self.assertIn("fund.nav_usd != null", loader)
                renderer = index.split("function renderFundBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1)[0]
                for section in ("Holdings", "Who made the money", "Trades and their reasons", "Shadow analysts",
                                "Passed on this cycle"):
                    self.assertIn(section, renderer)
                self.assertIn("escHtml(t.note || '')", renderer)
                # The side and the market name read as separate items.
                self.assertIn("${escHtml(FUND_SIDE_LABELS[t.side] || t.side || '')} · ${escHtml(_fundName(t))}", renderer)
                self.assertIn("Paper trading only.", renderer)
                self.assertIn("Checking, not blocking", renderer)

    def test_pair_cards_read_early_and_show_the_expected_return(self):
        # Owner, 2026-11-15: start with what we have; reads calibrate themselves as data comes in.
        for name, index in self._both().items():
            with self.subTest(file=name):
                card = index.split("function _cptCard(p, ctx) {", 1)[1].split("function _cptSignalTable", 1)[0]
                self.assertIn("const zWindow = Math.min(ctx.zWindow, Number(p.sessions) || ctx.zWindow);", card)
                self.assertIn("Early read on ${_cptPlural(Number(p.sessions), 'session')}", card)
                self.assertIn("_cptTip('Expected'", card)
                self.assertIn("<li><b>Expected:</b>", index)

    def test_the_fund_board_reads_cleanly(self):
        # Owner, 2026-11-13: the board's attribution and logs looked cluttered.
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderFundBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1)[0]
                # Holdings group by asset class; the analyst is a coloured tag, not a "Why 100%" column.
                self.assertIn('<tr class="fund-group">', renderer)
                self.assertNotIn("<th>Why</th>", renderer)
                self.assertIn("share != null && share < 0.995", index)
                # Transfers made together read as one entry; evidence folds away.
                self.assertIn("last.transfer && last.ts === t.ts", renderer)
                self.assertIn("fact${evidence.length === 1 ? '' : 's'} behind it", renderer)
                # Long "would trade" lists fold away, and identical skip reasons collapse to one line.
                self.assertIn("Would trade now (", renderer)
                self.assertIn("groups.get(reason).push(", renderer)
                self.assertIn("(timed out)", index)
                # The holdings table keeps its columns on a phone.
                self.assertNotIn("agentic-table fund-table", renderer)
                # Retired analysts are listed with why (owner, 2026-11-15).
                self.assertIn("(d.retired || []).map(r =>", renderer)
                # The scorecard (2026-11-16): one row per strategy with its status and size multiple,
                # and every idea tested and not funded, which replaces the separate retired list.
                self.assertIn('<h4 class="agentic-panel-title">Scorecard</h4>', renderer)
                self.assertIn("(card?.strategies || []).map(r =>", renderer)
                self.assertIn("Tested and not funded (", renderer)
                self.assertIn("const retired = tested ? '' :", renderer)
                self.assertIn(".fund-pill--proven", index)

    def test_track_record_is_off_the_site(self):
        # Retired 2026-11-08: the data stays at GET /track-record, the page,
        # landing stats, /track command and per-row skill labels are gone.
        for name, index in self._both().items():
            with self.subTest(file=name):
                for gone in ("openTrackRecord", "trackOverlay", "transparencyPerformancePanel",
                             "refreshTransparencyPanel", "cmd: '/track'", "Skill at this lead",
                             "_leadSkillState", "forecastDriftPanel", "Validated ${side}"):
                    self.assertNotIn(gone, index)
                self.assertIn("'/track': 'edge-landing'", index)
                self.assertIn("Foresea odds come from the on-device model (Qwen3.5-9B), refreshed nightly.", index)

    def test_foresea_odds_are_anchored_to_the_market(self):
        # 2026-11-11: the raw on-device model is worse than the market on Foresea's record, so the
        # board, landing table, /edge and watchlist headline the blend and show the model under it.
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn("_ebAnchor = d.anchor || null;", index)
                # One number per row (owner, 2026-11-11): the raw model is in the tooltip only.
                self.assertIn('<td class="eb-live-model"${oddsTitle}><span class="eb-live-foresea">${pct(view.p)}%</span></td>', index)
                self.assertNotIn("model ${pct(view.raw)}%</div>", index)
                self.assertIn("if (_ebAnchor && (status === 'genuine_candidate' || status === 'extreme_forecast')) return '';", index)
                self.assertIn("Foresea odds are the market price adjusted by the on-device model (Qwen3.5-9B)", index)
                self.assertIn("const odds = e.foresea_probability ?? e.model_probability;", index)
                self.assertIn("const odds = q.foresea ?? q.model;", index)
                self.assertIn("filtered.sort((a, b) => Math.abs(_foreseaView(b).edge) - Math.abs(_foreseaView(a).edge));", index)

    def test_agentic_section_error_state_offers_retry(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                renderer = index.split("function renderAgentTradingBoard(d) {", 1)[1].split(
                    "async function removePersonalLedgerEntry", 1
                )[0]
                error_branch = renderer.split("if (d && d.error) {", 1)[1][:400]
                self.assertIn("loadAgentTradingSection();", error_branch)
                self.assertIn(">Retry<", error_branch)

    def test_show_landing_cleans_boot_view_and_coordinates_motion(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                landing_fn = index.split("function showLanding({", 1)[1].split("function launchApp", 1)[0]
                self.assertIn("document.documentElement?.removeAttribute?.('data-boot-view');", landing_fn)
                self.assertIn("window.lenisInstance", landing_fn)
                self.assertIn("Motion.animate(landing", landing_fn)
                self.assertIn(".brand-home:hover", index)
                self.assertIn(".brand-home:active", index)


    def test_edge_board_and_track_record_motion_animate_guarded_when_elements_absent(self):
        # Regression: On views where .tr-stat is not present (such as /edge/agentic
        # and /edge/mtm, or when track record log/calib is empty), Motion.animate
        # with a selector string throws "No valid element provided" when 0 elements
        # match. The catch block caught this invariant error and displayed
        # "Edge board is not available yet. Retry".
        for name, index in self._both().items():
            with self.subTest(file=name):
                edge_loader = index.split("async function loadEdgeBoard() {", 1)[1].split(
                    "async function openWatchlistPage", 1
                )[0]
                self.assertIn("const stats = host.querySelectorAll('.tr-stat');", edge_loader)
                self.assertIn("if (stats.length) {", edge_loader)
                self.assertNotIn("Motion.animate('#edgeBody .tr-stat'", edge_loader)


    def test_manual_trade_input_and_board_support_decimal_contracts(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn('id="trQty" type="number" step="any" min="0.01"', index)
                self.assertNotIn('id="trQty" type="number" step="1"', index)
                self.assertIn("maximumFractionDigits: 2", index)

    def test_edge_board_validated_horizon_filter(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                self.assertIn("_ebHorizonFilter = 'all'", index)
                self.assertIn("function _onEbHorizonFilter(horizon)", index)
                self.assertIn('title="Markets closing 14–30 days from now">14–30d</button>', index)
                self.assertNotIn("(Validated)", index)
                self.assertIn("_ebHorizonFilter === '14_30d'", index)

    def test_landing_page_option_a_copy_and_watchlist_nav_removed(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                landing = index.split('<section id="landingPage"', 1)[1].split(
                    '<div id="appShell"', 1
                )[0]
                self.assertIn("Evidence-backed market intelligence", landing)
                self.assertIn("See where market odds and the evidence disagree.", landing)
                self.assertIn(
                    "Foresea reads live news and order books to estimate the real probability of an event, then puts its number next to the market price.",
                    landing,
                )
                self.assertIn("1. Read the evidence", landing)
                self.assertIn("2. Compare the price", landing)
                self.assertIn("3. Markets, indices, and commodity pairs", landing)
                self.assertNotIn("3. Test across prediction markets, indices, and commodity pairs", landing)
                self.assertIn("commodity spreads", landing)
                self.assertNotIn("cointegrated commodity spreads", landing)
                self.assertIn("openEdgeBoard({ panel: 'indices' })", landing)
                self.assertIn("openEdgeBoard({ panel: 'pairs' })", landing)
                for gone in (
                    "AI forecasts, scored in public",
                    "The intelligence layer for prediction markets.",
                    "Engineered for Prediction Calibration",
                    '<section class="landing-demo">',
                ):
                    self.assertNotIn(gone, landing)
                self.assertNotIn('onclick="openWatchlist()"', index)


    def test_the_landing_market_table_preserves_four_columns_on_mobile(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                # Ensure the mobile override does not crush the 4-column table into 2 columns,
                # which misaligns the 4 headers (Question, Crowd, Foresea, Signal) with data cells.
                self.assertNotIn(
                    ".market-table { grid-template-columns: 1fr 1fr; }",
                    index,
                )
                self.assertIn('<div class="market-table-wrap">', index)
                self.assertIn('.market-table-wrap {', index)

    def test_phones_do_not_pan_sideways(self):
        # Owner, 2026-12-08: the site did not work well on phones. At 375px the edge
        # board's market table was ~790px wide and dragged the whole board sideways,
        # the fund chart's text shrank to ~4px, and a long link in a forecast pushed
        # the chat sideways.
        for name, index in self._both().items():
            with self.subTest(build=name):
                self.assertIn('<table class="eb-table eb-markets-table">', index)
                self.assertIn('<td class="eb-lead-cell">${lead}</td></tr>', index)
                self.assertIn(".eb-markets-table > tbody > tr.eb-row { border-bottom", index)
                self.assertIn(".chat-md, .msg-user { overflow-wrap: break-word; }", index)
                self.assertIn("function _eqChartSize(W, H) {", index)
                self.assertIn("_equitySvg(curves, ..._eqChartSize(760, 300)", index)
                self.assertIn("label: 'Foresea Fund' }], ..._eqChartSize(760, 260)", index)
                self.assertIn(".market-table { min-width: 0; }", index)
                self.assertIn(
                    ".prompt-model-select, .auth-input, #feedbackMsg, #feedbackEmail { font-size: 16px !important; }",
                    index,
                )

    def test_the_landing_market_timestamps_are_dynamic(self):
        for name, index in self._both().items():
            with self.subTest(file=name):
                # "Updated Just Now" must not be hardcoded in the markup
                self.assertNotIn("Updated Just Now", index)
                self.assertIn('id="landingMarketStamp"', index)
                self.assertIn("_renderLandingMarketStamp", index)


if __name__ == "__main__":
    unittest.main()



