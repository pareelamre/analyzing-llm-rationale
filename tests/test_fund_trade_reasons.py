"""A trade's written reason must state the rule that opened it and say what speaks against it."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale import fund_notes  # noqa: E402
from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402

RULE = {"entry_z": 1.5, "exit_z": 0.5, "max_months": 24}


def rv_facts(**rv) -> dict[str, str]:
    view = {"rich": "WTI", "cheap": "Natural gas", "z": 1.157, "ratio": 32.0, "usual": 21.4,
            "backtest": {"trades": 19, "won": 0.9, "avg_return": 0.21}, **rv}
    return {f["label"]: f["value"] for f in orch._rv_facts({"key": "crude-natgas"}, {}, view, RULE, {})}


def order(*facts) -> dict:
    return {"purpose": "view", "side": "SHORT", "instrument": {"id": "mcx:COPPER", "label": "Copper"},
            "facts": [{"label": a, "value": b, "source": "test"} for a, b in facts]}


KB_AGAINST = ("knowledge base view", "World Bank forecasts imply copper/aluminium moving +3.2%: against buying aluminium")
KB_AGREES = ("knowledge base view", "World Bank forecasts imply zinc/lead moving -12.1%: agrees with buying lead")


class EntryRuleFact(unittest.TestCase):
    def test_a_pair_with_its_own_line_states_that_line(self):
        facts = rv_facts(entry_z=0.85)
        self.assertTrue(facts["entry rule"].startswith("|z| >= 0.85 "), facts["entry rule"])
        self.assertIn("from 1.5", facts["this pair's backtest"])  # the figures come from the wider line

    def test_other_pairs_state_the_shared_line(self):
        for facts in (rv_facts(entry_z=1.5), rv_facts()):
            self.assertTrue(facts["entry rule"].startswith("|z| >= 1.5 "))
            self.assertNotIn("from 1.5", facts["this pair's backtest"])


class NotesSayWhatIsAgainst(unittest.TestCase):
    def test_when_the_forecast_on_file_disagrees_the_fact_sheet_is_used_whatever_the_model_says(self):
        for text in ("Forecasts suggest the ratio will decrease.", "Analysts expect the ratio to decrease."):
            note = fund_notes.write_note(order(KB_AGAINST), lambda _, t=text: t)
            self.assertEqual(note["note_source"], "facts")
            self.assertIn("against buying aluminium", note["note"])

    def test_a_supporting_forecast_may_be_cited_and_adds_nothing(self):
        text = "World Bank forecasts agree with buying lead."
        self.assertEqual(fund_notes.write_note(order(KB_AGREES), lambda _: text)["note"], text)

    def test_a_spread_the_fund_model_values_below_cost_says_so(self):
        fact = orch.below_cost_fact(1467.49, 1500.27)
        self.assertEqual(fact["label"], fund_notes.AGAINST)
        note = fund_notes.write_note(order((fact["label"], fact["value"])), lambda _: "Sells a Bank Nifty spread.")
        self.assertIn("2.2% less than it costs", note["note"])
        self.assertIsNone(orch.below_cost_fact(1510.0, 1500.27))


if __name__ == "__main__":
    unittest.main()
