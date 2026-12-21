"""Deterministic functional checks of core behavior and saved outcomes."""
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd

from pnl_forecasting.financials import DRIVERS, LINES, reconcile, prepare_forecast, coherence_error
from pnl_forecasting.ingestion import normalize_filings, annualize, quarterly_history
from pnl_forecasting.synthetic import build_listed, build_private, make_filing, make_private_payload
from pnl_forecasting.pilot import forecast_model, IneligibleModel
from pnl_forecasting.peer_forecasting import feature_row, usable_size

ROOT=Path(__file__).resolve().parents[1]

class FinancialTests(unittest.TestCase):
    def setUp(self):
        self.row={"revenue":50,"cost_of_revenue":30,"cash_operating_expense":10,
                  "depreciation_amortization":1.5,"interest_expense":.8,"other_income_net":-.2,"tax_expense":1.5}
    def test_pnl_identities(self):
        pnl=reconcile(pd.DataFrame([self.row]))
        self.assertAlmostEqual(pnl.ebitda.iloc[0],10)
        self.assertAlmostEqual(pnl.net_profit.iloc[0],6)
        self.assertAlmostEqual(coherence_error(pnl),0)
    def test_net_losses_not_disguised(self):
        pnl=prepare_forecast(pd.DataFrame([{**self.row,"cost_of_revenue":70}]))
        self.assertLess(pnl.net_profit.iloc[0],0)
    def test_missing_metric_not_zero(self):
        with self.assertRaises(ValueError):
            reconcile(pd.DataFrame([{**self.row,"revenue":np.nan}]))
    def test_later_filing_excluded_and_revision_selected(self):
        p=pd.Period("2024",freq="Y-DEC")
        first=make_filing(p,self.row,"annual",revision=0,delay=30)
        second=make_filing(p,{**self.row,"revenue":55},"annual",revision=1,delay=60)
        late=make_filing(p,{**self.row,"revenue":999},"annual",revision=2,delay=300)
        c={"company_id":"SAMPLE","currency":"INR","unit":"million","filings":[first,second,late]}
        f,issues=normalize_filings(c,"2025-03-31")
        self.assertEqual(len(f),1);self.assertEqual(f.revenue.iloc[0],55)
        self.assertTrue(any(x["reason"]=="not_available_at_cutoff" for x in issues))
    def test_annual_and_four_quarters_not_double_counted(self):
        f=[make_filing(pd.Period(f"2024Q{q}",freq="Q-DEC"),{k:v/4 for k,v in self.row.items()},"quarterly") for q in range(1,5)]
        f.append(make_filing(pd.Period("2024",freq="Y-DEC"),self.row,"annual"))
        company={"company_id":"SAMPLE","currency":"INR","unit":"million","filings":f}
        data,_=normalize_filings(company,"2025-03-31")
        annual,issues=annualize(data)
        self.assertEqual(len(annual),1);self.assertAlmostEqual(annual.revenue.iloc[0],50)
        self.assertEqual(issues,[])
    def test_three_quarters_not_full_year(self):
        f=[make_filing(pd.Period(f"2024Q{q}",freq="Q-DEC"),self.row,"quarterly") for q in range(1,4)]
        data,_=normalize_filings({"company_id":"SAMPLE","currency":"INR","unit":"million","filings":f},"2025-03-31")
        annual,issues=annualize(data)
        self.assertTrue(annual.empty)
        self.assertEqual(issues[0]["reason"],"incomplete_quarters_not_annualized")
    def test_cumulative_rejected(self):
        f=make_filing(pd.Period("2024Q4",freq="Q-DEC"),self.row,"quarterly")
        f["is_cumulative"]=True
        data,issues=normalize_filings({"company_id":"SAMPLE","currency":"INR","unit":"million","filings":[f]},"2025-03-31")
        self.assertTrue(data.empty)
        self.assertIn("cumulative",issues[0]["reason"])

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        company=build_listed()[1]
        normalized,_=normalize_filings(company,"2025-03-31")
        cls.history=quarterly_history(normalized)
    def test_seasonal_naive_8(self):
        f,_=forecast_model("seasonal_naive",self.history,8)
        np.testing.assert_allclose(f.iloc[:4][DRIVERS],self.history.iloc[-4:][DRIVERS])
        self.assertLess(coherence_error(f),1e-8)
    def test_ets_coherent(self):
        f,_=forecast_model("holt_winters",self.history,8)
        self.assertEqual(f.shape,(8,12)); self.assertLess(coherence_error(f),1e-8)
    def test_var_insufficient_history_rejected(self):
        with self.assertRaises(IneligibleModel):
            forecast_model("var_2",self.history.iloc[:20],8)
    def test_var_actual_model(self):
        f,diag=forecast_model("var_1",self.history,8)
        self.assertTrue(diag["stable"]);self.assertEqual(len(f),8)
        self.assertLess(coherence_error(f),1e-8)
    def test_cold_start_feature_has_no_fabricated_history(self):
        empty=pd.DataFrame(columns=LINES)
        meta={"industry":"Services","employees":20,"age":4}
        f=feature_row(meta,empty,2024)
        self.assertEqual(f["history_count"],0);self.assertTrue(np.isnan(f["log_last_revenue"]))
        self.assertTrue(usable_size(meta));self.assertFalse(usable_size({"employees":None}))

class RecordedOutputTests(unittest.TestCase):
    def test_pilot_forecast_identity_and_horizon(self):
        forecast=pd.read_csv(ROOT/"outputs"/"pilot_forecasts.csv")
        self.assertEqual(forecast.company_id.nunique(),9)
        self.assertTrue(forecast.groupby("company_id").size().eq(8).all())
        self.assertLess(coherence_error(forecast),1e-7)
    def test_sparse_output_abstention_and_identity(self):
        audit=pd.read_csv(ROOT/"outputs"/"private_audit.csv").query("partition=='test'")
        records=pd.read_csv(ROOT/"outputs"/"private_predictions.csv")
        zero_anchor=audit.query("cohort=='no_size_anchor'")
        self.assertTrue(zero_anchor.status.eq("abstained").all())
        self.assertFalse(set(zero_anchor.company_id)&set(records.company_id))
        frame=records.rename(columns={f"predicted_{k}":k for k in LINES})
        self.assertLess(coherence_error(frame),1e-7)
        self.assertTrue(records.groupby("company_id").size().eq(2).all())
    def test_peer_financial_refinement_only_when_observed(self):
        audit=pd.read_csv(ROOT/"outputs"/"private_audit.csv").query("partition=='test'").query("status=='forecasted'")
        observed=audit.observed_annual_periods.gt(0)
        self.assertTrue(audit.loc[observed,"peer_source"].str.contains("observed_financial_neighbors").all())
        self.assertTrue((~audit.loc[~observed,"peer_source"].str.contains("observed_financial_neighbors")).all())
    def test_validation_policy_used_on_test(self):
        summary=json.loads((ROOT/"outputs"/"private_summary.json").read_text())
        rows=pd.read_csv(ROOT/"outputs"/"private_predictions.csv")
        self.assertTrue(rows.model.eq(rows.cohort.map(summary["cohort_model_selection"])).all())
        self.assertEqual(sum(summary["company_partitions"].values()),summary["synthetic_companies"])

if __name__=="__main__":
    unittest.main()
