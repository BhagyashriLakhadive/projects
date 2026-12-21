"""Run all six baseline demos and verify illustrative invariants."""
import json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROJECTS=["financial-forecasting-sentiment","demand-forecasting-inventory",
          "restaurant-pos-menu-engineering","retail-profitability-classification",
          "recruitment-rag-demo","document-onboarding-workflow-demo"]
def main():
    for name in PROJECTS:
        folder=ROOT/name
        proc=subprocess.run([sys.executable,"demo.py"],cwd=folder,capture_output=True,text=True,check=True)
        result=json.loads(proc.stdout)
        if name=="financial-forecasting-sentiment":
            assert all(v["mape_pct"]>=0 and v["rmse"]>=0 for v in result["models"].values())
        elif name=="demand-forecasting-inventory":
            assert all(v["rmse_units"]>=0 for v in result["models"].values())
        elif name=="restaurant-pos-menu-engineering":
            assert sum(result["menu_classes"].values())==8 and result["net_revenue"]>0
        elif name=="retail-profitability-classification":
            for v in result["models"].values():
                assert sum(map(sum,v["confusion_matrix"]))==result["test_rows"]
                assert 0<=v["accuracy"]<=1
        elif name=="recruitment-rag-demo":
            assert result["evidence"] and all("source" in d for d in result["evidence"])
        elif name=="document-onboarding-workflow-demo":
            assert result["record"]["status"]=="approved" and result["cross_client_read_denied"]
        print(f"PASS {name}")
        # Regenerate only on explicit request.
        if "--write-results" in sys.argv:
            (folder/"example_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()
