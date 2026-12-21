"""Execute the portfolio workflows, preserving real code and outputs in notebooks.
Run from portfolio-case-studies: python validate_examples.py
"""
from pathlib import Path
import os,sys,json,io,base64,contextlib,subprocess,uuid,textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
PROJECTS=["restaurant-pos-menu-engineering","financial-forecasting-sentiment",
 "demand-forecasting-inventory","retail-profitability-classification",
 "recruitment-rag-demo","document-onboarding-workflow-demo","mis-predictive-analytics-dashboard"]

def execute(project):
    path=ROOT/project
    os.chdir(path);sys.path.insert(0,str(path))
    script=(path/"demo.py").read_text()
    cells=[];kind="code";lines=[]
    def flush():
        if lines and any(line.strip() for line in lines):
            source="".join(lines)
            if kind=="markdown":
                source="\n".join(line[2:] if line.startswith("# ") else line[1:] if line.startswith("#") else line for line in source.splitlines())
            cells.append({"cell_type":kind,"id":uuid.uuid5(uuid.NAMESPACE_URL,project+str(len(cells))).hex[:12],"metadata":{},"source":source.splitlines(keepends=True)})
        lines.clear()
    for line in script.splitlines(keepends=True):
        if line.startswith("# %%"):
            flush();kind="markdown" if "[markdown]" in line else "code"
        else:lines.append(line)
    flush()
    ns={"__name__":"__main__","__file__":str(path/"demo.py")}
    execution=0
    for cell in cells:
        if cell["cell_type"]!="code":continue
        execution+=1;stream=io.StringIO();outputs=[]
        def show(*args,**kwargs):
            for num in plt.get_fignums():
                figure=plt.figure(num);buf=io.BytesIO();figure.savefig(buf,format="png",dpi=75,bbox_inches="tight")
                outputs.append({"output_type":"display_data","data":{"image/png":base64.b64encode(buf.getvalue()).decode(),"text/plain":["Matplotlib figure"]},"metadata":{}})
                plt.close(figure)
        old_show=plt.show;plt.show=show
        try:
            with contextlib.redirect_stdout(stream):
                exec(compile("".join(cell["source"]),str(path/"demo.py"),"exec"),ns)
        finally:plt.show=old_show
        if stream.getvalue():outputs.insert(0,{"output_type":"stream","name":"stdout","text":stream.getvalue().splitlines(keepends=True)})
        cell["execution_count"]=execution;cell["outputs"]=outputs
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
              "language_info":{"name":"python","version":sys.version.split()[0]}},"nbformat":4,"nbformat_minor":5}
    (path/"walkthrough.ipynb").write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n")
    result=json.loads((path/"example_results.json").read_text())
    assert "data" in result and ("synthetic" in result["data"] or "fictional" in result["data"])
    print(project,":",execution,"executed code cells;",sum(len(c.get("outputs",[])) for c in cells),"outputs",flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:execute(sys.argv[1])
    else:
        for project in PROJECTS:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),project],check=True,cwd=ROOT)
        print("All seven notebooks executed successfully.")
