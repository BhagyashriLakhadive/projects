"""Execute the two notebooks. Use --direct in restricted environments without kernel sockets."""
from pathlib import Path
import argparse
import os
import contextlib
import io
import base64
import sys
import nbformat

ROOT=Path(__file__).resolve().parent
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")


def direct_execute(nb):
    """Execute ordinary Python cell source in order; capture real stdout, tables and plots.
    No notebook magics are used. This is not a notebook-kernel session, but all Python
    cells are executed and the resulting nbformat document is validated.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import IPython.display as ipdisplay
    ns={"__name__":"__main__"}
    count=0
    for cell in nb.cells:
        if cell.cell_type!="code":
            continue
        count+=1
        output=[]
        stream=io.StringIO()
        def flush():
            value=stream.getvalue()
            if value:
                output.append(nbformat.v4.new_output("stream",name="stdout",text=value))
                stream.seek(0);stream.truncate(0)
        def display(*values,**kwargs):
            flush()
            for value in values:
                data={"text/plain":repr(value)}
                if hasattr(value,"_repr_html_"):
                    html=value._repr_html_()
                    if html is not None:
                        data["text/html"]=html
                output.append(nbformat.v4.new_output("display_data",data=data,metadata={}))
        def show(*args,**kwargs):
            flush()
            for num in plt.get_fignums():
                fig=plt.figure(num)
                b=io.BytesIO()
                fig.savefig(b,format="png",dpi=110,bbox_inches="tight")
                output.append(nbformat.v4.new_output("display_data",data={
                    "image/png":base64.b64encode(b.getvalue()).decode("ascii"),
                    "text/plain":["Matplotlib figure"]},metadata={}))
                plt.close(fig)
        old_display,old_show=ipdisplay.display,plt.show
        try:
            ipdisplay.display=display
            plt.show=show
            # Notebook setup imports display; refresh the binding for each cell.
            if "display" in ns:
                ns["display"]=display
            with contextlib.redirect_stdout(stream):
                exec(compile(cell.source,f"cell_{count}","exec"),ns)
        finally:
            ipdisplay.display,plt.show=old_display,old_show
        flush()
        cell.execution_count=count
        cell.outputs=output
        print(f"  cell {count}: executed ({len(output)} outputs)",flush=True)
    return nb


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--direct",action="store_true",help="Socket-free ordinary Python cell execution")
    args=parser.parse_args()
    os.chdir(ROOT)
    for path in sorted((ROOT/"notebooks").glob("*.ipynb")):
        print(path.name,flush=True)
        nb=nbformat.read(path,as_version=4)
        if args.direct:
            nb=direct_execute(nb)
        else:
            from nbclient import NotebookClient
            NotebookClient(nb,timeout=1200,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
        nbformat.validate(nb)
        errors=[o for c in nb.cells if c.cell_type=="code" for o in c.get("outputs",[]) if o.output_type=="error"]
        if errors:
            raise RuntimeError(f"{path.name}: notebook errors")
        nbformat.write(nb,path)
        print(f"{path.name}: {sum(c.cell_type=='code' for c in nb.cells)} executed cells",flush=True)

if __name__=="__main__":
    main()
