"""Execute notebook cells in-process (also works in restricted environments without Jupyter sockets)."""
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
p=Path('Wheat_Seeds_MLOps.ipynb')
nb=nbformat.read(p,as_version=4)
shell=InteractiveShell.instance()
count=0
for cell in nb.cells:
    if cell.cell_type!='code': continue
    count+=1; print('Executing cell',count,flush=True)
    with capture_output() as captured:
        result=shell.run_cell(cell.source,store_history=False)
    outputs=[]
    if captured.stdout: outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
    if captured.stderr: outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
    for rich in captured.outputs:
        outputs.append(nbformat.v4.new_output('display_data',data=rich.data,metadata=rich.metadata))
    cell.execution_count=count; cell.outputs=outputs
    nbformat.write(nb,p)
    if result.error_before_exec or result.error_in_exec:
        print(captured.stdout,captured.stderr,flush=True); raise result.error_before_exec or result.error_in_exec
    print('Completed cell',count,flush=True)
print('All cells successfully executed.')
