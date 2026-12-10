import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import ensure_splits
if __name__=='__main__':
 _,_,manifest=ensure_splits()
 print(json.dumps(manifest,indent=2))
