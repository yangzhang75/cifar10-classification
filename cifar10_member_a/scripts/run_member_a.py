"""Run Member A's complete train/validation workflow from the project root."""
import sys,json,platform,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_limits
from src.data import ROOT,ensure_splits
from src.eda import run_eda
from src.pca_knn import tune_knn

if __name__=='__main__':
 with threadpool_limits(limits=2):
  _,_,manifest=ensure_splits()
  print('Team split:',manifest['n_training'],manifest['n_validation'],manifest['seed'],flush=True)
  print('Running training-only EDA...',flush=True)
  stats=run_eda()
  print('Training RGB mean:',stats['training_rgb_mean_0_to_1'],flush=True)
  result=tune_knn()
  versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','pandas','matplotlib','Pillow','joblib','threadpoolctl']}
  (ROOT/'outputs/environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':versions},indent=2)+'\n')
  (ROOT/'environment-lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n')
  print(json.dumps(result,indent=2),flush=True)
  print('Finished. Official test_batch has NOT been evaluated.',flush=True)
