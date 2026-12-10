"""Optional final evaluation, to be run only when the whole team freezes settings."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib,numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from threadpoolctl import threadpool_limits
from src.data import ROOT,load_official_test,ensure_splits,digest_file

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--confirm-team-final-evaluation',action='store_true')
 args=p.parse_args()
 if not args.confirm_team_final_evaluation:p.error('The test set stays sealed until the whole team freezes its settings.')
 output=ROOT/'outputs/final_test'
 if output.exists():raise SystemExit('Final-test folder already exists. The script refuses to repeat an evaluation.')
 model_path=ROOT/'outputs/pca_knn_model.joblib'
 bundle=joblib.load(model_path)
 _,_,manifest=ensure_splits()
 if bundle['training_indices_sha256']!=manifest['train_indices_sha256']:raise ValueError('Team training split has changed.')
 # Reserve the final-test directory before opening test_batch. No default command runs this script.
 output.mkdir(parents=True)
 (output/'evaluation_started.json').write_text(json.dumps({'model_sha256':digest_file(model_path),'configuration':bundle['configuration']},indent=2))
 with threadpool_limits(limits=2):
  images,y=load_official_test(allow_test=True)
  X=images.reshape(len(images),-1).astype(np.float32)/255.0
  pred=bundle['knn'].predict(bundle['pca'].transform(X))
  metrics={'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),
           'model_sha256':digest_file(model_path),'training_indices_sha256':manifest['train_indices_sha256'],
           'refit_on_validation':False}
  pd.DataFrame({'sample_id':np.arange(len(y)),'y_true':y,'y_pred':pred}).to_csv(output/'knn_test_predictions.csv',index=False)
  np.save(output/'knn_test_confusion.npy',confusion_matrix(y,pred,labels=np.arange(10)))
  (output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
 print(json.dumps(metrics,indent=2))
