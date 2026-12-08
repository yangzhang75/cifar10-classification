"""Audit the delivered split and actual validation outputs without opening test data."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,joblib
from sklearn.metrics import accuracy_score,f1_score
from src.data import ROOT,load_official_train,ensure_splits,index_sha256

if __name__=='__main__':
 images,y=load_official_train()
 tr,va,manifest=ensure_splits()
 assert images.shape==(50000,32,32,3) and images.dtype==np.uint8
 assert len(tr)==40000 and len(va)==10000
 assert np.all(np.bincount(y[tr],minlength=10)==4000)
 assert np.all(np.bincount(y[va],minlength=10)==1000)
 assert not np.intersect1d(tr,va).size
 predictions=pd.read_csv(ROOT/'outputs/knn_validation_predictions.csv')
 assert np.array_equal(predictions.sample_id.to_numpy(),va)
 assert np.array_equal(predictions.y_true.to_numpy(),y[va])
 model=joblib.load(ROOT/'outputs/pca_knn_model.joblib')
 assert model['pca'].n_samples_==40000
 assert model['knn']._fit_X.shape[0]==40000
 assert model['training_indices_sha256']==index_sha256(tr)
 assert model['validation_indices_sha256']==index_sha256(va)
 assert np.array_equal(model['training_sample_ids'],tr)
 X=images[va[:64]].reshape(64,-1).astype(np.float32)/255
 pred=model['knn'].predict(model['pca'].transform(X))
 assert np.array_equal(pred,predictions.y_pred.to_numpy()[:64])
 selected=json.loads((ROOT/'outputs/knn_selected.json').read_text())
 assert not selected['test_evaluated']
 assert np.isclose(accuracy_score(predictions.y_true,predictions.y_pred),selected['configuration']['validation_accuracy'])
 assert np.isclose(f1_score(predictions.y_true,predictions.y_pred,average='macro'),selected['configuration']['validation_macro_f1'])
 search=pd.read_csv(ROOT/'outputs/knn_validation_search.csv')
 assert len(search)==24 and not search.isna().any().any()
 assert selected['configuration']['validation_accuracy']==search.validation_accuracy.max()
 assert not (ROOT/'outputs/final_test').exists()
 print('Real-data split, provenance, model reload, selected predictions, and validation metrics: PASS')
 print('No final-test evaluation artifacts exist.')
