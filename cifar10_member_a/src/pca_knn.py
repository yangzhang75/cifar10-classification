"""PCA + kNN tuning on the shared validation set; no test access."""
from pathlib import Path
import json,time,platform
import numpy as np
import pandas as pd
import joblib,sklearn
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import ROOT,DATA_ROOT,SPLIT_ROOT,CLASS_NAMES,SEED,load_split,ensure_splits

def vote_from_neighbors(labels,distances,k,weights,n_classes=10):
    """Match sklearn's voting, including exact matches and smallest-label ties."""
    labels=labels[:,:k];distances=distances[:,:k]
    if weights=='uniform':
      vote_weights=np.ones_like(distances,dtype=float)
    elif weights=='distance':
      vote_weights=np.divide(1.0,distances,out=np.zeros_like(distances,dtype=float),where=distances!=0)
      zero=distances==0;has_zero=zero.any(axis=1)
      vote_weights[has_zero]=zero[has_zero]
    else:raise ValueError('Unknown neighbor weighting.')
    scores=np.stack([(vote_weights*(labels==c)).sum(axis=1) for c in range(n_classes)],axis=1)
    return scores.argmax(axis=1)

def tune_knn(data_root=DATA_ROOT,split_root=SPLIT_ROOT,output_dir=ROOT/'outputs',
             dimensions=(32,64,128),neighbors=(1,3,5,11),weights=('uniform','distance')):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/'figures').mkdir(exist_ok=True)
    Xtr,ytr,tr_ids=load_split('train',data_root,split_root,flatten=True,unit_scale=True)
    Xva,yva,va_ids=load_split('val',data_root,split_root,flatten=True,unit_scale=True)
    _,_,manifest=ensure_splits(data_root,split_root)
    results=[];best_key=None;best=None;best_pred=None;largest_pca=None
    for n_components in dimensions:
      start=time.perf_counter()
      pca=PCA(n_components=n_components,svd_solver='randomized',random_state=SEED,whiten=False)
      Ztr=pca.fit_transform(Xtr)
      Zva=pca.transform(Xva)
      pca_seconds=time.perf_counter()-start
      search=NearestNeighbors(n_neighbors=max(neighbors),algorithm='brute',metric='euclidean',n_jobs=2)
      search.fit(Ztr)
      query_start=time.perf_counter();dist,idx=search.kneighbors(Zva)
      query_seconds=time.perf_counter()-query_start
      neighbor_labels=ytr[idx]
      for k in neighbors:
       for weighting in weights:
        pred=vote_from_neighbors(neighbor_labels,dist,k,weighting)
        accuracy=float(accuracy_score(yva,pred))
        macro_f1=float(f1_score(yva,pred,average='macro'))
        row={'pca_components':int(n_components),'k':int(k),'weights':weighting,
             'validation_accuracy':accuracy,'validation_macro_f1':macro_f1,
             'retained_training_variance':float(pca.explained_variance_ratio_.sum()),
             'pca_fit_and_transform_seconds':pca_seconds,
             'shared_max_k_validation_query_seconds':query_seconds}
        results.append(row)
        key=(accuracy,macro_f1)
        if best_key is None or key>best_key:
          fitted=KNeighborsClassifier(n_neighbors=k,weights=weighting,algorithm='brute',metric='euclidean',n_jobs=2)
          fitted.fit(Ztr,ytr)
          best_key=key;best={'pca':pca,'knn':fitted,'configuration':row.copy(),
            'seed':SEED,'pixel_layout':'flattened NHWC RGB; float32 / 255',
            'training_indices_sha256':manifest['train_indices_sha256'],
            'validation_indices_sha256':manifest['validation_indices_sha256'],
            'training_sample_ids':tr_ids.copy(),'sklearn_version':sklearn.__version__}
          best_pred=pred.copy()
      largest_pca=pca if largest_pca is None or n_components>largest_pca.n_components else largest_pca
      pd.DataFrame(results).to_csv(output_dir/'knn_validation_search.csv',index=False)
      print(f'PCA {n_components}: variance={pca.explained_variance_ratio_.sum():.4f}; '
            f'PCA {pca_seconds:.1f}s; neighbor query {query_seconds:.1f}s; '
            f'best validation accuracy so far={best_key[0]:.4f}',flush=True)
    # Confirm the cached-neighbor optimization agrees with the selected sklearn model.
    check=best['knn'].predict(best['pca'].transform(Xva))
    if not np.array_equal(check,best_pred):raise AssertionError('Cached voting differs from sklearn predictions.')
    joblib.dump(best,output_dir/'pca_knn_model.joblib',compress=3)
    summary={'configuration':best['configuration'],'training_examples':len(ytr),
      'validation_examples':len(yva),'selected_using':'validation accuracy, macro-F1 tie-break',
      'test_evaluated':False,'sklearn_version':sklearn.__version__,
      'training_indices_sha256':manifest['train_indices_sha256'],
      'validation_indices_sha256':manifest['validation_indices_sha256']}
    (output_dir/'knn_selected.json').write_text(json.dumps(summary,indent=2)+'\n')
    pd.DataFrame({'sample_id':va_ids,'y_true':yva,'y_pred':best_pred}).to_csv(output_dir/'knn_validation_predictions.csv',index=False)
    report=classification_report(yva,best_pred,target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(output_dir/'knn_validation_classification_report.csv')
    cm=confusion_matrix(yva,best_pred,labels=np.arange(10))
    np.save(output_dir/'knn_validation_confusion.npy',cm)
    plot_results(pd.DataFrame(results),largest_pca,cm,data_root,split_root,best_pred,output_dir)
    return summary

def plot_results(table,pca,cm,data_root,split_root,pred,output_dir):
    figures=output_dir/'figures'
    fig,ax=plt.subplots(figsize=(7,4.1),dpi=180)
    for (k,weighting),part in table.groupby(['k','weights'],sort=True):
      ax.plot(part['pca_components'],part['validation_accuracy'],'o-' if weighting=='uniform' else 's--',
              label=f'k={k}, {weighting}',lw=1)
    ax.set_xlabel('PCA dimensions');ax.set_ylabel('Validation accuracy');ax.set_title('PCA + kNN validation comparison')
    ax.set_xticks(sorted(table.pca_components.unique()));ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'knn_validation_comparison.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,3.7),dpi=180)
    ax.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_))
    ax.set_xlabel('Number of principal components');ax.set_ylabel('Cumulative explained variance')
    ax.set_title('Training PCA explained variance');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'pca_explained_variance.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5.9),dpi=180)
    normalized=cm/cm.sum(axis=1,keepdims=True)
    im=ax.imshow(normalized,cmap='Blues',vmin=0,vmax=1)
    for i in range(10):
     for j in range(10):
      ax.text(j,i,f'{normalized[i,j]:.2f}',ha='center',va='center',fontsize=7,
              color='white' if normalized[i,j]>.5 else 'black')
    ax.set_xticks(range(10),CLASS_NAMES,rotation=45,ha='right');ax.set_yticks(range(10),CLASS_NAMES)
    ax.set_xlabel('Predicted label');ax.set_ylabel('True label');ax.set_title('Selected PCA + kNN: validation confusion matrix')
    fig.colorbar(im,ax=ax,fraction=.045);fig.tight_layout()
    fig.savefig(figures/'knn_validation_confusion.png',bbox_inches='tight');plt.close(fig)
    images,y,ids=load_split('val',data_root,split_root)
    mistakes=np.flatnonzero(y!=pred)[:12]
    fig,axes=plt.subplots(3,4,figsize=(8,6.3),dpi=180)
    for ax,index in zip(axes.flat,mistakes):
      ax.imshow(images[index],interpolation='nearest');ax.axis('off')
      ax.set_title(f'True: {CLASS_NAMES[y[index]]}\nPred: {CLASS_NAMES[pred[index]]}\nID: {ids[index]}',fontsize=8)
    for ax in axes.flat[len(mistakes):]:ax.axis('off')
    fig.suptitle('Validation errors in stored validation order',fontsize=12)
    fig.tight_layout();fig.savefig(figures/'knn_validation_errors.png',bbox_inches='tight');plt.close(fig)
