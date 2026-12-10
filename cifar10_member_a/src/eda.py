"""Training-only EDA and split-count figures for Member A's report section."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import DATA_ROOT,SPLIT_ROOT,ROOT,CLASS_NAMES,load_official_train,ensure_splits

def run_eda(data_root=DATA_ROOT,split_root=SPLIT_ROOT,output_dir=ROOT/'outputs'):
    output_dir=Path(output_dir);figures=output_dir/'figures';figures.mkdir(parents=True,exist_ok=True)
    images,y=load_official_train(data_root)
    tr,va,manifest=ensure_splits(data_root,split_root)
    train=images[tr]
    # Exact uint8 histograms avoid large float64 image copies.
    counts=np.stack([np.bincount(train[...,c].reshape(-1),minlength=256) for c in range(3)])
    values=np.arange(256)/255.0
    means=(counts*values).sum(axis=1)/counts.sum(axis=1)
    stds=np.sqrt((counts*values**2).sum(axis=1)/counts.sum(axis=1)-means**2)
    stats={
      'n_train':len(tr),'n_validation':len(va),'n_official_test_reserved':10000,
      'shape_per_image':[32,32,3],'features_when_flattened':3072,'raw_dtype':str(images.dtype),
      'training_pixel_min':int(train.min()),'training_pixel_max':int(train.max()),
      'training_rgb_mean_0_to_1':means.tolist(),'training_rgb_std_0_to_1':stds.tolist(),
      'training_class_counts':np.bincount(y[tr],minlength=10).tolist(),
      'validation_class_counts':np.bincount(y[va],minlength=10).tolist(),
      'index_overlap':int(len(np.intersect1d(tr,va))),
      'training_all_zero_images':int(np.all(train==0,axis=(1,2,3)).sum()),
      'test_batch_deserialized':False,
    }
    (output_dir/'eda_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    rng=np.random.RandomState(1234)
    fig,axes=plt.subplots(2,5,figsize=(8,3.8),dpi=180)
    for label,ax in enumerate(axes.flat):
      idx=int(rng.choice(tr[y[tr]==label]))
      ax.imshow(images[idx],interpolation='nearest');ax.axis('off')
      ax.set_title(CLASS_NAMES[label],fontsize=10)
    fig.suptitle('CIFAR-10: examples from the training subset',fontsize=12)
    fig.tight_layout();fig.savefig(figures/'training_examples.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5),dpi=180)
    positions=np.arange(10)
    ax.bar(positions-.18,stats['training_class_counts'],width=.36,label='Training')
    ax.bar(positions+.18,stats['validation_class_counts'],width=.36,label='Validation')
    ax.set_xticks(positions,CLASS_NAMES,rotation=25,ha='right');ax.set_ylabel('Number of images')
    ax.set_title('Class counts in the stored team split');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(figures/'class_distribution.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.3),dpi=180)
    for c,color in enumerate(['red','green','blue']):
      ax.plot(values,counts[c]/counts[c].sum(),color=color,label=color.capitalize(),lw=1.2)
    ax.set_xlabel('Pixel intensity / 255');ax.set_ylabel('Relative frequency')
    ax.set_title('RGB intensity distribution: training subset only');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'training_rgb_distribution.png',bbox_inches='tight');plt.close(fig)
    return stats
