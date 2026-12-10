"""Optional PyTorch adapter. Install requirements-torch.txt in the team's environment."""
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .data import DATA_ROOT, SPLIT_ROOT, load_official_train, ensure_splits

class CIFAR10Subset(Dataset):
    def __init__(self, split, transform=None, *, return_id=False,
                 data_root=DATA_ROOT, split_root=SPLIT_ROOT):
        if split not in {'train','val'}:
            raise ValueError("Use 'train' or 'val'; official test data remain sealed.")
        self.images, self.labels = load_official_train(data_root)
        tr, va, _ = ensure_splits(data_root, split_root)
        self.sample_ids = tr if split == 'train' else va
        self.transform, self.return_id = transform, return_id

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = int(self.sample_ids[index])
        image = self.images[sample_id]
        if self.transform is not None:
            features = self.transform(Image.fromarray(image))
        else:
            features = torch.from_numpy(np.array(image, copy=True)).permute(2,0,1).float()/255.0
        result = (features, int(self.labels[sample_id]))
        return result + (sample_id,) if self.return_id else result
