import unittest
from unittest.mock import patch
import numpy as np
from sklearn.neighbors import KNeighborsClassifier,NearestNeighbors
from src.data import validate_partition,load_official_test,load_split,index_sha256
from src.pca_knn import vote_from_neighbors

class ProtocolTests(unittest.TestCase):
 def test_partition_accepts_exact_coverage(self):
  validate_partition(np.array([3,0,1,5]),np.array([2,4]),6)
 def test_partition_rejects_overlap_and_holes(self):
  with self.assertRaises(ValueError):validate_partition(np.array([0,1,2]),np.array([2,4,5]),6)
 def test_partition_rejects_noninteger_ids(self):
  with self.assertRaises(ValueError):validate_partition(np.array([0.,1.]),np.array([2.]),3)
 def test_index_fingerprint_includes_order(self):
  self.assertNotEqual(index_sha256([0,1,2]),index_sha256([2,1,0]))
 def test_test_guard_runs_before_any_data_access(self):
  with patch('src.data.download_cifar10') as downloader,patch('src.data._read_members') as reader:
   with self.assertRaises(PermissionError):load_official_test()
   downloader.assert_not_called();reader.assert_not_called()
 def test_shared_loader_rejects_test_split(self):
  with patch('src.data.load_official_train') as loader:
   with self.assertRaises(ValueError):load_split('test')
   loader.assert_not_called()
 def test_cached_neighbor_voting_matches_sklearn(self):
  X=np.array([[0.,0.],[0.,0.],[1.,1.],[3.,3.],[4.,2.]])
  y=np.array([1,0,2,3,1]);Q=np.array([[0.,0.],[.7,.9],[2.,2.],[3.,3.]])
  distances,indices=NearestNeighbors(n_neighbors=5,algorithm='brute').fit(X).kneighbors(Q)
  for k in [1,2,3,5]:
   for weights in ['uniform','distance']:
    expected=KNeighborsClassifier(n_neighbors=k,weights=weights,algorithm='brute').fit(X,y).predict(Q)
    got=vote_from_neighbors(y[indices],distances,k,weights)
    np.testing.assert_array_equal(got,expected)
 def test_unrecognized_weighting_rejected(self):
  with self.assertRaises(ValueError):vote_from_neighbors(np.zeros((2,2),dtype=int),np.ones((2,2)),2,'unknown')

if __name__=='__main__':unittest.main()
