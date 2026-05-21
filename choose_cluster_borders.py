import numpy as np
import tqdm
import sys
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def find_centroid(data):
  return np.mean(data, axis=0)

def distance_to_centroid(data):
  centroid = find_centroid(data)
  return ((data - centroid)**2).sum(axis=1)

def find_furthest_points_idx(data, k, pca=True):
  if pca:
    data_sc = PCA().fit_transform(data)
    data_sc = StandardScaler().fit_transform(data_sc)
  else:
    data_sc = data
  dist = distance_to_centroid(data_sc)
  cands = dist.argsort()[::-1]
  if type(k) == int:
    return cands[:k]
  if 0. <= k <= 1.:
    k = int(len(data) * k)
    return cands[:k]

  raise ValueError('impossible k')


def choose_border_points(data, labels, k, pca=True):
  border = []
  labels_border = []
  for l in tqdm.tqdm(np.unique(labels)):
    data_cluster = data[labels==l]
    border_idx = find_furthest_points_idx(data_cluster, k, pca)
    
    border.append(data_cluster[border_idx])
    labels_border.extend([l] * len(border_idx))

  newdata = np.concatenate(border)
  return newdata, np.array(labels_border)
#/home/askogan_1/kog_env/russian_data/russian_holelit_cbow_newdata_R=100_n=1.npy
MAIN_PATH = '/home/askogan_1/'

language = 'english'

embedding = 'skipgram'
R = 100
n = 2

type_ = 'holelit' if n == 2 else 'words'
alg='kmeans'
labels_path = (MAIN_PATH + 'kog_env/labels/'+
                          language + '_kmeans_topology_' +
                          type_+ '_' +
                          embedding +
                          '_newlabels_R=' + str(R) +
                          '_n=' + str(n) +
                          '.txt')
print('labels path', labels_path, flush=True)
with open(labels_path) as file:
        array1d = [[float(digit) for digit in line.split()] for line in file]
labels = np.array(array1d[0])
    
data_path = (MAIN_PATH + 'kog_env/' +
                            language +'_data/' +
                            language + '_' +
                            type_+ '_' +
                            embedding +
                            '_newdata_'+
                            'R='+ str(R) + '_'+
                            'n=' + str(n) +'.npy')  
print('data  path', data_path, flush=True)

data = np.load(data_path)
data = np.unique(data, axis=0)

k = int(10_000 / len(np.unique(labels)))
print(k, 'samples from a cluster')

border, labels_border = choose_border_points(data, labels, k)


folder = (MAIN_PATH + 'new_topology_chunks/' + language +'_data/' +
                            language + '_' +
                            type_ + '_' +
                            embedding +
                            '_newdata_'+
                            'R='+ str(R) + '_'+
                            'n=' + str(n))
if not os.path.exists(folder):
    os.makedirs(folder)

print(folder, flush=True)


np.save(folder + '/borderchunk0.npy', border)
np.save(folder + '/borderchunk0_labels.npy', labels_border)



