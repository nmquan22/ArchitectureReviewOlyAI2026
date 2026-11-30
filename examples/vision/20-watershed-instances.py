import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
y,x=np.ogrid[:64,:64]
mask=((x-24)**2+(y-32)**2<16**2)|((x-42)**2+(y-32)**2<16**2)
distance=ndi.distance_transform_edt(mask)
peaks=peak_local_max(distance,min_distance=10,labels=mask)
seed=np.zeros_like(mask,dtype=bool); seed[tuple(peaks.T)]=True
markers,_=ndi.label(seed)
instances=watershed(-distance,markers,mask=mask)
assert instances.max()>=2
print('components',ndi.label(mask)[1],'watershed instances',instances.max())
