import urllib.request
import gzip
import os

os.makedirs('data', exist_ok=True)

files = [
    'train-images-idx3-ubyte.gz',
    'train-labels-idx1-ubyte.gz',
    't10k-images-idx3-ubyte.gz',
    't10k-labels-idx1-ubyte.gz'
]

base_url = 'http://yann.lecun.com/exdb/mnist/'

for f in files:
    print(f'Downloading {f}')
    try:
        urllib.request.urlretrieve(base_url + f, f'data/{f}')
        with gzip.open(f'data/{f}', 'rb') as gz:
            with open(f'data/{f[:-3]}', 'wb') as out:
                out.write(gz.read())
        print(f'Extracted {f}')
    except Exception as e:
        print(f'Error downloading {f}: {e}')