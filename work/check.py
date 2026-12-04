
import torch
import numpy as np
import matplotlib
import sklearn
import nltk
import gensim
import transformers
import datasets

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

print("\nAll libraries imported successfully!")
