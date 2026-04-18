import torch
import os

file_path = 'input.txt'

if os.path.exists(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
else:
    text = "Fallback text if the file is missing..."
    print(f"Warning: '{file_path}' not found. Using fallback text.")

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Unique characters: {chars}")
print(f"Vocabulary size: {vocab_size}")

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
print(f"Data Shape: {data.shape}")

n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 256
chunk_size = 32

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_batch(split):
    data_set = train_data if split == 'train' else val_data

    ix = torch.randint(len(data_set) - block_size, (chunk_size,))

    x = torch.stack([data_set[i:i+block_size] for i in ix])
    y = torch.stack([data_set[i+1:i+block_size+1] for i in ix])

    x, y = x.to(device), y.to(device)
    return x,y

xb, yb = get_batch('train')
print("\n---Example Batch---")
print(f"Inputs (xb):\n{xb}")
print(f"Targets (yb):\n{yb}")