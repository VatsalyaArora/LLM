import torch
import os
import torch.nn as nn
from torch.nn import functional as F

from Vocalbary import vocab_size, get_batch, encode, decode, block_size
from Attention import MultiHeadAttention, FeedForward, Block

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

TRAIN_MODE = False

n_embd = 384
n_layers = 6
num_heads = 6

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        self.blocks = nn.Sequential(*[Block(n_embd, num_heads, block_size=block_size) for _ in range(n_layers)])

        self.ln_f = nn.LayerNorm(n_embd)
        self.ln_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T,device=device))

        x = tok_emb + pos_emb

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.ln_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
model = BigramLanguageModel(vocab_size)
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

if os.path.exists('myLLMmodel.pth'):
    checkpoint = torch.load('myLLMmodel.pth', map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    print("Weights Loaded Successfully!")
else:
    print("No saved model found. Starting training from scratch.")

if TRAIN_MODE:
    print("Starting training...") 

    for steps in range(10000):
        xb,yb = get_batch('train')
        xb, yb = xb.to(device), yb.to(device)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if steps % 500 == 0:
        checkpoint = {
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        torch.save(checkpoint, 'myLLMmodel.pth')
        print(f"Model Saved!")
        
    if steps % 100 == 0:
        print(f"Step {steps}: Loss {loss.item()}")

model.eval()    

print("\n" + "="*30)
print("LLM CHAT MODE (Type Exit to quit the chat)")
print("="*30)

while True:
    user_input = input("\n Enter the prompt: ")
    if user_input.lower() == "exit":
        print("Exiting chat mode. Goodbye!")
        break

    initial_context =  torch.tensor(encode(user_input), dtype=torch.long, device=device).unsqueeze(0)

    print("\nGenerating response...")

    generative_indices = model.generate(initial_context, max_new_tokens=200)[0].tolist()

    response = decode(generative_indices)

    print("-"*30)
    print(f"Response:\n{response}")
    print("-"*30)



