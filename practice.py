import sys
import tiktoken

print(f"Python: {sys.version}")

# Check required packages
packages = ['torch', 'tiktoken', 'numpy', 'matplotlib']
missing = []
for pkg in packages:
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}")
    except ImportError:
        missing.append(pkg)
        print(f"  ✗ {pkg} — MISSING")

if missing:
    print(f"\nInstall missing: pip install {' '.join(missing)}")
else:
    print("\nAll deps OK. Ready to learn.")

# GPT-2 tokenizer (same family as GPT-3, GPT-4)
enc = tiktoken.get_encoding('gpt2')

text = "Hello, I am learning about Large Language Models!"
tokens = enc.encode(text)
print(f"Text:   {text}")
print(f"Tokens: {tokens}")
print(f"Count:  {len(tokens)} tokens for {len(text)} chars")

# Decode back
decoded = enc.decode(tokens)
print(f"Decode: {decoded}")


# Inspect each token individually
print("Token breakdown:")
for token_id in tokens:
    token_str = enc.decode([token_id])
    print(f"  {token_id:6d} → {repr(token_str)}")


    import torch

vocab_size = 50257   # GPT-2 vocabulary size
embed_dim  = 16      # small for demo (GPT-2 uses 768)

# Embedding table = learnable matrix [vocab_size x embed_dim]
embedding_layer = torch.nn.Embedding(vocab_size, embed_dim)

# Lookup embeddings for our tokens
token_ids = torch.tensor(tokens)
embeddings = embedding_layer(token_ids)

print(f"Input token IDs shape: {token_ids.shape}")
print(f"Output embeddings shape: {embeddings.shape}")
print(f"\nFirst token ({tokens[0]}) embedding (first 8 dims):")
print(embeddings[0, :8].detach().numpy().round(3))