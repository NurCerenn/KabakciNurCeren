# I really like the idea of transfer learning and I wanted to use it to overcome limitation 
# comes from my small AMP data. 
# here turn peptides into ESM-2 embeddings. 
# ESM-2 is A protein language model from Meta,
#  trained on ~65 million protein sequences by masking residues and predicting them.

# %% packages

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


# %%
# 6 layers, 8M parameters, 320 numbers per residue. The smallest ESM-2, chosen
# because it runs on a CPU in minutes.

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"


def load_esm(model_name=MODEL_NAME):
  
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@torch.no_grad()       
def embed_sequences(sequences, tokenizer, model, batch_size=32):
    """One 320-number vector per peptide.

    ESM-2 returns one vector per RESIDUE, so a 20-residue peptide comes back
    as 20 vectors and a 150-residue one as 150. A classifier needs a fixed
    size, so we average over the residues.

    Sequences are processed in length order so that each batch contains
    peptides of similar size and little padding is wasted.
    """
    sequences = list(sequences)
    width = model.config.hidden_size            # 320 for the 8M model
    embeddings = np.zeros((len(sequences), width), dtype=np.float32)

    order = np.argsort([len(s) for s in sequences])

    for start in range(0, len(order), batch_size):
        positions = order[start:start + batch_size]
        batch = [sequences[i] for i in positions]

        encoded = tokenizer(batch, return_tensors="pt", padding=True)
        output = model(**encoded).last_hidden_state   # (batch, tokens, 320)

        mask = encoded["attention_mask"].clone()
        token_counts = mask.sum(dim=1)
        mask[:, 0] = 0
        for row, count in enumerate(token_counts):
            mask[row, count - 1] = 0

        mask = mask.unsqueeze(-1)                       # (batch, tokens, 1)
        summed = (output * mask).sum(dim=1)             # (batch, 320)
        residue_counts = mask.sum(dim=1).clamp(min=1)   
        embeddings[positions] = (summed / residue_counts).numpy()

        done = min(start + batch_size, len(order))
        if (start // batch_size) % 25 == 0 or done == len(order):
            print(f"   embedded {done}/{len(order)}")

    return embeddings

# %%
