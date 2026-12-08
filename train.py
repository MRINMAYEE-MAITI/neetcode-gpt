import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # Train the GPT model using AdamW and cross_entropy loss.
        # For each epoch: seed with torch.manual_seed(epoch),
        # sample batches from data, run forward/backward, update weights.
        # Return the final loss rounded to 4 decimals.
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr)

        for epoch in range(epochs):
            data_len=len(data)
            torch.manual_seed(epoch)
            start_inds=torch.randint(0,data_len-context_length,(batch_size,))
            X=torch.stack([data[i:i+context_length] for i in start_inds])
            Y=torch.stack([data[i+1:i+context_length+1] for i in start_inds])
            logits=model(X)
            logits_flat = logits.view(batch_size*context_length, vocab_size)
            Y_flat = Y.view(batch_size*context_length)
            loss = F.cross_entropy(logits_flat, Y_flat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return round(loss.item(),4)
        




