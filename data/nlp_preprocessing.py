import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        vocab=[]
        N=max(len(positive),len(negative))
        for sentence in positive+negative:
            vocab.extend(sentence.split())
        voc=sorted(set(vocab))
        word_to_id={word:idx for idx, word in enumerate(voc,start=1)}
        tensors=[]
        for sentence in positive+negative:
            ls=[]
            for word in sentence.split():
                ls.append(word_to_id[word])
            encoded=torch.tensor(ls)
            tensors.append(encoded)
        padded =nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)
        return padded
               
        


