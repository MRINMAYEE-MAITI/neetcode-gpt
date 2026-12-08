from typing import Dict, List, Tuple

class Solution:
    def build_vocab(self, text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
        # Return (stoi, itos) where:
        # - stoi maps each unique character to a unique integer (sorted alphabetically)
        # - itos is the reverse mapping (integer to character)
        vocab=sorted(set(text))
        stoi={char:idx for idx,char in enumerate(vocab,start=0)}
        itos = {v: k for k, v in stoi.items()}
        return (stoi,itos)

    def encode(self, text: str, stoi: Dict[str, int]) -> List[int]:
        # Convert a string to a list of integers using stoi mapping
        encoded=[]
        for char in text:
            encoded.append(stoi[char])
        return encoded

    def decode(self, ids: List[int], itos: Dict[int, str]) -> str:
        # Convert a list of integers back to a string using itos mapping
        decoded=""
        for char in ids:
            decoded+=(itos[char])
        return decoded
