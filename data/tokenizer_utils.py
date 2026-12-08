from typing import List, Dict

class Solution:
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        # Tokenize each number using greedy left-to-right longest match.
        # Return a list of token lists showing how each number gets split.
        result=[]
        for number in numbers:
            number = str(number)
            tokens = []
            i = 0

            while i < len(number):
                for token in sorted(vocab, key=len, reverse=True):
                    if number.startswith(token, i):
                        tokens.append(token)
                        i += len(token)
                        break

            result.append(tokens)

        return result


    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        # Count how many tokens the text uses with greedy tokenization.
        # Use greedy left-to-right longest match.
        tokens = []
        i = 0
        while i < len(text):
            for token in sorted(vocab, key=len, reverse=True):
                if text.startswith(token, i):
                    tokens.append(token)
                    i+=len(token)
                    break
        return len(tokens)     

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        # Compute tokens-per-word ratio (fertility).
        # Higher = more expensive and less efficient.
        # Round to 4 decimal places.
        fertility=self.count_tokens(text,vocab)/len(text.split())
        return round(fertility,4)
