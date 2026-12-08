from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        chars=list(corpus)
        merges = []
        for _ in range(num_merges):
            dct = {}

            for j in range(len(chars) - 1):
                pair = (chars[j], chars[j+1])
                dct[pair] = dct.get(pair,0)+1
            if not dct:
                break
            print(dct)
            best_pair = min(dct, key=lambda x:(-dct[x],x))
            new_chars = []
            i = 0

            while i < len(chars)-1:
                if (chars[i],chars[i+1])==best_pair:
                    a, b = best_pair
                    new_chars.append(a + b)
                    i += 2

                else:
                    new_chars.append(chars[i])
                    i += 1

            chars = new_chars
            merges.append(best_pair)
        return merges



        
