from collections import Counter

Tokens = list(input("DexGpt =>: "))


def Tokenize(Tokens):
    for tmp in range(3):
        pairs = Counter(zip(Tokens, Tokens[1:]))
        if not pairs:
            break

        pair, freq = pairs.most_common(1)[0]
        if freq < 2:
            break

        merged, count = [], 0
        while count <  len(Tokens):
            if count +1 < len(Tokens) and tuple((Tokens[count], Tokens[count+1])) == pair:
                merged.append(pair[0] + pair[1])
                count += 2
            else:
                merged.append(Tokens[count])
                count += 1
        Tokens = merged
    return Tokens

print(Tokenize(Tokens))