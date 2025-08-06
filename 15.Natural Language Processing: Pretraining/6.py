import collections
#define symbols a-z and special characters

raw_token_freqs = {'fast_':4,'faster_':3,'tall_':5,'taller_':4}
token_freq={}
for token,freq in raw_token_freqs.items():
    token_freq[' '.join(list(token))]=raw_token_freqs[token]

def get_max_freq_pair(token_freq):
    pairs = collections.defaultdict(int)
    for tokens,freq in token_freq.items():
        symbols = token.split()
        for i in range(len(symbols)-1):
            pairs[symbols[i],symbols[i+1]] +=freq
    return max(pairs,key=pairs.get)


def merge_symbols(max_freq_pair,token_freqs,symbols):
    symbols.append(''.join(max_freq_pair))
    new_token_freqs=dict()
    for token,freq in token_freqs.items():
        new_token = token.replace(''.join(max_freq_pair),''.join(max_freq_pair))
        new_token_freqs[new_tokens]=token_freqs[token]
    return new_token_freqs
num_merges=10
for i in range(num_merges):
    max_freq_pair=get_max_freq_pair(token_freqs)
    token_freqs = merge_symbols(max_freq_pair,token_freqs,symbols)
def segment_BPE(tokens,symbols):
    outputs=[]
    for token in tokens:
        start,end = 0,len(token)
        while start < len(token) and start < end:
            if token[start:end] in symbols:
                cur_output.append(token[start:end])
                start=end
                end=len(token)
            else:
                end=-1
        if start < len(token):
            cur_output.append('[UNK]')

        outputs.append(''.join(cur_output))
    return outputs