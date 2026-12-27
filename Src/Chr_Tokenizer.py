input_token = input("Enter the text: ")

#encoding using the unicode integer id
def encode(input_token):
    encoded = []
    for tmp in input_token:
        encoded_tmp = ord(tmp)
        encoded.append(encoded_tmp)
    return encoded

#decoding the encoded character
def decode(encoded):
    decoded = []
    for tmp in encoded:
        decoded_tmp = chr(tmp)
        decoded.append(decoded_tmp)
        output = "".join(decoded)
    return output

print(encode(input_token))
print(decode(encode(input_token)))
