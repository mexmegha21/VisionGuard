import pickle

with open("captioning/image_features.pkl", "rb") as f:
    data = pickle.load(f)

print(type(data))
print("Number of images:", len(data))

for key in data.keys():
    print(key)
    