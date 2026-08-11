import pickle

with open("captioning/image_features.pkl", "rb") as f:
    features = pickle.load(f)


print("Total features:", len(features))

print("\nFirst 10 feature names:")

for key in list(features.keys())[:10]:
    print(key)


print("\nSearching missing images:")

for key in features.keys():
    if "000009" in key or "000016" in key:
        print(key)