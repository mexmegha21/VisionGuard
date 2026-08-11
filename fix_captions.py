import pickle

file = "captioning/captions.pkl"

with open(file, "rb") as f:
    captions = pickle.load(f)

print("Before:")
print(captions.keys())

# Fix IDs
new_captions = {}

for key, value in captions.items():

    if key == "dc_vehicle_captions_000009_kBMVGjo":
        key = "dc_vehicle_captions_000009_kBMVGjo7"

    if key == "dc_vehicle_captions_000016_o2sENGmR.jpg":
        key = "dc_vehicle_captions_000016_o2sENGmR"

    new_captions[key] = value


with open(file, "wb") as f:
    pickle.dump(new_captions, f)

print("Fixed!")