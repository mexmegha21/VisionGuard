import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

caption_file = os.path.join(BASE_DIR, "outputs", "caption.txt")

caption = ""

if os.path.exists(caption_file):
    with open(caption_file, "r", encoding="utf-8") as f:
        caption = f.read().lower()

hazards = []

# -------------------------
# Detect Hazards
# -------------------------

if "pedestrian" in caption:
    hazards.append("Pedestrian detected")

if "bus" in caption:
    hazards.append("Bus ahead")

if "car" in caption or "van" in caption:
    hazards.append("Vehicle ahead")

if "traffic signal" in caption:
    hazards.append("Traffic signal detected")

if "red light" in caption:
    hazards.append("Red traffic light")

# -------------------------
# Decide Risk
# -------------------------

if (
    "Pedestrian detected" in hazards
    and "Red traffic light" in hazards
):
    risk_level = "HIGH"

elif len(hazards) >= 2:
    risk_level = "MEDIUM"

elif len(hazards) == 1:
    risk_level = "LOW"

else:
    risk_level = "SAFE"

# -------------------------
# Print Result
# -------------------------

print("=" * 40)
print("Generated Caption")
print("=" * 40)
print(caption)

print("\n" + "=" * 40)
print("Risk Level :", risk_level)
print("=" * 40)

for hazard in hazards:
    print("•", hazard)

# -------------------------
# Save to hazard.txt
# -------------------------

output_dir = os.path.join(BASE_DIR, "outputs")
os.makedirs(output_dir, exist_ok=True)

hazard_file = os.path.join(output_dir, "hazard.txt")

with open(hazard_file, "w", encoding="utf-8") as f:

    f.write(f"Risk Level : {risk_level}\n\n")

    if hazards:
        for hazard in hazards:
            f.write(f"• {hazard}\n")
    else:
        f.write("No hazards detected.")

print("\nHazard report saved to:")
print(hazard_file)