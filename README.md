# 🚗 VisionGuard – AI-Based Road Safety Assistant

VisionGuard is an **AI-based road safety system** that analyzes road-scene images to understand the surrounding environment and provide meaningful information through **image captioning, semantic segmentation, and hazard detection**.

The project combines multiple computer vision and deep learning components into a single application to improve the understanding of road environments and identify potentially important objects or hazards.

## 🎯 Project Objective

The main objective of VisionGuard is to develop an intelligent system capable of analyzing road scenes and generating useful information about the environment.

The system focuses on:

* 🖼️ Understanding road-scene images
* 📝 Generating descriptive captions
* 🛣️ Performing semantic segmentation
* ⚠️ Detecting potential road hazards
* 🔗 Integrating multiple AI components into one application

## ✨ Key Features

### 📝 Image Captioning

Generates textual descriptions of road-scene images using a trained deep learning model.

### 🛣️ Semantic Segmentation

Identifies and segments different regions/objects present in road scenes to provide a better understanding of the environment.

### ⚠️ Hazard Detection

Analyzes the scene to identify potentially important road hazards and objects.

### 🔗 Integrated AI Pipeline

Combines captioning, segmentation, and hazard detection into a unified VisionGuard application.

### 🌐 Web Interface

Provides an interface for uploading road-scene images and viewing the generated results.

## 🧠 Technologies Used

| Category        | Technologies                              |
| --------------- | ----------------------------------------- |
| Programming     | Python                                    |
| Deep Learning   | TensorFlow / Keras                        |
| Computer Vision | Image Processing, Semantic Segmentation   |
| Captioning      | CNN-based Feature Extraction + LSTM       |
| Segmentation    | Deep Learning-based Semantic Segmentation |
| Web Application | Flask                                     |
| Frontend        | HTML, CSS                                 |
| Data Processing | NumPy, Pandas, Pickle                     |

## 🏗️ System Workflow

```text
             Input Road Image
                    │
                    ▼
          ┌───────────────────┐
          │  Image Processing │
          └─────────┬─────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   Captioning  Segmentation  Hazard Detection
        │           │           │
        ▼           ▼           ▼
    Textual      Scene/Pixel   Hazard
  Description      Analysis   Information
        │           │           │
        └───────────┼───────────┘
                    ▼
             VisionGuard
                Output
```

## 📂 Project Structure

```text
VisionGuard/
│
├── captioning/
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── train.py
│   ├── captions.pkl
│   ├── image_features.pkl
│   ├── tokenizer.pkl
│   └── visionguard_caption_model.keras
│
├── hazard/
│   └── detect.py
│
├── segmentation/
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
├── integration/
│   └── main.py
│
├── templates/
│   └── index.html
│
├── app.py
├── check_features.py
├── fix_captions.py
├── view_pkl.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/mexmegha21/VisionGuard.git
cd VisionGuard
```

### 2. Create a virtual environment

```bash
python -m venv visionguard_env
```

### 3. Activate the environment

**Windows:**

```bash
visionguard_env\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Application

Start the Flask application:

```bash
python app.py
```

Then open the local application in your browser.

```text
http://127.0.0.1:5000
```

Upload a road-scene image and use the application to obtain the corresponding VisionGuard analysis.

## 📊 Datasets

The project was developed using road-scene datasets including:

* **COCO** – used for image captioning
* **Cityscapes** – used for semantic segmentation
* **BDD100K** – used for road-scene understanding
* **Mapillary Vistas** – used for diverse street-scene segmentation

The complete datasets are **not included in this repository** because of their large size.

## 🤖 Machine Learning Components

### Image Captioning

The captioning pipeline uses image features and a sequence-based neural network to generate descriptions for input images.

The workflow is:

```text
Road Image
    ↓
Feature Extraction
    ↓
Image Feature Vector
    ↓
Captioning Model
    ↓
Generated Caption
```

### Semantic Segmentation

The segmentation component processes road images and produces a segmentation output that helps identify different regions in the scene.

```text
Input Image
     ↓
Preprocessing
     ↓
Segmentation Model
     ↓
Predicted Segmentation Mask
```

### Hazard Detection

The hazard component analyzes the scene and identifies objects or conditions that may be relevant to road safety.

## 🔮 Future Enhancements

* Real-time video-based road-scene analysis
* Improved hazard classification
* Real-time voice alerts
* Integration with vehicle-mounted cameras
* GPS-based hazard location tracking
* Improved model accuracy using larger datasets
* Deployment as a mobile or edge-AI application

## 👩‍💻 Project Team

**Megha C**
B.Tech – Artificial Intelligence and Data Science

**Sharmila B**
B.Tech – Artificial Intelligence and Data Science

## 📌 Project Type

**Academic / AI & Machine Learning Project**

VisionGuard was developed as an AI-based road safety solution combining **Computer Vision, Deep Learning, Image Captioning, Semantic Segmentation, and Hazard Detection**.

---

⭐ If you find this project interesting, consider giving the repository a star!
