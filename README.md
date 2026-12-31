# TumorDetect AI
 
### AI-Powered Brain Tumor Detection, Segmentation and Explainable Reporting from MRI Scans
 
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Awais138/tumordetection-ai)
 
**Fall-2026 Semester Project** · Department of Artificial Intelligence · The Islamia University of Bahawalpur
 
**Live demo:** <https://huggingface.co/spaces/Awais138/tumordetection-ai>
 
---
 
## Group Details
 
| | |
|---|---|
| **University** | The Islamia University of Bahawalpur |
| **Department** | Department of Artificial Intelligence |
| **Project** | TumorDetect AI (Fall-2026 Semester Project) |
| **Submitted to** | Muzammil Ur Rehman |
 
| # | Name | Role |
|---|------|----------|------|

| 1 | Ghulam Awais | Group Leader |

| 2 | Nauman Haider | Group Member |

| 3 | Shahzaib Afzal | Group Member |

| 4 | Ali Ahmad | Group Member |

| 5 | M. Ahmad | Group Member |

| 6 | Syed Zain | Group Member |
 
---
 
## Project Summary
 
Brain tumours are usually diagnosed by radiologists who study MRI scans slice by slice. This is time-consuming, and an AI second opinion that also explains itself can help.
 
**TumorDetect AI** is a web application that takes a brain MRI image and, in one step:
 
1. checks that the uploaded image really is a brain MRI,
2. enhances the scan with colour-channel preprocessing,
3. **segments** the suspicious region and measures it (location, width, height, area),
4. **classifies** the scan with a ResNet50 model,
5. **explains** the classification with a Grad-CAM heatmap and plain-language text,
6. generates a downloadable **PDF diagnostic report**.
 
The project combines two deep-learning models (classification + segmentation) with Explainable AI, so the user can see *why* the model gave its answer and not only *what* the answer was.
 
> **Academic use only.** TumorDetect AI is a university research prototype. It is not a medical device and must not be used for clinical decisions.
 
---
 
## Key Features
 
- **MRI validation** – rejects images that are not brain MRI scans.
- **Adaptive preprocessing** – CLAHE contrast enhancement with RGB + HSV + LAB channel fusion.
- **Tumour classification** – ResNet50 trained on a four-class brain tumour dataset (one class is `no_tumor`).
- **Tumour segmentation** – Dense Attention U-Net draws the tumour mask and bounding box.
- **Tumour measurements** – bounding box, width and height (cm), segmented area (cm²).
- **Explainable AI** – Grad-CAM heatmap plus activation statistics (mean, peak, high-activation area) and a generated explanation.
- **Risk level** – derived from the model's confidence (see table below).
- **PDF report** – patient details, diagnosis, measurements, explanation, MRI images, signature block and disclaimer. For `no_tumor` results, measurements and the Grad-CAM section are marked *Not applicable*.
- **Web interface** – single-page UI with patient form, drag-and-drop upload and an animated results view.
 
### Risk level
 
| Model confidence | Risk level |
|---|---|
| Predicted class is `no_tumor` | No Risk |
| 85% or higher | High Risk |
| 65% to 85% | Medium Risk |
| Below 65% | Low Risk |
 
The risk level reflects how confident the model is in its prediction. It is not a clinical severity grade.
 
---
 
## How It Works
 
```
MRI Upload → Preprocessing → MRI Validation → Segmentation → Classification → Grad-CAM XAI → PDF Report
```
 
| Step | What happens | File |
|---|---|---|
| 1. MRI Upload | User enters patient details and uploads a PNG/JPG scan (max 10 MB) | `templates/index.html`, `app.py` |
| 2. Preprocessing | Adaptive channel selection and CLAHE enhancement | `preprocessing.py` |
| 3. MRI Validation | Checks that the image is a brain MRI | `classification.py` |
| 4. Segmentation | Dense Attention U-Net produces the tumour mask, bounding box and measurements | `segmentation.py` |
| 5. Classification | ResNet50 predicts the class and confidence | `classification.py` |
| 6. Grad-CAM XAI | Heatmap, activation statistics and text explanation | `explainable_ai.py`, `xai_text.py` |
| 7. PDF Report | A4 diagnostic report built with ReportLab | `report_generator.py` |
 
---
 
## Tech Stack
 
| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Deep learning | PyTorch (ResNet50, Dense Attention U-Net) |
| Image processing | OpenCV, NumPy |
| Explainability | Grad-CAM |
| Report generation | ReportLab |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Hugging Face Spaces |
 
---
 
## Project Structure
 
```
Fall-2026-Semester-Project/
├── app.py                  # Flask server and API routes
├── preprocessing.py        # Adaptive channel selection / CLAHE enhancement
├── classification.py       # ResNet50 classifier and MRI validation
├── segmentation.py         # Dense Attention U-Net, mask overlay, tumour statistics
├── explainable_ai.py       # Grad-CAM generation and analysis
├── xai_text.py             # Plain-language explanation text
├── report_generator.py     # PDF report builder
├── requirements.txt        # Python dependencies
├── models/
│   └── weights/
│       ├── best_resnet50_brain_tumor.pth
│       └── best_dense_attention_unet.pth
├── templates/
│   └── index.html          # Web page
├── static/                 # CSS, JavaScript and images
├── uploads/                # Created at runtime (uploaded and processed images)
└── reports/                # Created at runtime (generated PDF reports)
```
 
---
 
## Installation and Usage
 
**1. Clone the repository**
 
```bash
git clone https://github.com/<your-username>/Fall-2026-Semester-Project.git
cd Fall-2026-Semester-Project
```
 
**2. Create a virtual environment (recommended)**
 
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```
 
**3. Install dependencies**
 
```bash
pip install -r requirements.txt
```
 
**4. Check the model weights**
 
Both trained weight files must be present in `models/weights/`:
 
- `best_resnet50_brain_tumor.pth`
- `best_dense_attention_unet.pth`
 
If they are missing, download them from the **Files** tab of the Hugging Face Space linked above.
 
**5. Run the application**
 
```bash
python app.py
```
 
Open <http://localhost:10000> in your browser. The port can be changed with the `PORT` environment variable.
 
**6. Use it**
 
1. Fill in the patient details.
2. Upload a brain MRI image (PNG, JPG or JPEG, up to 10 MB).
3. View the segmentation, classification, Grad-CAM and risk level.
4. Download the PDF report.
 
---
 
## API Reference
 
| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Web interface |
| `POST` | `/upload` | Run the full analysis pipeline |
| `GET` | `/uploads/<filename>` | Original, enhanced, segmentation and Grad-CAM images |
| `GET` | `/reports/<filename>` | Download a generated PDF report |
 
`POST /upload` expects form-data with `file`, `patient_id`, `patient_name`, `age`, `gender` and `mri_date`.
It returns JSON with `tumor_type`, `confidence`, `risk_level`, the image URLs, `tumor_location`, `tumor_width_cm`, `tumor_height_cm`, `tumor_area_cm2`, the explanation text, the Grad-CAM statistics and `report_pdf`.
 
---
 
## Limitations
 
- The classifier and the segmentation model run independently, so in rare cases their outputs can disagree (for example, the segmenter marks a small region while the classifier says `no_tumor`).
- The models are trained on a limited public dataset and may not generalise to other scanners, MRI sequences or unusual pathologies.
- Only single 2D images are supported; 3D volumes and DICOM files are not.
- Tumour size in centimetres is an estimate based on a fixed pixel-to-cm scale.
- A negative AI result does not rule out disease.
 
## Future Work
 
- DICOM and multi-slice (3D) MRI support
- Evaluation on larger, multi-centre datasets
- Confidence calibration and uncertainty estimation
- Support for more tumour types and grades
- Validation with clinical experts
 
---
 
## Disclaimer
 
TumorDetect AI was developed for **academic and research purposes only** as a university semester project. It is **not** a substitute for professional medical advice, diagnosis or treatment. Any medical decision must be made by a qualified radiologist or physician.
 
---
 
## Acknowledgements
 
Developed at the **Department of Artificial Intelligence, The Islamia University of Bahawalpur**, as the Fall-2026 Semester Project, submitted to **Muzammil Ur Rehman**.
 
