from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io, os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

# ==============================================================================
# 1. SERVER SETUP
# ==============================================================================

app = Flask(__name__)
CORS(app)

# ==============================================================================
# 2. MODEL AND CLASS DEFINITIONS
# ==============================================================================

MODEL_PATH = "nail_model.pth"
CLASS_NAMES = [
    "Acral_Lentiginous_Melanoma",
    "Healthy_Nail",
    "Onychogryphosis",
    "Blue_finger",
    "clubbing",
    "pitting"
]

# ==============================================================================
# 3. DISEASE INFORMATION (dictionary format - FIXED ✅)
# ==============================================================================

SUGGESTIONS = {
    "Acral_Lentiginous_Melanoma": {
        "description": "Consult a dermatologist immediately for a professional diagnosis and treatment plan. Early detection is crucial.",
        "care": "Avoid self-treatment. Protect nails from trauma until a specialist examines you."
    },
    "Healthy_Nail": {
        "description": "Your nail appears healthy.",
        "care": "Maintain good nail hygiene and a balanced diet."
    },
    "Onychogryphosis": {
        "description": "Consult a podiatrist or dermatologist.",
        "care": "Regular trimming and proper foot care are recommended."
    },
    "Blue_finger": {
        "description": "Bluish nails may indicate oxygen circulation issues.",
        "care": "If persistent, seek medical advice for possible heart/lung conditions."
    },
    "clubbing": {
        "description": "Clubbing may be associated with chronic lung or heart disease.",
        "care": "Consult a doctor for further tests and diagnosis."
    },
    "pitting": {
        "description": "Nail pitting may be linked to psoriasis or autoimmune conditions.",
        "care": "Dermatological consultation is recommended."
    }
}

# ==============================================================================
# 3B. DIET & LIFESTYLE TIPS
# ==============================================================================

DIET_TIPS = {
    "Acral_Lentiginous_Melanoma": "Maintain a diet rich in antioxidants (berries, leafy greens). Avoid smoking and protect nails from trauma.",
    "Healthy_Nail": "Eat foods high in biotin (eggs, almonds), zinc (pumpkin seeds), and stay hydrated. Regular nail care is enough.",
    "Onychogryphosis": "Soften nails by soaking in warm water. Maintain good foot hygiene, avoid tight shoes. Eat calcium-rich foods.",
    "Blue_finger": "Improve circulation with exercise, avoid smoking. Eat iron-rich foods (spinach, beans). Keep hands warm.",
    "clubbing": "Address underlying lung/heart health. Eat antioxidant and omega-3-rich foods. Avoid alcohol/smoking.",
    "pitting": "Balanced diet with vitamin D and omega-3 fatty acids (fish, walnuts). Manage psoriasis/autoimmune triggers."
}

# ==============================================================================
# 3C. EDUCATIONAL CONTENT (NEW)
# ==============================================================================

EDUCATIONAL_CONTENT = {
    "Acral_Lentiginous_Melanoma": {
        "title": "Understanding Acral Lentiginous Melanoma",
        "intro": "Acral Lentiginous Melanoma (ALM) is a serious, but rare, form of skin cancer that develops on the palms, soles, or beneath the nails. Early detection is critical for successful treatment.",
        "symptoms": ["Dark brown or black streak on the nail", "Widening of the streak over time", "Bleeding or ulceration"],
        "prevention": "Regularly check your nails for any new or changing marks. Protect your skin from excessive sun exposure."
    },
    "Healthy_Nail": {
        "title": "Maintaining Healthy Nails",
        "intro": "Healthy nails are a sign of overall well-being. Keeping them strong and vibrant requires a combination of good hygiene and a balanced diet.",
        "tips": ["Keep nails clean and dry", "Moisturize your hands and cuticles", "Avoid using nails as tools", "Wear gloves for harsh chores"],
        "diet": "Ensure your diet is rich in biotin, zinc, and iron. Foods like eggs, leafy greens, nuts, and lean meats are beneficial."
    },
    "Onychogryphosis": {
        "title": "Managing Ram's Horn Nails (Onychogryphosis)",
        "intro": "Onychogryphosis, or ram's horn nails, is a condition where the nail thickens and curves. It is often a result of injury, neglect, or poor circulation.",
        "care": "Regular professional trimming is essential. Avoid tight-fitting shoes. Soaking nails in warm water can help soften them for care."
    },
    "Blue_finger": {
        "title": "Understanding Blue Nails (Cyanosis)",
        "intro": "A bluish tint to the nails often indicates a lack of oxygen in the blood. This condition, known as cyanosis, can be caused by various factors, from cold exposure to more serious underlying health issues.",
        "when_to_see_doctor": "If the blue discoloration is persistent, widespread, or accompanied by other symptoms like shortness of breath or dizziness, seek immediate medical attention."
    },
    "clubbing": {
        "title": "Recognizing Nail Clubbing",
        "intro": "Nail clubbing is a condition where the fingertips and nails curve downward and swell. It is often a symptom of chronic lung or heart disease, though it can sometimes be harmless.",
        "common_causes": ["Lung cancer", "Cystic fibrosis", "Heart disease", "Liver disease"]
    },
    "pitting": {
        "title": "Nail Pitting and Its Causes",
        "intro": "Nail pitting refers to small, pinpoint depressions on the nail surface. It is most commonly associated with psoriasis but can also be linked to other autoimmune conditions.",
        "treatment": "Treatment for nail pitting usually involves treating the underlying condition. Topical creams and medications for psoriasis may improve nail appearance."
    }
}

# ==============================================================================
# 4. MODEL LOADING
# ==============================================================================

def load_model():
    try:
        model = models.resnet18(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        return model, device
    except FileNotFoundError:
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return None, None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

model, device = load_model()

# ==============================================================================
# 5. IMAGE TRANSFORM + PREDICTION
# ==============================================================================

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

def predict_image_class(image_bytes):
    if model is None:
        return "Model not loaded", {}, 0.0

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_tensor = get_transform()(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)

        probs = torch.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probs, 1)

        predicted_label = CLASS_NAMES[predicted_idx.item()]
        confidence_score = confidence.item() * 100.0

        return predicted_label, SUGGESTIONS.get(predicted_label, {}), confidence_score
    except Exception as e:
        print(f"Prediction failed: {e}")
        return "Prediction failed", {}, 0.0

# ==============================================================================
# 6. API ENDPOINTS
# ==============================================================================

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"message": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"message": "No selected file"}), 400

    try:
        # read image and run prediction
        image_bytes = file.read()
        predicted_label, suggestion, confidence_score = predict_image_class(image_bytes)

        if predicted_label in ["Model not loaded", "Prediction failed"]:
            return jsonify({"message": predicted_label, "label": None, "suggestion": None}), 500

        # extra: diet tips
        diet_tip = DIET_TIPS.get(predicted_label, "")

        # optional symptoms from frontend
        symptoms = request.form.get("symptoms")
        if symptoms:
            print("User-reported symptoms:", symptoms)

        return jsonify({
            "label": predicted_label,
            "suggestion": suggestion,
            "confidence": confidence_score,
            "diet_tips": diet_tip
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"message": f"An error occurred: {e}"}), 500

@app.route("/educational_content/<disease_name>", methods=["GET"])
def get_educational_content(disease_name):
    """
    Returns detailed educational content for a specific nail disease.
    """
    content = EDUCATIONAL_CONTENT.get(disease_name)
    if content:
        return jsonify(content), 200
    else:
        return jsonify({"message": "Content not found"}), 404

@app.route("/educational_library", methods=["GET"])
def get_educational_library():
    """
    Returns a list of all available educational articles for the app's library.
    """
    # Create a list of articles and videos
    library_items = [
        {"type": "Article", "title": "The Benefits of Biotin for Nails", "topic": "Biotin", "description": "Discover how biotin, a key B vitamin, strengthens brittle nails and promotes healthy growth. Learn about dietary sources and supplements."},
        {"type": "Article", "title": "Preventing Nail Fungus: A Comprehensive Guide", "topic": "Fungus", "description": "Practical steps to protect your nails from fungal infections. Learn about proper hygiene, moisture control, and early signs to watch for."},
        {"type": "Article", "title": "Perfect Manicure Routine", "topic": "Manicure", "description": "A step-by-step guide to achieving a salon-quality manicure at home, ensuring your nails look their best without damage."},
        {"type": "Article", "title": "DIY Nail Polish Treatments", "topic": "DIY", "description": "Explore safe and effective home remedies for common nail issues, including strengthening polishes and cuticle care."},
        {"type": "Video", "title": "How to Remove Polish Safely", "topic": "Video", "description": "A short tutorial on safely removing all types of nail polish to prevent chipping and damage."},
        {"type": "Video", "title": "Nail Care for Kids", "topic": "Video", "description": "Fun and easy tips to teach children the importance of nail hygiene and care."},
    ]
    return jsonify(library_items), 200

# ==============================================================================
# 7. PDF REPORT GENERATION
# ==============================================================================

@app.route("/generate_pdf", methods=["POST"])
def generate_pdf():
    try:
        data = request.json
        filename = "report.pdf"

        doc = SimpleDocTemplate(filename)
        styles = getSampleStyleSheet()
        story = []

        # Assuming an image is sent in the request or exists on the server
        # For this example, let's assume a static logo.
        # If the user's image from the prediction was also needed, it would need to be passed here.
        
        # Add a logo to the report
        # if os.path.exists("logo.png"):
        #     story.append(RLImage("logo.png", 1*inch, 1*inch))
        #     story.append(Spacer(1, 12))

        story.append(Paragraph("Nail Disease Detection Report", styles["Title"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph(f"Prediction: {data.get('prediction','').replace('_', ' ')}", styles["Heading2"]))
        story.append(Paragraph(f"Confidence: {data.get('confidence',0):.2f}%", styles["Normal"]))
        story.append(Spacer(1, 12))

        sug = data.get("suggestion", {})
        for key, value in sug.items():
            story.append(Paragraph(f"<b>{key.capitalize()}:</b> {value}", styles["Normal"]))
            story.append(Spacer(1, 6))

        diet = data.get("diet_tips", "")
        if diet:
            story.append(Paragraph(f"<b>Diet & Lifestyle Tips:</b> {diet}", styles["Normal"]))
            story.append(Spacer(1, 12))

        symptoms = data.get("symptoms", [])
        if symptoms:
            story.append(Paragraph(f"<b>User Reported Symptoms:</b> {', '.join(symptoms)}", styles["Normal"]))
            story.append(Spacer(1, 12))

        doc.build(story)
        return send_file(filename, as_attachment=True)
    except Exception as e:
        print(f"PDF generation failed: {e}")
        return jsonify({"message": f"PDF generation failed: {e}"}), 500

# ==============================================================================
# 8. RUN APP
# ==============================================================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)
