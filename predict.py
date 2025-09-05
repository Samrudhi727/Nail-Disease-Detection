import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# 1. Define the Model Architecture (must match training)
def load_trained_model(model_path, num_classes=6):
    """
    Loads the trained ResNet18 model for inference.
    """
    # Initialize ResNet18 without pretrained weights
    model = models.resnet18(weights=None)
    
    # Adjust the final fully connected layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load weights
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")
    
    # Move to device & set eval mode
    model.to(device)
    model.eval()
    
    return model, device

# 2. Define Image Transformations (same as training/validation)
def get_image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

# 3. Prediction Function
def predict_image(model, device, image_path, class_names):
    """
    Predicts the class of a single image and returns label + confidence.
    """
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return None, None

    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Apply transform
    transform = get_image_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)  # add batch dim
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)  # convert to probabilities
        confidence, predicted_idx = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item() * 100  # percentage
    
    return predicted_class, confidence_score

# 4. Main Execution
if __name__ == "__main__":
    # Paths
    model_file_path = "nail_model.pth"
    test_image_path = os.path.join("test_images", "test.jpg")  # example test image
    
    # Class names (order must match training)
    class_names = [
        "Acral_Lentiginous_Melanoma",
        "Healthy_Nail",
        "Onychogryphosis",
        "blue_finger",
        "clubbing",
        "pitting"
    ]
    
    # Load model
    try:
        model, device = load_trained_model(model_file_path, num_classes=len(class_names))
        print("✅ Model loaded successfully.")
    except RuntimeError as e:
        print(e)
        exit()
    
    # Run prediction
    print(f"🔍 Predicting class for: {test_image_path}")
    predicted_class, confidence = predict_image(model, device, test_image_path, class_names)
    
    if predicted_class:
        print(f"🎯 Prediction: {predicted_class} ({confidence:.2f}% confidence)")
    else:
        print("❌ Prediction failed.")
