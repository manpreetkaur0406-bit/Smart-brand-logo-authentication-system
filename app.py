import os
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import seaborn as sns
import csv
import pyttsx3
from skimage.feature import hog
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc


# ======================================
# SETTINGS
# ======================================
IMG_SIZE = 128
dataset_path = r"C:/Users/1313/Downloads/Smart_ brand_ logo authentication system/dataset"
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ======================================
# PREPROCESS
# ======================================
def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3,3), 0)

    return img / 255.0

# ======================================
# FEATURE EXTRACTION
# ======================================
# ======================================
# FEATURE EXTRACTION (HOG + ORB)
# OLD extract_features() REMOVE karo
# Is function nu paste karo
# ======================================
def extract_features(image):

    hog_feat = hog(
        image,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm='L2-Hys'
    )

    return hog_feat


# ======================================
# CLEAN DATASET
# ======================================
print("Fake folder:", len(os.listdir(dataset_path + "/Fake")))
print("Genuine folder:", len(os.listdir(dataset_path + "/Genuine")))
print("Dataset folders:", os.listdir(dataset_path))
print("\nCleaning Dataset...")

for folder in ["Fake", "Genuine"]:
    folder_path = os.path.join(dataset_path, folder)

    for root, dirs, files in os.walk(folder_path):

        for file in files:
            path = os.path.join(root, file)

            try:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    os.remove(path)
                    continue

                h, w = img.shape[:2]

                if h < 50 or w < 50:
                    os.remove(path)

            except:
                continue

print("Cleaning Done")

# ======================================
# LOAD DATA (FIXED)
# ======================================

X = []
y = []
LIMIT = min(
    len(os.listdir(dataset_path + "/Fake")),
    len(os.listdir(dataset_path + "/Genuine"))
)

print("Balanced Limit:", LIMIT)

for label, folder in enumerate(["Fake", "Genuine"]):

    folder_path = os.path.join(dataset_path, folder)
    count = 0

    print("Loading:", folder)

    for root, dirs, files in os.walk(folder_path):

        for file in files:

            path = os.path.join(root, file)

            img = preprocess_image(path)

            if img is None:
                continue

            feat = extract_features(img)

            X.append(feat)
            y.append(label)

            count += 1

            if count >= LIMIT:
                break

        if count >= LIMIT:
            break

    print(folder, "Done:", count)

# 👇 ALWAYS AFTER LOOP
X = np.array(X)
y = np.array(y)

print("Total Samples:", len(y))
print("Fake:", np.sum(y == 0))
print("Genuine:", np.sum(y == 1))
# ======================================
# VISUALIZATION
# ======================================
def visualize(X, y):

    plt.figure(figsize=(10,4))
    sns.boxplot(data=X[:, :10])
    plt.title("Feature Boxplot")
    plt.show()

    unique, counts = np.unique(y, return_counts=True)

    plt.figure()
    plt.bar(["Fake", "Genuine"], counts)
    plt.title("Dataset Distribution")
    plt.show()
    plt.figure()
    plt.scatter(X[:,0], X[:,1], c=y)
    plt.title("Scatter Plot of First 2 HOG Features")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()

    plt.figure()
    plt.scatter(X[:,0], X[:,1], c=y, cmap="viridis")
    plt.title("Feature Scatter Plot")
    plt.show()
# ======================================
# MODEL COMPARISON
# ======================================
# ======================================
# MODEL COMPARISON (LR vs RF)
# ======================================

lr_scores = cross_val_score(
    Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        ))
    ]),
    X, y, cv=5
)

rf_scores = cross_val_score(
    RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    ),
    X, y, cv=5
)

print("LR Mean:", lr_scores.mean())
print("RF Mean:", rf_scores.mean())

plt.figure(figsize=(6,4))
plt.bar(["Logistic", "RandomForest"],
        [lr_scores.mean(), rf_scores.mean()])

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()






# ======================================
# TRAIN TEST SPLIT
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================================
# TRAIN MODELS
# ======================================
# ======================================
# TRAIN MODELS
# ======================================

LR_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

RF_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    class_weight="balanced",
    random_state=42
)

LR_model.fit(X_train, y_train)
RF_model.fit(X_train, y_train)

print("LR Train Accuracy:", LR_model.score(X_train, y_train))
print("LR Test Accuracy :", LR_model.score(X_test, y_test))

print("RF Train Accuracy:", RF_model.score(X_train, y_train))
print("RF Test Accuracy :", RF_model.score(X_test, y_test))



# ======================================
# PREDICTION REPORT
# ======================================
pred_lr = LR_model.predict(X_test)
pred_rf = RF_model.predict(X_test)

print("LR Accuracy:", accuracy_score(y_test, pred_lr))
print("RF Accuracy:", accuracy_score(y_test, pred_rf))
print(classification_report(y_test, pred_rf))
cm = confusion_matrix(y_test, pred_rf)
plt.figure()
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=["Fake", "Genuine"],
    yticklabels=["Fake", "Genuine"],
    cmap="Blues"
)
plt.title("Confusion Matrix")
plt.show()

# ======================================
# ROC CURVE COMPARISON (LR vs RF)
# ======================================


# Probabilities
probs_lr = LR_model.predict_proba(X_test)[:,1]
probs_rf = RF_model.predict_proba(X_test)[:,1]

# ROC values
fpr_lr, tpr_lr, _ = roc_curve(y_test, probs_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, probs_rf)

# Plot
plt.figure()
plt.plot(fpr_lr, tpr_lr, label="Logistic Regression")
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.plot([0,1],[0,1],'--')

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# ======================================
# SAVE MODEL
# ======================================
joblib.dump(LR_model, "LR_logo_model.pkl")
model = joblib.load("LR_logo_model.pkl")
def save_result(name, label, conf):
    with open("scan_history.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, label, conf])
    

def predict_image(image_path):

    img = preprocess_image(image_path)

    if img is None:
        return "Invalid", 0

    feat = extract_features(img).reshape(1, -1)

    probs = model.predict_proba(feat)[0]

    fake_prob = probs[0] * 100
    gen_prob = probs[1] * 100

    max_prob = max(fake_prob, gen_prob)

    if max_prob < 55:
        return "Uncertain", max_prob

    elif fake_prob > gen_prob:
        return "Fake", fake_prob

    else:
        return "Genuine", gen_prob

# ======================================
# UPLOAD IMAGE
# ======================================
def upload_and_scan():

    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    label, conf = predict_image(file_path)
    speak(label)
    save_result(file_path, label, conf)

    img = cv2.imread(file_path)

    if img is None:
        return

    img = cv2.resize(img, (500,400))

    if label == "Fake":
        color = (0,0,255)
    elif label == "Genuine":
        color = (0,255,0)
    else:
        color = (0,255,255)

    cv2.putText(
        img,
        f"{label} ({conf:.1f}%)",
        (20,35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.rectangle(img, (5,5), (495,395), color, 3)

    cv2.imshow("Prediction Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def upload_multiple_images():

    root = tk.Tk()
    root.withdraw()

    file_paths = filedialog.askopenfilenames(
        title="Select Images",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_paths:
        return

   

    for path in file_paths:

        label, conf = predict_image(path)
        speak(label)
        save_result(path, label, conf)

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img, (500, 400))

        color = (0,255,0) if label=="Genuine" else (0,0,255) if label=="Fake" else (0,255,255)

        cv2.putText(img, f"{label} ({conf:.1f}%)", (20,35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Result", img)
        cv2.waitKey(1000)

    cv2.destroyAllWindows()

# ======================================
# LIVE CAMERA
# ======================================
# ======================================
# LIVE CAMERA SCAN
# OLD live_camera_scan() REMOVE karo
# Eh nava paste karo
# ======================================



def preprocess_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3,3), 0)
    return img / 255.0




# ---------- LIVE CAMERA SCAN (STRONGER FAKE DETECTION) ----------

def live_camera_scan():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera not found")
        return

    model = joblib.load("LR_logo_model.pkl")

    print("Press S to Scan | Press Q to Quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame not captured")
            break

        display = frame.copy()
        h, w, _ = frame.shape

        # Center ROI Box
        x1 = w // 4
        y1 = h // 4
        x2 = 3 * w // 4
        y2 = 3 * h // 4

        # Main box
        cv2.rectangle(display, (x1, y1), (x2, y2), (255,255,0), 2)

        cv2.putText(display,
                    "Press S to Scan | Q to Quit",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,255),
                    2)

        cv2.imshow("Live Camera Scan", display)

        key = cv2.waitKey(1) & 0xFF

        # Quit
        if key == ord('q'):
            break

        # Scan
        elif key == ord('s'):

            # =========================
            # SCANNING ANIMATION
            # =========================
            for line_y in range(y1, y2, 5):

                scan = frame.copy()

                # box
                cv2.rectangle(scan, (x1, y1), (x2, y2), (255,255,0), 2)

                # moving green line
                cv2.line(scan, (x1, line_y), (x2, line_y), (0,255,0), 3)

                # text
                cv2.putText(scan,
                            "Scanning...",
                            (20,40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0,255,0),
                            2)

                cv2.imshow("Live Camera Scan", scan)
                cv2.waitKey(20)

            # =========================
            # ROI Capture
            # =========================
            roi = frame[y1:y2, x1:x2]

            img = preprocess_frame(roi)
            feat = extract_features(img).reshape(1, -1)

            probs = model.predict_proba(feat)[0]

            fake_prob = probs[0] * 100
            gen_prob  = probs[1] * 100

            max_prob = max(fake_prob, gen_prob)

            # Prediction logic
            if max_prob < 55:
                label = "Uncertain"
                conf = max_prob

            elif fake_prob > gen_prob:
                label = "Fake"
                conf = fake_prob

            else:
                label = "Genuine"
                conf = gen_prob

            # =========================
            # COLORS
            # =========================
            if label == "Fake":
                color = (0,0,255)

            elif label == "Genuine":
                color = (0,255,0)

            else:
                color = (0,255,255)

            # =========================
            # RESULT SCREEN
            # =========================
            result = frame.copy()

            cv2.rectangle(result, (x1,y1), (x2,y2), color, 4)

            cv2.putText(result,
                        f"{label} ({conf:.1f}%)",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2)

            cv2.imshow("Scan Result", result)

            speak(label)
            save_result("Live Camera", label, conf)

            cv2.waitKey(1500)

    cap.release()
    cv2.destroyAllWindows()
# ======================================
# MENU
# ======================================

while True:

    print("\n1. Upload Image")
    print("2. Upload Multiple Images")
    print("3. Live Camera Scan")
    print("4. Exit")

    choice = input("Enter Choice (1/2/3/4): ").strip()

    if choice == "1":
        upload_and_scan()

    elif choice == "2":
        upload_multiple_images()

    elif choice == "3":
        live_camera_scan()

    elif choice == "4":
        print("Exiting...")
        break

    else:
        print("Invalid Choice, try again")