from ultralytics import YOLO
import os

def main():

    # -----------------------------
    # Load trained model
    # -----------------------------
    model = YOLO(
        r"C:\\Users\\Vaishnavi\\yoloobjdet\\runs\\detect\\train\\weights\\best.pt"
    )

    # -----------------------------
    # Validate the model
    # -----------------------------
    metrics = model.val(

        data=r"C:\\Users\\Vaishnavi\\yoloobjdet\\data.yaml",

        split="val",

        imgsz=640,

        batch=4,

        device="cpu",

        workers=0,

        project="YOLO11_Project",

        name="Validation",

        plots=True,

        save_json=False,

        verbose=True
    )

    # -----------------------------
    # Print evaluation metrics
    # -----------------------------
    print("\n========== MODEL PERFORMANCE ==========")

    print(f"Precision     : {metrics.box.mp:.4f}")
    print(f"Recall        : {metrics.box.mr:.4f}")
    print(f"mAP@50        : {metrics.box.map50:.4f}")
    print(f"mAP@50-95     : {metrics.box.map:.4f}")

    print("\nValidation Completed Successfully!")

    # -----------------------------
    # Run prediction on validation images
    # -----------------------------
    model.predict(

        source=r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\images",

        conf=0.25,

        imgsz=640,

        save=True,

        save_txt=False,

        save_conf=True,

        show_labels=True,

        show_conf=True,

        line_width=2,

        project="YOLO11_Project",

        name="Predictions",

        device="cpu"
    )

    print("\nPredicted images saved successfully!")

if __name__ == "__main__":
    main()