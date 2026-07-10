from ultralytics import YOLO


def main():

    # -------------------------------
    # Load Pretrained YOLO11 Nano Model
    # -------------------------------
    model = YOLO("yolo11n.pt")

    # -------------------------------
    # Train the Model
    # -------------------------------
    results = model.train(

        # Dataset configuration
        data=r"C:\\Users\\Vaishnavi\\yoloobjdet\\data.yaml",

        # Training Parameters
        epochs=50,
        imgsz=640,
        batch=4,

        # CPU Training
        device="cpu",
        workers=0,

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,

        # Early Stopping
        patience=15,

        # Reproducibility
        seed=42,

        # Save Results
        project="YOLO11_Project",
        name="Vehicle_Detection",
        exist_ok=True,

        # Validation
        val=True,

        # Save Best Model
        save=True,

        # Generate Evaluation Plots
        plots=True,

        # Console Output
        verbose=True
    )

    print("\nTraining Completed Successfully!")

    print("\nBest model saved at:")
    print(results.save_dir)


if __name__ == "__main__":
    main()