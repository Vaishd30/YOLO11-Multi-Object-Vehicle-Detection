from ultralytics import YOLO


def main():

    # ---------------------------------------
    # Load the trained model
    # ---------------------------------------
    model = YOLO(
        r"C:\\Users\\Vaishnavi\\yoloobjdet\\runs\\detect\\train\\weights\\best.pt"
    )

    # ---------------------------------------
    # Perform Detection
    # ---------------------------------------
    results = model.predict(

        source=r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\images",

        imgsz=640,

        conf=0.25,

        iou=0.45,

        device="cpu",

        save=True,

        save_txt=False,

        save_conf=True,

        show_labels=True,

        show_conf=True,

        line_width=2,

        project="YOLO11_Project",

        name="Predictions",

        exist_ok=True
    )

    print("\nDetection Completed Successfully!")
    print("\nPredicted images saved to:")
    print(r"YOLO11_Project\Predictions")


if __name__ == "__main__":
    main()