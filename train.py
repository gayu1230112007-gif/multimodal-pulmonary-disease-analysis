from src.dataset_inspection import inspect_dataset


def main():

    print("\nMULTIMODAL PULMONARY AI PROJECT")

    print("\nSTEP 1: DATASET INSPECTION")

    inspect_dataset()

    print("\nDataset inspection finished.")

    print(
        "\nNext: Connect clinical reports "
        "with their corresponding X-ray images."
    )


if __name__ == "__main__":
    main()