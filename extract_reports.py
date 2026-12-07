
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

from src.config import RAW_DATA_DIR


def extract_reports():

    xml_files = list(RAW_DATA_DIR.rglob("*.xml"))

    reports = []

    print("Total XML files:", len(xml_files))

    for xml_file in xml_files:

        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            report_data = {
                "report_id": xml_file.stem,
                "xml_path": str(xml_file),
                "clinical_text": "",
                "image_references": []
            }

            text_parts = []

            for element in root.iter():

                if element.text and element.text.strip():

                    text_parts.append(
                        element.text.strip()
                    )

                if element.tag.lower() == "url":
                    if element.text:
                        report_data[
                            "image_references"
                        ].append(element.text.strip())

            report_data["clinical_text"] = " ".join(
                text_parts
            )

            report_data["image_references"] = ";".join(
                report_data["image_references"]
            )

            reports.append(report_data)

        except ET.ParseError as error:

            print("XML error:", xml_file, error)

    df = pd.DataFrame(reports)

    output_dir = RAW_DATA_DIR.parent / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "clinical_reports.csv"

    df.to_csv(output_file, index=False)

    print("\nClinical report extraction completed.")

    print("Reports extracted:", len(df))

    print("Saved to:", output_file)

    if not df.empty:
        print("\nFirst report:")
        print(df.iloc[0]["clinical_text"][:1000])


if __name__ == "__main__":
    extract_reports()
