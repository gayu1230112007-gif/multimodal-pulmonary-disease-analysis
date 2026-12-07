
import pandas as pd
import xml.etree.ElementTree as ET
import re

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MATCHING_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matching_candidates_corrected.csv"
)

REPORT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_reports.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_text_structured.csv"
)



def extract_sections(xml_path):

    result = {
        "indication": "",
        "findings": "",
        "impression": ""
    }

    try:
        root = ET.parse(xml_path).getroot()

        for element in root.iter("AbstractText"):

            label = element.attrib.get("Label", "").strip().lower()
            text = element.text or ""

            if label in result:
                if result[label]:
                    result[label] += " " + text
                else:
                    result[label] = text

    except Exception as error:
        print("XML reading error:", xml_path, error)

    return result


def clean_clinical_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Preserve medical words and punctuation
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_structured_text():

    print("\n===== STRUCTURED TEXT PREPROCESSING =====")

    matching_df = pd.read_csv(MATCHING_FILE)
    reports_df = pd.read_csv(REPORT_FILE)

    print("Matching records:", len(matching_df))
    print("XML reports:", len(reports_df))

    # Connect report IDs with XML file paths
    merged_df = matching_df.merge(
        reports_df[["report_id", "xml_path"]],
        on="report_id",
        how="left",
        validate="many_to_one"
    )

    # Extract each unique XML report only once
    report_sections = {}

    for report_id, xml_path in (
        merged_df[["report_id", "xml_path"]]
        .drop_duplicates("report_id")
        .itertuples(index=False, name=None)
    ):

        if pd.isna(xml_path):
            report_sections[report_id] = {
                "indication": "",
                "findings": "",
                "impression": ""
            }
        else:
            report_sections[report_id] = extract_sections(xml_path)

    # Attach extracted sections to every matching image
    for column in ["indication", "findings", "impression"]:
        merged_df[column] = merged_df["report_id"].map(
            lambda report_id: report_sections[report_id][column]
        )

    # Combine indication and findings only
    merged_df["cleaned_text"] = (
        merged_df["indication"].fillna("") + " " +
        merged_df["findings"].fillna("")
    ).apply(clean_clinical_text)

    # Save the structured dataset
    output_columns = [
        "report_id",
        "image_id",
        "image_path",
        "indication",
        "findings",
        "impression",
        "cleaned_text"
    ]

    merged_df[output_columns].to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n===== RESULTS =====")
    print("Total records:", len(merged_df))
    print("Non-empty clinical texts:",
          (merged_df["cleaned_text"].str.len() > 0).sum())
    print("Empty clinical texts:",
          (merged_df["cleaned_text"].str.len() == 0).sum())

    print("\nSample indication:")
    print(merged_df.iloc[0]["indication"])

    print("\nSample findings:")
    print(merged_df.iloc[0]["findings"])

    print("\nSample impression (kept separate):")
    print(merged_df.iloc[0]["impression"])

    print("\nSaved file:")
    print(OUTPUT_FILE)

    print("\n===== COMPLETED =====")


if __name__ == "__main__":
    preprocess_structured_text()
