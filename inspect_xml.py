
from pathlib import Path
import xml.etree.ElementTree as ET

from src.config import RAW_DATA_DIR


def inspect_xml():

    xml_files = list(
        RAW_DATA_DIR.rglob("*.xml")
    )

    print("Total XML reports:", len(xml_files))

    if not xml_files:
        print("No XML reports found.")
        return

    sample_file = xml_files[0]

    print("\nSample report:", sample_file.name)

    tree = ET.parse(sample_file)
    root = tree.getroot()

    print("\nXML structure:")
    print(root.tag)

    for element in root.iter():

        if element.text and element.text.strip():

            print(
                element.tag,
                ":",
                element.text.strip()[:300]
            )


if __name__ == "__main__":
    inspect_xml()
