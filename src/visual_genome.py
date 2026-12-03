from pathlib import Path
import ijson
import requests
import json

# Dataset paths
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "visual_genome"

IMAGE_DATA = DATA_DIR / "image_data.json"
OBJECTS_DATA = DATA_DIR / "objects.json"
REGIONS_DATA = DATA_DIR / "region_descriptions.json"

IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"


def get_record(file_path, image_id, id_key="image_id"):
    with open(file_path, "rb") as file:
        for record in ijson.items(file, "item"):
            if record.get(id_key) == image_id:
                return record

    return None

def download_image(metadata):
    image_id = metadata["image_id"]
    image_url = metadata["url"]
    image_path = IMAGES_DIR / f"{image_id}.jpg"

    response = requests.get(image_url, timeout=60)
    response.raise_for_status()

    with open(image_path, "wb") as file:
        file.write(response.content)

    return image_path

def save_annotations(metadata, objects, regions):
    image_id = metadata["image_id"]

    annotations = {
        "metadata": metadata,
        "objects": objects["objects"],
        "regions": regions["regions"]
    }

    annotation_path = ANNOTATIONS_DIR / f"{image_id}.json"

    with open(annotation_path, "w", encoding="utf-8") as file:
        json.dump(annotations, file, indent=4)

    return annotation_path

def prepare_image(image_id):
    metadata = get_record(IMAGE_DATA, image_id)
    objects = get_record(OBJECTS_DATA, image_id)
    regions = get_record(REGIONS_DATA, image_id, id_key="id")

    if any(record is None for record in (metadata, objects, regions)):
        raise ValueError(f"Incomplete dataset records for image {image_id}")

    image_path = download_image(metadata)
    annotation_path = save_annotations(metadata, objects, regions)

    return image_path, annotation_path

if __name__ == "__main__":
    image_id = 2

    image_path, annotation_path = prepare_image(image_id)

    print(f"Image saved to: {image_path}")
    print(f"Annotations saved to: {annotation_path}")