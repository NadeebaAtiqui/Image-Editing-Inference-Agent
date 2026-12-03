import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from visual_genome import IMAGES_DIR, ANNOTATIONS_DIR


def visualize_objects(image_id, target=None):
    image_path = IMAGES_DIR / f"{image_id}.jpg"
    annotation_path = ANNOTATIONS_DIR / f"{image_id}.json"

    image = plt.imread(image_path)

    with open(annotation_path, "r", encoding="utf-8") as file:
        annotations = json.load(file)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    for obj in annotations["objects"]:
        if target and target.lower() not in [
            name.lower() for name in obj["names"]
        ]:
            continue

        x, y = obj["x"], obj["y"]
        w, h = obj["w"], obj["h"]
        label = obj["names"][0]

        rectangle = patches.Rectangle(
            (x, y), w, h,
            linewidth=1.5,
            edgecolor="red",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        ax.text(
            x, y, label,
            color="white",
            fontsize=8,
            bbox=dict(facecolor="red", alpha=0.7)
        )

    ax.set_title(f"Visual Genome - Image {image_id}")
    ax.axis("off")
    plt.show()


if __name__ == "__main__":
    visualize_objects(1, target="man")