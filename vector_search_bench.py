from PIL import Image
from tqdm.auto import tqdm
import os
import matplotlib.pyplot as plt

import encoders
import db


def query_images(encoder: encoders.EncoderSigLIP2, query_text: str, collection = None):
    results = collection.query(
        encoder.text(query_text, unsqueeze=False).numpy().squeeze(),
        k=4,
    )

    images = []
    for result in results:
        filename = result["metadata"]["filename"]
        print(filename)
        images.append(Image.open(filename))

    fig, axs = plt.subplots(1, 4, figsize=(15, 40))
    fig.tight_layout()
    for i, img in enumerate(images):
        axs[i].imshow(img)
    plt.show()

def main(model_path: str, device: str):
    print(f"Loading model {model_path}")
    encoder = encoders.initSigLIP2(
        model_path=model_path,
        device=device
    )

    db_name = "vector_db.pkl"
    collection = db.MiniVectorDB()
    init = True
    if os.path.exists(f"./{db_name}"):
        init = False

    if init:
        print("Rebuilding the database...")
        root = "./eval_manual/train"
        for dirpath, dirnames, filenames in tqdm(os.walk(root), desc="Filling the db..."):
            for filename in filenames:
                if not filename.endswith(".JPEG"):
                    continue

                filepath = dirpath + "/" + filename
                img = Image.open(filepath).convert("RGB")
                embedding = encoder(img).numpy().squeeze()
                collection.add(embedding, {"filename": filepath})

        collection.save()

    while True:
        query = input("query: ")
        if query == "-":
            break

        query_images(encoder, query, collection)

    # query_images(encoder, "фото крокодила в шляпе",
    #              collection)
    # query_images(encoder, "a photo of a crocodile in a hat", collection)
    # query_images(encoder, "очень старое фото карусели",
    #              collection)
    # query_images(encoder, "a very old photo of a carousel",
    #              collection)
    # query_images(encoder, "очень старое фото карусели, люди в мексиканских шляпах на переднем плане",
    #              collection)
    # query_images(encoder, "a very old photo of a carousel, people in mexican hats standing in the foreground",
    #              collection)


if __name__ == "__main__":
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'

    main(model_path="local-dir:./checkpoints/orig", device=device)