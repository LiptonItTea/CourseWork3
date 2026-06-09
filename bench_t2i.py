import json
import torch.cuda
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm
from PIL import Image
import PIL
import pandas as pd
import os

from typing import List

import encoders

def images_and_texts2017():
    id_to_path = {}
    for img in d["images"]:
        id_to_path[img["id"]] = img["file_name"]

    id_to_texts = {}
    for ann in d["annotations"]:
        if ann["image_id"] not in id_to_texts:
            id_to_texts[ann["image_id"]] = []
        id_to_texts[ann["image_id"]].append(ann["caption"])

    images = []
    texts = []

    for id in id_to_path:
        filename = id_to_path[id]
        img_path = f"/content/val2017/{filename}"

        captions = id_to_texts[id]

        images.append(img_path)
        texts.append(captions)

    return images, texts

def images_and_texts2014():
    images = []
    texts = []

    for data in d["images"]:
        # if i > 500:
        #     break
        if data['split'] != 'test':
            continue

        img_path = './' + data['filepath'] + '/' + data['filename']
        caption = tuple(sentence['raw'] for sentence in data['sentences'])
        images.append(img_path)
        texts.append(caption)

    return images, texts


def prepare_maps(imgs_amount, texts_per_image):
    image_to_text_map = []
    text_to_image_map = []

    for i in range(imgs_amount):
        image_to_text_map.append(tuple(range(i * 5, (i + 1) * 5)))
        for j in range(5):
            text_to_image_map.append(i)

    return torch.Tensor(image_to_text_map), torch.Tensor(text_to_image_map)


def images_and_texts_med():
    images = []
    texts = []

    df = pd.read_csv("./med/test/radiology/testdata.csv")
    for i, row in df.iterrows():
        path = "./med/test/radiology/images/" +  row["name"]
        if not os.path.exists(path):
            continue

        try:
            Image.open(path)
        except PIL.UnidentifiedImageError:
            continue

        images.append(path)
        texts.append(row["caption"])

    return images, texts


def prepare_maps(imgs_amount, texts_per_image):
    image_to_text_map = []
    text_to_image_map = []

    for i in range(imgs_amount):
        image_to_text_map.append(tuple(range(i * texts_per_image, (i + 1) * texts_per_image)))
        for j in range(texts_per_image):
            text_to_image_map.append(i)

    return torch.Tensor(image_to_text_map), torch.Tensor(text_to_image_map)


def t2i(image_embeddings, text_embeddings, image_to_text_map: dict, text_to_image_map: dict, top_k):
    image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)

    similarities = text_embeddings @ image_embeddings.T
    inds = torch.argsort(similarities, dim=1, descending=True)

    result = {}
    for k in top_k:
        indices_topk = inds[:, :k]
        correct = torch.eq(indices_topk, text_to_image_map.unsqueeze(-1)).any(dim=1)

        num_correct = correct.sum().item()
        result[k] = num_correct / text_embeddings.shape[0]

    return result


def bench(encoder, test_generator, maps_generator, device: str):
    images, texts = test_generator()

    image_feats = []
    for i, img in tqdm(enumerate(images), desc= f"Calculating images"): # todo rewrite to matrices
        image_feats.append(encoder(Image.open(img).convert("RGB")).cpu().squeeze())
    image_feats = torch.Tensor(np.array(image_feats))

    prefix = "a photo of "
    text_feats = []
    need_reshape = True
    for i, text_tuple in tqdm(enumerate(texts), desc=f"Calculating texts for"):
        if isinstance(text_tuple, str):
            need_reshape = False
            result = encoder.text(prefix + text_tuple).cpu().squeeze()
            text_feats.append(result)
            continue

        feat = [0] * len(text_tuple)
        for i, text in enumerate(text_tuple):
            feat[i] = encoder.text(prefix + text).cpu().squeeze()
        text_feats.append(feat[:5])
    text_feats = torch.Tensor(np.array(text_feats))
    if need_reshape:
        text_feats = text_feats.reshape((-1, np.array(text_feats).shape[2]))

    image_to_text_map, text_to_image_map = maps_generator(image_feats.shape[0], 1 if isinstance(texts[0], str) else len(texts[0]))
    print(f"Results:: {t2i(image_feats, text_feats, image_to_text_map, text_to_image_map, [1, 2, 5, 10])}")


def bench_checkpoints(model_arr: List, model_prefix: str, test_generator, maps_generator, device: str):
    for ind in model_arr:
        print(f"Loading model {ind}")
        encoder = encoders.initSigLIP2(
            model_path=f"{model_prefix}/epoch_{ind}.pt",
            device=device
        )

        bench(encoder, test_generator, maps_generator, device)


def bench_binary(path: str, test_generator, maps_generator, device: str):
    print(f"Loading model {path}")
    encoder = encoders.initSigLIP(
        model_path=path,
        device=device
    )

    bench(encoder, test_generator, maps_generator, device)


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open("./dataset_coco.json", "r") as f:
        d = json.load(f)

    # bench_binary("local-dir:./checkpoints/orig", images_and_texts_med, prepare_maps, device)
    # bench_binary("ViT-B-16-SigLIP-512", images_and_texts2014, prepare_maps, device)
    bench_checkpoints([i for i in range(1, 14)], "./checkpoints", images_and_texts_med, prepare_maps, device)
    # "ViT-B-16-SigLIP-256" {1: 0.48704, 2: 0.59844, 5: 0.73008, 10: 0.8118}
    # "ViT-B-16-SigLIP-384" {1: 0.50128, 2: 0.6112, 5: 0.741, 10: 0.82368}
    # "ViT-B-16-SigLIP-512" {1: 0.5106, 2: 0.62168, 5: 0.74636, 10: 0.82848}