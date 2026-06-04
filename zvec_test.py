from urllib.request import urlopen
from PIL import Image
from transformers import AutoModel, AutoProcessor
from transformers.image_utils import load_image
import os
import torch
import open_clip
import encoders

def init_model(model_name: str, pretrained: str = None):
    model = AutoModel.from_pretrained(model_name)
    processor = AutoProcessor.from_pretrained(model_name)
    preprocess = processor.image_processor
    tokenizer = processor.tokenizer

    model.eval()
    return model, preprocess, tokenizer

model, preprocess, tokenizer = init_model('google/siglip2-base-patch32-256')

def demo_google():
    img = Image.open(urlopen("https://artworld.ru/images/cms/content/catalog2/potapova_kartina_maslom_natyurmort_s_vinogradom_yablokami_i_slivoj_mp181203.jpg")).convert("RGB")
    img = preprocess(img, return_tensors="pt")['pixel_values']

    labels_list = ['a cat', 'a dog', 'a beignet', 'a glass of water', 'a grape', 'a jug', 'a glass of wine', 'a peach', 'apples']
    text_list = tokenizer(labels_list, padding="max_length", max_length=64, return_tensors="pt")['input_ids']

    # Get embeddings
    with torch.no_grad():
        outputs = model(pixel_values=img, input_ids=text_list)
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds

    return image_embeds, text_embeds

google_img, google_text = demo_google()


model, preprocess = open_clip.create_model_from_pretrained(
    "local-dir:./checkpoints/orig",
    device="cpu"
)
model.eval()
tokenizer = open_clip.get_tokenizer("local-dir:./checkpoints/orig")

encoder = encoders.EncoderSigLIP2(model, preprocess, tokenizer, "cpu")

def demo_timm():
    img = Image.open(urlopen("https://artworld.ru/images/cms/content/catalog2/potapova_kartina_maslom_natyurmort_s_vinogradom_yablokami_i_slivoj_mp181203.jpg")).convert("RGB")

    labels_list = ['a cat', 'a dog', 'a beignet', 'a glass of water', 'a grape', 'a jug', 'a glass of wine', 'a peach', 'apples']

    # Get embeddings
    with torch.no_grad():
        image_embeds = encoder(img)
        text_embeds = encoder.text(labels_list)

    return image_embeds, text_embeds

timm_img, timm_text = demo_timm()

print(google_img @ timm_img.T)