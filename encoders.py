import torch
import torch.nn.functional as F
import open_clip
from transformers import AutoModel, AutoProcessor


class EncoderCLIP(torch.nn.Module):
    def __init__(self, model, preprocess, tokenizer, device: str):
        super(EncoderCLIP, self).__init__()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, x, unsqueeze: bool = True):
        with torch.no_grad():
            prepared = self.preprocess(x)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_image(prepared.to(self.device), normalize=True).float()
        return features

    def text(self, x, unsqueeze: bool = False):
        with torch.no_grad():
            prepared = self.tokenizer(x)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_text(prepared.to(self.device), normalize=True).float()
        return features

class EncoderBLIP(torch.nn.Module):
    def __init__(self, model, device: str):
        super(EncoderBLIP, self).__init__()
        self.model = model
        # self.transform = transform
        self.device = device

    def forward(self, x, unsqueeze: bool = True):
        with torch.no_grad():
            # if not isinstance(x, torch.Tensor):
            # x = self.transform(x).unsqueeze(0).to(device)
            image_embeds = self.model.visual_encoder(x)
            image_feat = F.normalize(self.model.vision_proj(image_embeds[:, 0, :]), dim=-1)
        return image_feat

    @torch.compile
    def text(self, x, unsqueeze: bool = False):
        with torch.no_grad():
            text = self.model.tokenizer(x, padding="max_length", truncation=True, max_length=90, return_tensors="pt").to(self.device)
            text_output = self.model.text_encoder(text.input_ids, attention_mask=text.attention_mask, return_dict=True, mode="Text")
            text_feat = F.normalize(self.model.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1)
        return text_feat


class EncoderSigLIP(torch.nn.Module):
    def __init__(self, model, preprocess, tokenizer, device):
        super(EncoderSigLIP, self).__init__()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, x, unsqueeze: bool = True):
        with torch.no_grad():
            prepared = self.preprocess(x)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_image(prepared.to(self.device), normalize=True).float()
        return features

    def text(self, x, unsqueeze: bool = False):
        with torch.no_grad():
            prepared = self.tokenizer(x, context_length=64)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_text(prepared.to(self.device), normalize=True).float()
        return features


class EncoderSigLIP2(torch.nn.Module):
    def __init__(self, model, preprocess, tokenizer, device):
        super(EncoderSigLIP2, self).__init__()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, x, unsqueeze: bool = True):
        with torch.no_grad():
            prepared = self.preprocess(x)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_image(prepared.to(self.device), normalize=True).float()
        return features

    def text(self, x, unsqueeze: bool = False):
        with torch.no_grad():
            prepared = self.tokenizer(x, context_length=64)
            if unsqueeze:
                prepared = prepared.unsqueeze(0)
            features = self.model.encode_text(prepared.to(self.device), normalize=True).float()
        return features


# class EncoderSigLIP2(torch.nn.Module):
#     def __init__(self, model, preprocess, tokenizer, device):
#         super(EncoderSigLIP2, self).__init__()
#         self.model = model
#         self.preprocess = preprocess
#         self.tokenizer = tokenizer
#         self.device = device
#
#     def forward(self, x):
#         with torch.no_grad():
#             prepared = self.preprocess(x, return_tensors="pt")
#             features = self.model.get_image_features(**prepared.to(self.device)).pooler_output.float()
#         return features
#
#     def text(self, x, unsqueeze: bool = False):
#         with torch.no_grad():
#             prepared = self.tokenizer(x, context_length=64)
#             features = self.model.get_text_features(**prepared.to(self.device)).pooler_output.float()
#         return features


def initCLIP(model_id: str, device: str = "cpu"):
    model, _, preprocess = open_clip.create_model_and_transforms(model_id, pretrained='openai')
    tokenizer = open_clip.get_tokenizer(model_id)

    return EncoderCLIP(model, preprocess, tokenizer, device)

def initBLIP(url: str, device: str = "cpu"):
    # model_url = 'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_retrieval_coco.pth'
    # model = blip_itm(pretrained=model_url, image_size=224, vit="base")
    # model.eval()
    # model = model.to(device)
    #
    # return EncoderBLIP(model, device)
    return None

# def initSigLIP2(model_id: str, pretrained: str = None, device: str = "cpu"):
#     model, _, preprocess = open_clip.create_model_and_transforms(
#         model_id,
#         pretrained=pretrained,
#         device=device
#     )
#     model.eval()
#     tokenizer = open_clip.get_tokenizer(model_id)
#
#     return EncoderSigLIP2(model, preprocess, tokenizer, device)

def initSigLIP(model_path: str, device: str = "cpu"):
    if model_path.endswith(".pt") or model_path.endswith(".pth"):
        return None
        # model, preprocess = open_clip.create_model_from_pretrained(
        #     model_name="ViT-B-32-SigLIP2-256",
        #     pretrained=model_path,
        #     device=device
        # )
        # tokenizer = open_clip.get_tokenizer("ViT-B-32-SigLIP2-256")
    else:
        model, preprocess = open_clip.create_model_from_pretrained(
            model_path,
            pretrained='webli',
            device=device
        )
        tokenizer = open_clip.get_tokenizer(model_path)
    model.eval()

    return EncoderSigLIP2(model, preprocess, tokenizer, device)

def initSigLIP2(model_path: str, device: str = "cpu"):
    if model_path.endswith(".pt") or model_path.endswith(".pth"):
        model, preprocess = open_clip.create_model_from_pretrained(
            model_name="ViT-B-32-SigLIP2-256",
            pretrained=model_path,
            device=device
        )
        tokenizer = open_clip.get_tokenizer("ViT-B-32-SigLIP2-256")
    else:
        model, preprocess = open_clip.create_model_from_pretrained(
            model_path,
            device=device
        )
        tokenizer = open_clip.get_tokenizer(model_path)
    model.eval()

    return EncoderSigLIP2(model, preprocess, tokenizer, device)