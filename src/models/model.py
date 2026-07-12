import torch.nn as nn
from torchvision import models



def build_convnext_tiny(num_classes=2, 
                        pretrained=True,
                        dropout_rate=0.0):
    if pretrained:
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT
    else:
        weights = None

    model = models.convnext_tiny(weights=weights)

    in_features = model.classifier[2].in_features

    model.classifier = nn.Sequential(
        model.classifier[0],      # LayerNorm2d
        model.classifier[1],      # Flatten
        nn.Dropout(dropout_rate),
        nn.Linear(in_features, num_classes)
    )

    #model.classifier[2] = nn.Linear(
    #    model.classifier[2].in_features,
    #    num_classes
    #)

    return model


def build_resnet18(
    num_classes=2,
    pretrained=True,
    dropout_rate=0.0,
):
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(in_features, num_classes)
    )

    return model

def build_resnet50(
    num_classes=2,
    pretrained=True,
    dropout_rate=0.0,
):
    if pretrained:
        weights = models.ResNet50_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet50(weights=weights)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(in_features, num_classes)
    )

    return model


MODEL_BUILDERS = {
    "convnext_tiny": build_convnext_tiny,
    "resnet18": build_resnet18,
    "resnet50": build_resnet50,
}

def build_model(
    model_name="convnext_tiny",
    num_classes=2,
    pretrained=True,
    dropout_rate=0.2,
):
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model: {model_name}")

    return MODEL_BUILDERS[model_name](
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
    )