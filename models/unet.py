"""
UNet implementation for semantic lane segmentation.

Status:
Architecture specification completed.
Implementation in progress.
"""
import segmentation_models_pytorch as smp


def get_model():

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    )

    return model
