from PIL import Image

from src.transforms import get_eval_transforms, get_train_transforms


def test_train_transform_output_shape():
    image = Image.new("RGB", (120, 90), color=(120, 80, 60))
    tensor = get_train_transforms(image_size=64)(image)
    assert tensor.shape == (3, 64, 64)


def test_eval_transform_output_shape():
    image = Image.new("RGB", (120, 90), color=(120, 80, 60))
    tensor = get_eval_transforms(image_size=64)(image)
    assert tensor.shape == (3, 64, 64)
