from dataset.dataset import LaneDataset

dataset = LaneDataset(
    "training/image_2",
    "training/gt_image_2"
)

print(len(dataset))

image, mask = dataset[0]

print(image.shape)
print(mask.shape)
