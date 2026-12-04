import cv2
import torch
from PIL import Image
from torchvision import transforms

from core.config import CFG


class ImageService:

    def __init__(self):



        self.transform = transforms.Compose([

            transforms.Resize((CFG.IMAGE_SIZE, CFG.IMAGE_SIZE)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )

        ])

    # =========================================================

    def read_image(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Unable to read image : {image_path}")

        return image

    # =========================================================

    @staticmethod
    def bgr_to_rgb(image):

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    # =========================================================

    @torch.no_grad()
    def image_to_tensor(self, image):

        image = self.bgr_to_rgb(image)

        image = Image.fromarray(image)

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0)

        return tensor.to(CFG.DEVICE)

    # =========================================================

    @torch.no_grad()
    def roi_to_tensor(self, roi):

        return self.image_to_tensor(roi)


image_service = ImageService()
