class ImageProcessor:
    def __init__(self):
        pass

    def resize_image(self, image, size):
        from PIL import Image
        return image.resize(size, Image.ANTIALIAS)

    def format_image(self, image, format='PNG'):
        from io import BytesIO
        output = BytesIO()
        image.save(output, format=format)
        output.seek(0)
        return output.getvalue()

    def process_image(self, image, size=(256, 256)):
        resized_image = self.resize_image(image, size)
        formatted_image = self.format_image(resized_image)
        return formatted_image